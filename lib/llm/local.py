"""Volatile dialogue with a private llama.cpp subprocess, no cloud fallback."""
from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / ".ai-module-llm"
MODEL_NAME = "gemma-3-4b-it-Q4_K_M.gguf"
DEFAULT_MODEL = HOME / MODEL_NAME
SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
DEFAULT_CPU = HOME / "cpu" / SERVER_NAME
DEFAULT_GPU = HOME / "vulkan" / SERVER_NAME
ALIAS = "ai-module-local-gemma"
MAX_INPUT = 500
MAX_HISTORY_CHARS = 750
MAX_TURNS = 6
SYSTEM = ("你是使用者的 AI 聊天助手。以台灣繁體中文回答日常生活問題，口語自然，有需要才問一句。"
          "沿用這段對話的已知資訊；使用者更正時以最新一句為準。"
          "不要幻想天氣、日期、地點或自己的經歷。沒有外部工具，不宣稱已查資料或代辦。"
          "不要擴寫使用者未提供的個人資料，通常一到三句。")

class LocalError(RuntimeError):
    """A predictable setup or inference problem."""

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float
    tokens: int | None = None
    tokens_per_second: float | None = None
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    model_invoked: bool = True

def _token_count(value):
    return value if type(value) is int and value >= 0 else None

def _generation_rate(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None

def read_usage(response):
    """Only forward counts explicitly present in the inference server's response."""
    usage = response.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    timings = response.get("timings")
    timings = timings if isinstance(timings, dict) else {}
    return dict(tokens=_token_count(usage.get("completion_tokens")),
                prompt_tokens=_token_count(usage.get("prompt_tokens")),
                total_tokens=_token_count(usage.get("total_tokens")),
                reasoning_tokens=_token_count(details.get("reasoning_tokens")),
                tokens_per_second=_generation_rate(timings.get("predicted_per_second")))

def child_env():
    # Do not let inherited server environment options override local-only flags,
    # turn on server debugging, load a hub model or opt into a different chat template.
    blocked = ("LLAMA_", "GGML_", "HF_", "HUGGING_FACE_")
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(blocked)}

def args_for(executable, weights, backend, port, key, threads=4):
    if backend not in {"cpu", "vulkan"}:
        raise ValueError("推論引擎須為 cpu 或 vulkan。")
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("CPU 執行緒須為 1–32。")
    return [str(executable), "--model", str(weights), "--host", "127.0.0.1",
            "--port", str(port), "--api-key", key, "--no-webui", "--no-slots",
            "--alias", ALIAS, "--ctx-size", "3072", "--n-predict", "144",
            "--threads", str(threads), "--parallel", "1", "--n-gpu-layers",
            "0" if backend == "cpu" else "99",
            *(["--device", "none"] if backend == "cpu" else []), "--log-disable"]

class Llama:
    """Own one private local process; use as a context manager."""
    def __init__(self, executable, weights, backend="cpu", threads=4, startup=90):
        executable, weights = Path(executable).resolve(), Path(weights).resolve()
        if not executable.is_file() or not weights.is_file():
            raise LocalError(f"找不到 {backend} 推論引擎或 GGUF。請先安裝，或用 --engine 和 --weights 指定既有檔案。")
        # Confirm an available driver device before requesting GPU layers; otherwise
        # some GPU builds silently use CPU when the backend cannot load.
        device_ids = []
        if backend == "vulkan":
            try:
                p = subprocess.run([str(executable), "--list-devices"], timeout=15, env=child_env(),
                                   stdin=subprocess.DEVNULL, capture_output=True, check=True, text=True, cwd=executable.parent,
                                   encoding="utf-8", errors="replace")
            except (OSError, subprocess.SubprocessError) as e:
                raise LocalError("Vulkan 無法讀取顯卡。請檢查顯示卡驅動後再試，或改用 CPU。") from e
            rows = (p.stdout + "\n" + p.stderr).splitlines()
            device_ids = [m.group(1) for line in rows
                          if (m := re.search(r"\b(Vulkan\d+):.*NVIDIA", line, re.I))]
            if not device_ids:
                raise LocalError("找不到可用的 NVIDIA Vulkan 裝置，未啟用顯卡。")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.origin = f"http://127.0.0.1:{port}"
        self.key = secrets.token_urlsafe(32)
        self.http = build_opener(ProxyHandler({}), NoRedirect)
        self.process = None
        command = args_for(executable, weights, backend, port, self.key, threads)
        if device_ids:
            command += ["--device", device_ids[0]]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                            env=child_env(), cwd=executable.parent)
            deadline = time.monotonic() + startup
            while self.process.poll() is None and time.monotonic() < deadline:
                try:
                    # A private request plus alias check ensures there is no stale listener.
                    models = self._request("/v1/models", timeout=1).get("data", [])
                    if any(item.get("id") == ALIAS for item in models):
                        return
                except (OSError, ValueError, LocalError):
                    pass
                time.sleep(.2)
            raise LocalError(f"{backend} 推論引擎無法啟動。請確認安裝、模型檔及可用記憶體。")
        except OSError as e:
            self.close()
            raise LocalError(f"無法啟動 {backend} 推論引擎。請檢查 Windows VC++ x64 元件或 Linux 執行權限。") from e
        except BaseException:
            self.close()
            raise

    def _request(self, path, payload=None, timeout=85):
        if path not in {"/v1/models", "/v1/chat/completions"}:
            raise ValueError("不支援的本機端點。")
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        try:
            req = Request(self.origin + path, data=body,
                          headers={"Authorization": "Bearer " + self.key,
                                   "Content-Type": "application/json"})
            with self.http.open(req, timeout=timeout) as r:
                data = r.read(512_001)
            if len(data) > 512_000:
                raise LocalError("本機回應超出限制。")
            return json.loads(data)
        except HTTPError as e:
            # Never echo raw HTTP response (could contain private conversation).
            e.close()
            raise LocalError(f"本機推論失敗（HTTP {e.code}）。") from e
        except (URLError, OSError, ValueError) as e:
            raise LocalError("本機推論沒有正常回應。") from e

    def ask(self, messages):
        start = time.monotonic()
        response = self._request("/v1/chat/completions",
                        {"model": ALIAS, "messages": messages, "max_tokens": 144,
                         "temperature": .23, "top_p": .9, "stream": False, "seed": 7})
        secs = time.monotonic() - start
        try:
            choice = response["choices"][0]
            reply = choice["message"]["content"]
            if not isinstance(reply, str) or not reply.strip():
                raise TypeError()
            if choice.get("finish_reason") == "length":
                raise LocalError("本機模型回覆達到長度上限。請改用較短的問題。")
            return Reply(reply.strip(), secs, **read_usage(response))
        except (TypeError, IndexError, KeyError, AttributeError) as e:
            raise LocalError("本機模型回覆格式不正確或沒有內容。") from e

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=4)

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, trace):
        self.close()

class Conversation:
    """Bound history by whole pairs. Successful turns stay in RAM only."""
    def __init__(self, ask, convert=None):
        if convert is None:
            try:
                from opencc import OpenCC
                convert = OpenCC("s2twp").convert
            except ImportError as exc:
                raise LocalError("缺少 OpenCC，請執行安裝批次檔。") from exc
        self.ask, self.convert = ask, convert
        self._turns = deque(maxlen=MAX_TURNS)

    def reset(self):
        self._turns.clear()

    def send(self, s, history=None):
        if not isinstance(s, str) or not 1 <= len(s.strip()) <= MAX_INPUT or "\x00" in s:
            raise ValueError(f"請輸入 1 到 {MAX_INPUT} 個字，且不可包含空字元。")
        s = s.strip()
        prior = self._turns if history is None else history
        if not prior and re.search(r"(?:我|你).{0,6}(?:剛剛|剛才|上次).{0,15}(?:說|提|講)", s):
            return Reply("這是新對話，我看不到上一段內容。你可以再告訴我一次嗎？", 0, model_invoked=False)
        kept = list(prior)[-MAX_TURNS:]
        # Don't begin with an assistant response or truncate a message mid-sentence.
        while kept and sum(len(k) for pair in kept for k in pair) > MAX_HISTORY_CHARS:
            kept.pop(0)
        history = [{"role": role, "content": content}
                   for user, reply in kept for role, content in (("user", user), ("assistant", reply))]
        raw = self.ask([{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": s}])
        out = self.convert(raw.text.strip())
        if not out:
            raise LocalError("本機模型沒有回覆。")
        self._turns.append((s, out))
        return replace(raw, text=out)
