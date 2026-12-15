"""Opt-in Gemma adapter for the existing local Web chat."""
import atexit
import os
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from lib.llm.local import Conversation, Llama, LocalError, MAX_INPUT, MAX_TURNS

MODE = "gemma"
LABEL = "Gemma 3 4B（本機 RTX 4060，不用雲端 API）"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_ENGINE = None
_LOCK = Lock()

def allowed(request):
    if os.environ.get("AI_MODULE_GEMMA_WEB") != "1":
        return False
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        return False
    try:
        host = request.headers.get("host", "")
        if urlsplit("//" + host).hostname not in LOCAL_HOSTS:
            return False
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc.lower() != host.lower():
            return False
        return request.headers.get("sec-fetch-site") not in {"cross-site", "same-site"}
    except ValueError:
        return False

def reply(message, history):
    global _ENGINE
    with _LOCK:
        if _ENGINE is None or _ENGINE.process.poll() is not None:
            home = os.environ.get("AI_MODULE_GEMMA_HOME")
            if not home:
                raise LocalError("請用 start_web_gemma.ps1 啟動並指定既有模型資料夾。")
            path = Path(home)
            engine = path / "vulkan" / ("llama-server.exe" if os.name == "nt" else "llama-server")
            _ENGINE = Llama(engine, path / "gemma-3-4b-it-Q4_K_M.gguf", backend="vulkan")
        try:
            chat = Conversation(_ENGINE.ask)
        except LocalError:
            # The model itself is instructed to speak Traditional Chinese.
            chat = Conversation(_ENGINE.ask, convert=lambda value: value)
        return chat.send(message, history=history[-MAX_TURNS:])

def usage_trace(result):
    if not result.model_invoked:
        return LABEL + "\n本輪由本機提示規則處理，沒有呼叫模型。"
    return {
        "type": "local_gemma_usage",
        "model": LABEL,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.tokens,
        "total_tokens": result.total_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "seconds": round(result.seconds, 3),
        "tokens_per_second": result.tokens_per_second,
    }

def close():
    global _ENGINE
    with _LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None

atexit.register(close)
