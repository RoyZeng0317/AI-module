"""模型自己的 Linux 電腦（Docker 容器），有自己的螢幕、滑鼠鍵盤和瀏覽器，碰不到你的檔案。

    python -m lib.screen_control.cloud_computer start
    python -m lib.screen_control.cloud_computer open https://example.com
    python -m lib.screen_control.cloud_computer do "點擊 More information"
    python -m lib.screen_control.cloud_computer read | shot | status | stop | reset

放在本機或雲端主機都用同一套指令：設定 DOCKER_HOST=ssh://帳號@主機 就會改在那台上執行。
其他程式可直接呼叫 open_and_read(url)。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE, NAME, VOLUME = "sinco-cloud-computer", "sinco-cloud-computer", "sinco-cloud-profile"
SHOT_DIR = ROOT / "output" / "cloud_computer"
VIEW_PORT = 6080
ACTIONS = ["start", "open", "do", "read", "shot", "status", "stop", "cancel", "reset"]
USAGE = (
    "用法：/cloud <動作>（模型自己的 Linux 電腦，需要 Docker）\n"
    "  start          開機（第一次會建置，約需幾分鐘），並顯示觀看網址與密碼\n"
    "  open <網址>    用它的瀏覽器開網頁並讀出文字\n"
    "  do <要做的事>  操作它的滑鼠鍵盤，寫法同 /control\n"
    "  read           讀出目前網頁的文字\n"
    "  shot           把它的螢幕存成圖片\n"
    "  cancel         中止正在進行的 do，不關機\n"
    "  status／stop   查看狀態／關機（登入狀態與瀏覽紀錄保留）\n"
    "  reset          關機並清除它的瀏覽器資料"
)


class CloudError(RuntimeError):
    pass


def _docker(*args: str, timeout: float = 60, **kwargs) -> subprocess.CompletedProcess:
    if not shutil.which("docker"):
        raise CloudError("找不到 docker。Windows 請先安裝 Docker Desktop（會用 WSL2 跑 Linux），再重試。")
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    try:
        return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired:
        raise CloudError(f"docker {args[0]} 超過 {timeout:.0f} 秒沒有完成")


def _text(data: bytes) -> str:
    return data.decode("utf-8", "replace").strip()


def _checked(*args: str, **kwargs) -> bytes:
    done = _docker(*args, **kwargs)
    if done.returncode:
        raise CloudError(f"docker {args[0]} 失敗：{_text(done.stderr)[-500:]}")
    return done.stdout


def is_running() -> bool:
    done = _docker("container", "inspect", "-f", "{{.State.Running}}", NAME)
    if done.returncode and b"no such" not in done.stderr.lower():
        raise CloudError(f"連不到 Docker，請確認它有啟動：{_text(done.stderr)[-300:]}")
    return _text(done.stdout) == "true"


def _require_running():
    if not is_running():
        raise CloudError("它的電腦還沒開機，請先執行 /cloud start")


def start(build: bool = False, build_args: tuple[str, ...] = (), run_args: tuple[str, ...] = ()) -> str:
    if is_running():
        return "已經開機了。要看畫面的密碼請先 stop 再 start。"
    if build or _docker("image", "inspect", IMAGE).returncode:
        _checked("build", *build_args, "-t", IMAGE, "-f", str(HERE / "cloud" / "Dockerfile"), str(HERE), timeout=3600)
    _docker("rm", "-f", NAME)
    password = secrets.token_hex(4)  # VNC 密碼只看前 8 個字
    _checked("run", "-d", "--name", NAME, "--init", "--cap-drop=ALL", "--security-opt=no-new-privileges",
             "--memory=2g", "--pids-limit=512", "--shm-size=512m", "-v", f"{VOLUME}:/home/pwuser/profile",
             "-e", "VNC_PASSWORD", "-p", f"127.0.0.1:{VIEW_PORT}:6080", *run_args, IMAGE,
             env={**os.environ, "VNC_PASSWORD": password})
    for _ in range(40):
        if _docker("exec", NAME, "python3", "-m", "lib.screen_control.cloud.browser", "read").returncode == 0:
            return (f"已開機。看它的畫面：http://127.0.0.1:{VIEW_PORT}/vnc.html（密碼 {password}，只有這台電腦連得到）")
        if not is_running():
            break
        time.sleep(0.5)
    raise CloudError(f"開機失敗：{_text(_docker('logs', '--tail', '20', NAME).stderr)[-500:]}")


def stop() -> str:
    _docker("rm", "-f", NAME)
    return "已關機，瀏覽器資料保留著。"


def reset() -> str:
    _docker("rm", "-f", NAME)
    done = _docker("volume", "rm", VOLUME)
    if done.returncode and b"no such volume" not in done.stderr.lower():
        raise CloudError(f"清除失敗：{_text(done.stderr)[-300:]}")
    return "已關機，並清除它的瀏覽器資料。"


def check_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"[a-z][a-z0-9+.-]*:", url, re.I) or re.match(r"[\w.-]+:\d+(/|$)", url):
        url = "https://" + url
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname or re.search(r"[\s\x00-\x1f]", url):
        raise CloudError("只能開 http:// 或 https:// 的網址")
    return url


def _browser(*args: str) -> dict:
    _require_running()
    done = _docker("exec", NAME, "python3", "-m", "lib.screen_control.cloud.browser", *args)
    try:
        result = json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        raise CloudError(f"瀏覽器沒有回應：{_text(done.stderr)[-300:]}")
    if not result.pop("ok"):
        raise CloudError(result["error"])
    return result


def open_and_read(url: str) -> dict:
    """開網頁並回傳 {url, title, text, truncated, dialogs}；url 是轉址後的最終網址。失敗丟 CloudError。"""
    return _browser("open", check_url(url))


def read() -> dict:
    return _browser("read")


def screenshot() -> Path:
    _require_running()
    code = ("import mss,mss.tools,sys\nwith mss.mss() as s:\n i=s.grab(s.monitors[0])\n"
            " sys.stdout.buffer.write(mss.tools.to_png(i.rgb,i.size))")
    data = _checked("exec", NAME, "python3", "-W", "ignore", "-c", code)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = SHOT_DIR / time.strftime("screen_%Y%m%d_%H%M%S.png")
    path.write_bytes(data)
    return path


def do(task: str, ask=None) -> tuple[bool, str]:
    """在它的電腦上執行 /control 的指令。ask(問題) -> bool 用來回答風險確認；沒給就一律不同意。"""
    _require_running()
    process = subprocess.Popen(["docker", "exec", "-i", NAME, "python3", "-m", "lib.screen_control", "--json", "--", task],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    ok, report = False, ""
    try:
        for line in process.stdout:
            event = json.loads(line)
            if event["event"] == "confirm":
                allowed = bool(ask and ask(event["message"]))
                process.stdin.write(json.dumps({"type": "confirm", "id": event["id"], "allow": allowed}) + "\n")
                process.stdin.flush()
            elif event["event"] in ("done", "error"):
                ok, report = event["ok"], event["message"]
    except (ValueError, OSError) as exc:
        report = f"連線中斷：{exc}"
    finally:  # 包含 Ctrl+C：關掉 stdin，容器裡的程式就會自己停
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    if not report:
        detail = process.stderr.read().strip()[-500:]
        report = f"操作異常結束：{detail}" if detail else "操作被中止了。"
    return ok, report


def cancel() -> str:
    _require_running()
    done = _docker("exec", NAME, "pkill", "-f", "lib.screen_control --json")
    return "沒有正在進行的操作。" if done.returncode else "已中止。"


def _format(page: dict, limit: int = 3000) -> str:
    text = page["text"]
    more = f"\n…（共 {len(text)} 字，只顯示前 {limit} 字）" if len(text) > limit else ""
    dialogs = "".join(f"網頁跳出的對話框（已關閉）：{d}\n" for d in page.get("dialogs", []))
    return f"{page['title'] or '（沒有標題）'}\n{page['url']}\n{dialogs}\n{text[:limit]}{more}"


def run_cloud(arg: str, ask=None) -> str:
    """`/cloud` 指令的共用入口。"""
    action, _, rest = arg.strip().partition(" ")
    action, rest = action.lower(), rest.strip()
    try:
        if action == "start":
            return start()
        if action == "open" and rest:
            return _format(open_and_read(rest))
        if action == "do" and rest:
            return do(rest, ask)[1]
        if action == "read":
            return _format(read())
        if action == "shot":
            return f"已存成 {screenshot()}"
        if action == "status":
            return "開機中" if is_running() else "關機中"
        if action == "stop":
            return stop()
        if action == "cancel":
            return cancel()
        if action == "reset":
            return reset()
    except CloudError as exc:
        return str(exc)
    return USAGE


def main() -> int:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    def ask(question: str) -> bool:
        try:
            return input(f"{question} [y/N] ").strip().lower() in ("y", "yes", "是", "好")
        except EOFError:  # 沒有人可以回答
            return False
    print(run_cloud(" ".join(sys.argv[1:]), ask))
    return 0


if __name__ == "__main__":
    sys.exit(main())
