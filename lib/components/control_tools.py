"""`/control <要做的事>`：即時看著螢幕操作滑鼠鍵盤（CLI 與桌面 GUI 共用；實作在 lib/screen_control/）。

刻意不接網頁後端：那會變成「任何連得到網頁的人都能操作這台電腦」。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL_ACTIONS = ["preview", "help"]


def _python() -> str | None:
    if not getattr(sys, "frozen", False):
        return sys.executable
    # 打包成 exe 時 sys.executable 是 nova.exe 自己，要改用專案的虛擬環境
    candidate = Path(sys.executable).resolve().parent / ".venv" / "Scripts" / "python.exe"
    return str(candidate) if candidate.exists() else None


def run_control(arg: str) -> str:
    from lib.screen_control.desktop import launcher_window
    from lib.screen_control.planner import USAGE
    arg = arg.strip()
    first, _, rest = arg.partition(" ")
    if not arg or arg.lower() == "help":
        return USAGE
    preview = first.lower() == "preview"
    python = _python()
    if python is None:
        return "找不到專案的 .venv，請改用 python lib/components/cli.py 執行 /control"
    root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT
    command = [python, "-m", "lib.screen_control", f"--launcher-window={launcher_window()}"]
    if preview:
        command.append("--preview")
    done = subprocess.run([*command, "--", rest if preview else arg], cwd=root, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return done.stdout.strip() or f"電腦操作異常結束（代碼 {done.returncode}）：{done.stderr.strip()[-600:]}"
