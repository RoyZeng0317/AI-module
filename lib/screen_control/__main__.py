"""執行入口，永遠是獨立的子程序：DPI 設定乾淨、狀態列有自己的 Tk、當掉不會拖垮聊天視窗。

    python -m lib.screen_control "點擊 檔案"
    python -m lib.screen_control --preview "點擊 登入"
    python -m lib.screen_control --json "點擊 檔案"     # 給其他前端接，協定見 README.md
"""
from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

ASK_TIMEOUT = 120.0


class JsonPort:
    """stdout 一行一個事件；stdin 一行一個 confirm／stop。"""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._out = sys.stdout
        self._lock = threading.Lock()

    def send(self, event: str, **data):
        if self.enabled:
            with self._lock, contextlib.suppress(OSError, ValueError):
                self._out.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
                self._out.flush()

    def listen(self, on_confirm, on_stop):
        def loop():
            for line in sys.stdin:
                try:
                    message = json.loads(line)
                    kind = message["type"]
                except Exception:  # 任何壞輸入都不能讓這個執行緒停掉，否則之後的 stop 會收不到
                    self.send("warning", message="看不懂的輸入，已忽略")
                    continue
                if kind == "stop":
                    on_stop()
                elif kind == "confirm":
                    on_confirm(message.get("id"), message.get("allow") is True)  # 只有 true 才算同意
            on_stop()  # 前端關掉了，不能沒人看著還繼續操作
        if self.enabled:
            threading.Thread(target=loop, daemon=True).start()


class Asker:
    """同一個問題可以在狀態列或 JSON 前端回答，先到的算數；逾時當作不同意。"""

    def __init__(self, port: JsonPort, stop_event: threading.Event):
        self._port, self._stop = port, stop_event
        self._lock = threading.Lock()
        self._id, self._event, self._value = 0, threading.Event(), False
        self.overlay = None

    def answer(self, question_id, value: bool):
        with self._lock:
            if question_id == self._id and not self._event.is_set():
                self._value = value
                self._event.set()

    def ask(self, text: str, target=None) -> bool:
        with self._lock:
            self._id += 1
            current, self._value = self._id, False
            self._event.clear()
        self._port.send("confirm", id=current, message=text, target=target)
        self.overlay.ask(text, lambda value: self.answer(current, value), target)
        waited = 0.0
        while not self._event.wait(0.1) and not self._stop.is_set() and waited < ASK_TIMEOUT:
            waited += 0.1
        with self._lock:
            self._event.set()  # 逾時之後才到的回答不算
            value = self._value and not self._stop.is_set()
        self.overlay.status("繼續…" if value else "已取消")
        self._port.send("confirm_result", id=current, allowed=value)
        return value


def _single_run():
    """同一個桌面一次只准一個，否則兩邊會把對方移動滑鼠當成你接手。程式結束時系統自動解鎖。"""
    screen = "".join(c for c in os.environ.get("DISPLAY", "") if c.isalnum())
    handle = open(Path(tempfile.gettempdir()) / f"sinco-control-{getpass.getuser()}-{screen}.lock", "a+", encoding="utf-8")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lib.screen_control")
    parser.add_argument("task")
    parser.add_argument("--preview", action="store_true", help="只找位置，不動滑鼠鍵盤")
    parser.add_argument("--json", action="store_true", help="stdout/stdin 用 JSON Lines")
    parser.add_argument("--launcher-window", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    port = JsonPort(args.json)

    def finish(ok: bool, report: str) -> int:
        port.send("done" if ok else "error", ok=ok, message=report)
        if not args.json:
            print(report)
        return 0 if ok else 1

    from .planner import PlanError, parse
    lock = _single_run()
    if lock is None:
        return finish(False, "已經有另一個電腦操作在執行，請先停止或等它完成。")
    try:
        steps = parse(args.task)
    except PlanError as exc:
        return finish(False, str(exc))
    port.send("plan", preview=args.preview, steps=[s.raw for s in steps])
    try:
        from .agent import ControlAgent
        from .desktop import WINDOWS, Desktop, set_dpi_aware, show_window
        from .overlay import Overlay
        from .uia import load_locator
        set_dpi_aware()
        desktop = Desktop()
        overlay_stop = threading.Event()
        overlay = Overlay(overlay_stop.set)
    except ImportError as exc:
        return finish(False, f"缺少套件：{exc.name}。請執行 pip install -r lib/screen_control/requirements.txt")
    except Exception as exc:
        return finish(False, f"無法啟動（需要有桌面畫面的環境）：{type(exc).__name__}: {exc}")

    asker = Asker(port, overlay_stop)
    asker.overlay = overlay
    agent = ControlAgent(desktop, asker.ask, overlay.status,
                         lambda i, step, state, note: port.send("step", index=i, text=step.raw, state=state, note=note),
                         overlay.masks, locator=load_locator(), dodge=overlay.dodge)
    agent.stop_event = overlay_stop
    port.listen(asker.answer, overlay_stop.set)
    result = [False, "執行中斷"]

    def work():
        try:
            show_window(args.launcher_window, False)
            context = contextlib.nullcontext()
            if WINDOWS and agent.locator:
                import uiautomation
                context = uiautomation.UIAutomationInitializerInThread()
            with context:
                result[:] = agent.run(steps, args.preview)
        except Exception as exc:
            result[:] = False, f"執行中發生錯誤：{type(exc).__name__}: {exc}"
        finally:
            show_window(args.launcher_window, True)
            overlay.close()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        overlay.root.mainloop()
    finally:
        overlay_stop.set()
        worker.join(timeout=5)
    return finish(*result)


if __name__ == "__main__":
    sys.exit(main())
