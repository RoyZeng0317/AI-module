"""即時偵測的連線斷掉時要自己接回去；使用者關掉相機就不接。"""
from __future__ import annotations  # 只取出部分函式執行，型別註記不需要載入
import ast
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).with_name("ui_vision.py")


def _load():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_open_detect_socket")
    sockets, timers = [], []

    class FakeSocket:
        def __init__(self, url):
            self.on = {}
            sockets.append(self)

        def addEventListener(self, name, handler):
            self.on[name] = handler

    ns = {
        "WebSocket": SimpleNamespace(new=FakeSocket), "DETECT_WS_URL": "ws://x",
        "create_proxy": lambda f: f, "create_once_callable": lambda f: f,
        "window": SimpleNamespace(setTimeout=lambda f, ms: timers.append((f, ms))),
        "_state": {"stream": object(), "ws": None},
        "_dom": {"results": SimpleNamespace(textContent=""), "conf_slider": SimpleNamespace(value="0.35")},
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec", annotations.compiler_flag), ns)
    return ns, sockets, timers


def test_reconnects_while_the_camera_is_on_and_gives_up_after_five():
    ns, sockets, timers = _load()
    ns["_open_detect_socket"]("0.35")
    for attempt in range(1, 6):
        sockets[-1].on["close"](None)
        retry, wait = timers.pop()
        assert wait == 1000 * attempt
        retry()
        assert len(sockets) == attempt + 1
    sockets[-1].on["close"](None)
    assert not timers and "關閉相機" in ns["_dom"]["results"].textContent


def test_does_not_reconnect_after_the_camera_is_closed():
    ns, sockets, timers = _load()
    ns["_open_detect_socket"]("0.35")
    ns["_state"].update(stream=None, ws=None)
    sockets[0].on["close"](None)
    assert not timers


def test_changing_the_threshold_ignores_the_old_socket():
    ns, sockets, timers = _load()
    ns["_open_detect_socket"]("0.35")
    ns["_open_detect_socket"]("0.5")
    sockets[0].on["close"](None)
    assert not timers and ns["_state"]["ws"] is sockets[1]
