"""滑鼠、鍵盤、畫面擷取與視窗資訊。只有這個檔案碰作業系統（Windows；Linux X11 供測試）。"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np

WINDOWS = sys.platform == "win32"


def set_dpi_aware() -> None:
    """要在建立任何視窗之前呼叫，否則縮放 125% 的螢幕上座標會偏掉。"""
    if WINDOWS:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()


@dataclass(frozen=True)
class Window:
    id: int
    app: str  # 執行檔或視窗類別名稱；查不到是空字串


# --- Windows：用 Unicode 事件輸入文字，不經過注音輸入法（pynput 對英文字母會送實體按鍵）---
class _KeyInput(ctypes.Structure):
    _fields_ = [("vk", ctypes.c_uint16), ("scan", ctypes.c_uint16), ("flags", ctypes.c_uint32),
                ("time", ctypes.c_uint32), ("extra", ctypes.c_void_p)]


class _InputUnion(ctypes.Union):
    # 真正的 union 最大成員是 MOUSEINPUT（32 bytes），大小不對 SendInput 會直接失敗
    _fields_ = [("ki", _KeyInput), ("_size", ctypes.c_uint64 * 4)]


class _Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("u", _InputUnion)]


def unicode_inputs(char: str):
    """一個字元的按下＋放開事件；表情符號等會拆成兩個 UTF-16 單元。"""
    raw = char.encode("utf-16-le")
    units = [int.from_bytes(raw[i:i + 2], "little") for i in range(0, len(raw), 2)]
    events = [(u, 0x0004) for u in units] + [(u, 0x0004 | 0x0002) for u in units]
    return (_Input * len(events))(*(_Input(1, _InputUnion(ki=_KeyInput(0, u, f, 0, None))) for u, f in events))


class Desktop:
    def __init__(self):
        from pynput import keyboard, mouse
        self._kb_mod, self._mouse_mod = keyboard, mouse
        self._mouse, self._kb = mouse.Controller(), keyboard.Controller()
        self._x = None
        if not WINDOWS:
            from Xlib import display
            self._x = display.Display()

    # 畫面 ----------------------------------------------------------------
    def capture_loop(self):
        """產生器：每次 next() 回傳 (BGR 畫面, 左上角座標)。mss 物件不能跨執行緒，由擷取執行緒自己建立。"""
        import mss
        with mss.mss() as grabber:
            while True:
                area = grabber.monitors[0]  # 所有螢幕合起來
                shot = grabber.grab(area)
                frame = np.frombuffer(shot.raw, np.uint8).reshape(shot.height, shot.width, 4)[:, :, :3]
                yield frame, (area["left"], area["top"])

    # 滑鼠 ----------------------------------------------------------------
    def position(self) -> tuple[int, int]:
        x, y = self._mouse.position
        return int(x), int(y)

    def move(self, x: int, y: int) -> None:
        self._mouse.position = (x, y)

    def click(self, button: str, count: int) -> None:
        self._mouse.click(getattr(self._mouse_mod.Button, button), count)

    def scroll(self, amount: int) -> None:
        self._mouse.scroll(0, amount)

    # 鍵盤 ----------------------------------------------------------------
    def tap(self, keys: tuple[str, ...]) -> None:
        resolved = [k if len(k) == 1 else getattr(self._kb_mod.Key, k) for k in keys]
        held = []
        try:
            for key in resolved[:-1]:
                self._kb.press(key)
                held.append(key)
            self._kb.tap(resolved[-1])
        finally:
            for key in reversed(held):  # 中途出錯也不能把 Ctrl 卡住
                self._kb.release(key)

    TYPE_CHUNK = 1 if WINDOWS else 8  # 每次送出幾個字；兩次之間會檢查停止與視窗焦點

    def type_text(self, text: str) -> None:
        if WINDOWS:
            for char in text:
                events = unicode_inputs(char)
                sent = ctypes.windll.user32.SendInput(len(events), events, ctypes.sizeof(_Input))
                if sent != len(events):
                    raise OSError("系統拒絕鍵盤輸入（目標視窗可能是以系統管理員身分執行）")
        else:
            # pynput 在 X11 打連續中文會重複前一個字（王小明→王小小），所以改用 xdotool
            subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", text], check=True, timeout=30)

    def listen(self, on_press):
        listener = self._kb_mod.Listener(on_press=on_press)
        listener.daemon = True
        listener.start()
        listener.wait()
        return listener

    # 視窗 ----------------------------------------------------------------
    def active_window(self) -> Window | None:
        try:
            if WINDOWS:
                return self._win_window(ctypes.windll.user32.GetForegroundWindow())
            return self._x_window(self._x.get_input_focus().focus)
        except Exception:
            return None

    def window_at(self, x: int, y: int) -> Window | None:
        try:
            if WINDOWS:
                user32 = ctypes.windll.user32
                user32.WindowFromPoint.argtypes = [ctypes.c_int64]  # POINT 以值傳遞，兩個 int32 合成 64 位元
                user32.WindowFromPoint.restype = ctypes.c_void_p
                user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
                user32.GetAncestor.restype = ctypes.c_void_p
                point = (y & 0xFFFFFFFF) << 32 | (x & 0xFFFFFFFF)
                point = point - (1 << 64) if point >= 1 << 63 else point
                return self._win_window(user32.GetAncestor(user32.WindowFromPoint(point), 2))
            root = self._x.screen().root
            node, found = root, None
            while True:
                child = node.translate_coords(root, x, y).child
                if not child:
                    break
                node = child
                found = self._x_window(node) or found
            return found
        except Exception:
            return None

    def _win_window(self, hwnd) -> Window | None:
        if not hwnd:
            return None
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        name = ""
        if handle:
            buffer, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, buffer, ctypes.byref(size)):
                name = buffer.value.rsplit("\\", 1)[-1]
            kernel32.CloseHandle(wintypes.HANDLE(handle))
        return Window(int(hwnd), name)

    def _x_window(self, window) -> Window | None:
        while window and not isinstance(window, int):
            wm_class = window.get_wm_class()
            if wm_class:
                return Window(window.id, wm_class[0])
            parent = window.query_tree().parent
            if not parent or parent == window:
                return None
            window = parent
        return None


def launcher_window() -> int:
    """目前最上層視窗的代號（呼叫 /control 的那個終端機或聊天視窗）。"""
    return int(ctypes.windll.user32.GetForegroundWindow() or 0) if WINDOWS else 0


def show_window(hwnd: int, visible: bool) -> None:
    """執行期間把呼叫端視窗縮小，免得它找到「你剛打的指令」而不是真正的按鈕。"""
    if WINDOWS and hwnd:
        ctypes.windll.user32.ShowWindow(ctypes.c_void_p(hwnd), 9 if visible else 6)
        time.sleep(0.3)
