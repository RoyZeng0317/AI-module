"""Windows UI Automation：直接問作業系統「這個視窗有哪些按鈕」，比看圖更準，也認得密碼欄。

選用套件（pip install uiautomation），沒裝就只用 vision.py 看畫面。
"""
from __future__ import annotations

import re
import sys
import time

from .vision import Match

MAX_CONTROLS = 3000
MAX_SECONDS = 1.5


def _clean(name: str) -> str:
    name = re.sub(r"\s*\(&?\w\)|&(?=\w)|\.{3}$|…$", "", name or "")  # 「檔案(F)」「另存新檔...」
    return " ".join(name.split()).casefold()


class UiaLocator:
    def __init__(self, auto):
        self._auto = auto

    def find(self, target: str, origin, shape) -> list[Match]:
        want, exact = _clean(target), []
        deadline = time.monotonic() + MAX_SECONDS
        try:
            window = self._auto.GetForegroundControl()
            for i, (control, _depth) in enumerate(self._auto.WalkControl(window, True)):
                if i >= MAX_CONTROLS or time.monotonic() > deadline:
                    break
                name = _clean(control.Name)
                if name != want or control.IsOffscreen or not control.IsEnabled:
                    continue
                r = control.BoundingRectangle
                x, y, w, h = r.left - origin[0], r.top - origin[1], r.right - r.left, r.bottom - r.top
                if w < 4 or h < 4 or x < 0 or y < 0 or x + w > shape[1] or y + h > shape[0]:
                    continue
                exact.append(Match(x, y, w, h, 1.0, name=control.Name,
                                   is_edit=control.ControlTypeName == "EditControl"))
        except Exception:
            return []  # 有些程式的介面樹會在走訪途中消失；改用看畫面的方式
        return _innermost(exact)

    def focus_kind(self) -> str | None:
        """游標所在：password／edit／other；查不到回傳 None，由呼叫端改成先問使用者。"""
        try:
            control = self._auto.GetFocusedControl()
            if control.IsPassword:
                return "password"
            return "edit" if control.ControlTypeName in ("EditControl", "DocumentControl") else "other"
        except Exception:
            return None


def _innermost(matches: list[Match]) -> list[Match]:
    """按鈕和它裡面的文字會各回報一次，只留最裡面那個。"""
    def contains(a, b):
        return a is not b and a.x <= b.x and a.y <= b.y and a.x + a.w >= b.x + b.w and a.y + a.h >= b.y + b.h
    unique = list({(m.x, m.y, m.w, m.h): m for m in matches}.values())
    return [m for m in unique if not any(contains(m, other) for other in unique)]


def load_locator() -> UiaLocator | None:
    if sys.platform != "win32":
        return None
    try:
        import uiautomation
    except ImportError:
        return None
    return UiaLocator(uiautomation)
