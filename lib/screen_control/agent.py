"""即時控制迴圈：背景一直看畫面，前景一步一步找目標、確認安全、動手、看畫面有沒有反應。"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from . import safety
from .planner import Step
from .vision import Match, TextFinder, find_input_box

FIND_TIMEOUT = 5.0     # 找不到目標時，持續看畫面等它出現的秒數
WAIT_FOR_TIMEOUT = 60.0
MAX_ATTEMPTS = 3       # 目標在點下去之前移動了，最多重找幾次
TAKEOVER_PIXELS = 8    # 游標偏離超過這麼多就算使用者動了滑鼠
ESC_WINDOW = 1.0
MAX_SHIFT = 25        # 目標移動超過這麼多像素就再確認一次
_START_MENU_APPS = {"searchhost", "startmenuexperiencehost", "searchapp", "searchui", "shellexperiencehost"}


class Stopped(Exception):
    """使用者要求停止。"""


class ControlError(Exception):
    """做不下去，附上原因。"""


class ScreenWatcher:
    """背景執行緒持續擷取畫面，只留最新一張，並記錄最後一次畫面變動的時間。"""

    def __init__(self, desktop, masks=lambda: [], fps: float = 15):
        self._desktop, self._masks, self._interval = desktop, masks, 1 / fps
        self._cond = threading.Condition()
        self._closing = threading.Event()
        self.gray = None
        self.origin = (0, 0)
        self.seq = 0
        self.captured_at = 0.0
        self.last_change = time.monotonic()
        self.recent = deque(maxlen=60)
        self.error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        self.next_frame()
        return self

    def close(self):
        self._closing.set()
        self._thread.join(timeout=2)

    def _run(self):
        previous = None
        try:
            for frame, origin in self._desktop.capture_loop():
                began = time.monotonic()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for x, y, w, h in self._masks():  # 自己的狀態列不算畫面內容
                    x, y = x - origin[0], y - origin[1]
                    gray[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 128
                small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                changed = previous is None or previous.shape != small.shape or \
                    np.count_nonzero(cv2.absdiff(previous, small) > 12) > 12  # 游標閃爍約 5 個點，不算
                previous = small
                with self._cond:
                    self.gray, self.origin, self.captured_at = gray, origin, began
                    self.seq += 1
                    self.recent.append(began)
                    if changed:
                        self.last_change = time.monotonic()
                    self._cond.notify_all()
                if self._closing.wait(max(0.0, self._interval - (time.monotonic() - began))):
                    return
        except Exception as exc:
            with self._cond:
                self.error = exc
                self._cond.notify_all()

    def next_frame(self, timeout: float = 3.0) -> np.ndarray:
        """等到呼叫之後才開始擷取的一張畫面，確保不是舊的。"""
        asked = time.monotonic()
        with self._cond:
            ok = self._cond.wait_for(lambda: self.error or self.captured_at >= asked, timeout)
            if self.error:
                raise ControlError(f"無法擷取畫面：{type(self.error).__name__}: {self.error}")
            if not ok:
                raise ControlError("畫面擷取沒有回應")
            if self.gray.std() < 0.5:
                raise ControlError("擷取到的畫面是空白的（螢幕鎖定、休眠，或系統不允許擷取）")
            return self.gray

    @property
    def fps(self) -> float:
        r = list(self.recent)
        return (len(r) - 1) / (r[-1] - r[0]) if len(r) > 1 and r[-1] > r[0] else 0.0


class ControlAgent:
    def __init__(self, desktop, ask, status=lambda text: None, on_step=lambda *a: None,
                 masks=lambda: [], finder: TextFinder | None = None, locator=None, dodge=lambda: None):
        """ask(text, 目標框或 None) -> bool 要等到使用者回答；locator 是 Windows 的 UI Automation，可沒有。"""
        self.desktop, self._ask, self.status, self.on_step = desktop, ask, status, on_step
        self._dodge = dodge  # 請狀態列換到畫面另一端
        self.masks, self.finder, self.locator = masks, finder or TextFinder(), locator
        self.watcher = ScreenWatcher(desktop, masks)
        self.stop_event = threading.Event()
        self._takeover = threading.Event()
        self._expected = None
        self._own_esc = 0
        self._last_esc = 0.0
        self._asking = False

    # 使用者介入 -----------------------------------------------------------
    def _on_key(self, key, injected=False):
        if getattr(key, "name", None) == "esc":
            if self._own_esc > 0:
                self._own_esc -= 1
                return
            now = time.monotonic()
            if now - self._last_esc <= ESC_WINDOW:
                self.stop_event.set()
            self._last_esc = now
        elif not injected and self._keys_reveal_user and not self._asking:
            self._takeover.set()

    @property
    def _keys_reveal_user(self) -> bool:
        from .desktop import WINDOWS  # 只有 Windows 分得出按鍵是人按的還是程式送的
        return WINDOWS

    def _check(self):
        """每個小動作前都要呼叫：停止優先，其次是使用者拿回滑鼠。"""
        if self.stop_event.is_set():
            raise Stopped
        if self._expected is not None:
            x, y = self.desktop.position()
            if abs(x - self._expected[0]) > TAKEOVER_PIXELS or abs(y - self._expected[1]) > TAKEOVER_PIXELS:
                self._takeover.set()
        if self._takeover.is_set():
            if not self.ask("你動了滑鼠或鍵盤，所以已暫停。要從目前這一步繼續嗎？"):
                raise Stopped
            raise _Resume

    def ask(self, text: str, target: tuple | None = None) -> bool:
        home = self._expected
        self._asking = True
        try:
            answer = self._ask(text, target)
        finally:
            self._asking = False
        if self.stop_event.is_set():
            raise Stopped
        self._settle_pointer()
        if answer and home:  # 你按「允許」時滑鼠停在狀態列上；放回原位，否則接下來會點在、捲在狀態列上
            self._expected = home
            self.desktop.move(*home)
        return answer

    def _settle_pointer(self):
        """等使用者的手離開滑鼠，再把目前位置當成新的基準。"""
        last, since = self.desktop.position(), time.monotonic()
        while time.monotonic() - since < 0.4:
            if self.stop_event.wait(0.05):
                raise Stopped
            now = self.desktop.position()
            if now != last:
                last, since = now, time.monotonic()
        self._expected = last
        self._takeover.clear()

    def _sleep(self, seconds: float):
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self._check()
            self.stop_event.wait(min(0.05, left))
        self._check()

    def _after_action(self, quiet: float = 0.25, timeout: float = 2.0):
        """動作做完後等畫面靜下來。這裡只看停止、不看接手：動作已經做了，不能因為接手而重做一次。"""
        end = time.monotonic() + timeout
        wait = 0.15
        while True:
            if self.stop_event.wait(wait):
                raise Stopped
            now = time.monotonic()
            if now >= end or now - self.watcher.last_change >= quiet:
                return
            wait = 0.05

    # 主流程 --------------------------------------------------------------
    def run(self, steps: list[Step], preview: bool = False) -> tuple[bool, str]:
        lines: list[str] = []
        for step in steps:  # 先整串檢查，有禁止的步驟就一步都不做
            verdict, reason = safety.check_step(step)
            if verdict == safety.BLOCK:
                return False, f"沒有執行任何動作：{reason}。"
        listener = None
        index = 0
        try:
            self.watcher.start()
            if not preview:
                try:
                    listener = self.desktop.listen(self._on_key)
                except Exception as exc:
                    raise ControlError(f"無法監聽 Esc 停止鍵，為了安全不執行（{exc}）")
                self._settle_pointer()
            for index, step in enumerate(steps, 1):
                self.status(f"{index}/{len(steps)}　{step.raw[:40]}")
                self.on_step(index, step, "start", "")
                while True:
                    try:
                        note = self._preview(step) if preview else self._do(step)
                        break
                    except _Resume:
                        continue
                lines.append(f"✓ {index}. {step.raw}" + (f"（{note}）" if note else ""))
                self.on_step(index, step, "done", note)
            head, ok = ("預覽完成，沒有動滑鼠鍵盤" if preview else "全部完成"), True
        except (Stopped, ControlError) as exc:
            why = str(exc) or "你按了停止"
            lines.append(f"✗ {index}. {steps[index - 1].raw}" if index else "✗ 尚未開始")
            lines += [f"－ {i}. {s.raw}（沒有執行）" for i, s in enumerate(steps[index:], index + 1)]
            head, ok = f"已停止：{why}", False
        finally:
            fps = self.watcher.fps
            self.watcher.close()
            if listener:
                listener.stop()
        return ok, "\n".join([f"{head}（畫面監看約每秒 {fps:.0f} 張）", *lines])

    def _preview(self, step: Step) -> str:
        verdict, reason = safety.check_step(step)
        note = f"執行時會先問你：{reason}" if verdict == safety.CONFIRM else ""
        if step.target and step.kind in ("click", "type", "wait_for"):
            m = self._locate(step, FIND_TIMEOUT)
            x, y = self._to_screen(*m.center)
            note = "；".join(filter(None, (f"找到，在 ({x}, {y})", "旁邊緊接著其他文字，可能是別的按鈕，執行時會先問你" if m.partial else "看起來像但不確定，執行時會先問你" if m.doubtful else "", note)))
        return note

    def _do(self, step: Step) -> str:
        self._check()
        return getattr(self, f"_do_{step.kind}")(step)

    # 找目標 --------------------------------------------------------------
    def _to_screen(self, x: int, y: int) -> tuple[int, int]:
        ox, oy = self.watcher.origin
        return x + ox, y + oy

    def _find_all(self, step: Step) -> list[Match]:
        found = self._find_label(step.target)
        if not found and step.short:
            # 「登入按鈕」找不到就找「登入」。連結／選項常是名稱的一部分（複製連結≠複製），要先問
            sure = step.target.endswith("按鈕") or step.target.lower().endswith("button")
            found = [replace(m, doubtful=m.doubtful or not sure, name=m.name or step.short)
                     for m in self._find_label(step.short)]
        return found

    def _find_label(self, target: str) -> list[Match]:
        gray = self.watcher.next_frame()
        if self.locator:
            found = self.locator.find(target, self.watcher.origin, gray.shape)
            if found:
                return found
        return self.finder.find(gray, target)

    def _locate(self, step: Step, timeout: float) -> Match:
        began = time.monotonic()
        deadline, dodged = began + timeout, False
        while True:
            found = self._find_all(step)
            if step.kind == "type" and any(m.is_edit for m in found):
                found = [m for m in found if m.is_edit]  # 標籤和輸入框常回報同一個名稱
            if step.nth:
                found = sorted(found, key=lambda m: (m.center[1] // 12, m.x))
                if len(found) >= step.nth:
                    return found[step.nth - 1]
            elif len(found) == 1:
                return found[0]
            elif len(found) > 1:
                raise ControlError(f"畫面上有 {len(found)} 個「{step.target}」，不確定是哪一個。"
                                   f"請改說「第2個 {step.target}」（由上到下、由左到右數）")
            if not dodged and time.monotonic() > began + min(1.5, timeout / 3):
                self._dodge()  # 可能被自己的狀態列遮住了
                dodged = True
            if time.monotonic() >= deadline:
                extra = f"（只找到 {len(found)} 個）" if step.nth and found else ""
                raise ControlError(f"畫面上找不到「{step.target}」{extra}")
            self._sleep(0.1)

    def _surroundings(self, m: Match) -> np.ndarray:
        """標籤四周的畫面（標籤本身塗平），用來分辨兩顆同名的按鈕。"""
        dx, dy = 70, 16
        padded = cv2.copyMakeBorder(self.watcher.gray, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
        area = padded[m.y:m.y + m.h + 2 * dy, m.x:m.x + m.w + 2 * dx].copy()
        area[dy - 3:-dy + 3, dx - 3:-dx + 3] = np.median(area)
        return cv2.GaussianBlur(area, (3, 3), 0)

    def _patch(self, m: Match) -> np.ndarray:
        return self.watcher.gray[m.y:m.y + m.h, m.x:m.x + m.w].copy()

    def _still_there(self, m: Match, patch: np.ndarray, fresh: bool = False) -> bool:
        """目標還在原位嗎？取絕對值，滑鼠移上去時按鈕反白也算同一個。"""
        gray = self.watcher.next_frame() if fresh else self.watcher.gray
        roi = gray[max(0, m.y - 2):m.y + m.h + 2, max(0, m.x - 2):m.x + m.w + 2]
        if roi.shape[0] < patch.shape[0] or roi.shape[1] < patch.shape[1] or roi.std() < 3:
            return False
        return float(np.abs(cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)).max()) > 0.75

    def _guard_window(self, window, what: str):
        if window is not None and safety.blocked_app(window.app):
            raise ControlError(f"{what}是「{window.app}」（終端機、系統管理或密碼管理程式），不操作")
        if window is None or not window.app:
            if not self.ask(f"認不出{what}是哪個程式，仍要繼續嗎？"):
                raise ControlError("你沒有同意在無法辨識的視窗上操作")

    def _glide(self, x: int, y: int, still_ok) -> bool:
        x0, y0 = self.desktop.position()
        count = int(np.clip(np.hypot(x - x0, y - y0) / 60, 4, 16))
        for i in range(1, count + 1):
            self._check()
            if not still_ok():
                return False
            t = i / count
            t = t * t * (3 - 2 * t)
            # 基準是「我要它去的地方」，不能事後讀回來，否則剛好在這時候接手會被當成自己移的
            self._expected = (round(x0 + (x - x0) * t), round(y0 + (y - y0) * t))
            self.desktop.move(*self._expected)
            self.stop_event.wait(0.015)
        return True

    def _click_at(self, step: Step, point_of, button="left", count=1) -> str:
        """邊移動邊盯著目標；目標跑掉就重找，最多 MAX_ATTEMPTS 次。"""
        verdict, reason = safety.check_step(step)
        agreed = None  # 使用者同意的（或第一次看到的）目標周圍長什麼樣子
        for _ in range(MAX_ATTEMPTS + 2):  # 多的兩次留給「問完重找」與狀態列讓開
            m = self._locate(step, FIND_TIMEOUT)
            changed = agreed is not None and not _same_place(agreed, (m, self._surroundings(m)))
            if changed or agreed is None and (verdict == safety.CONFIRM or m.partial or m.doubtful or safety.is_risky_label(m.name)):
                swapped = changed and f"「{step.target}」的位置或周圍內容變了，可能已經是另一個按鈕。框起來的是你要的嗎？"
                if step.short and m.name == step.short:
                    unsure = f"找不到「{step.target}」，只找到「{step.short}」。框起來的是你要的嗎？"
                else:
                    unsure = m.doubtful and f"找到一段很像「{step.target}」的文字，但字太小或太模糊，我不確定。框起來的是你要的嗎？"
                agreed = (m, self._surroundings(m))
                if not self.ask(swapped or reason or unsure or f"找到「{m.name or step.target}」，但旁邊緊接著其他文字，"
                                          "它可能是另一個按鈕（例如找「儲存」卻配到「不要儲存」）。框起來的是你要的嗎？",
                                (*self._to_screen(m.x, m.y), m.w, m.h)):
                    raise ControlError("你沒有同意這個動作")
                continue  # 等你回答時畫面可能變了，重找；換成別的目標會再問一次
            if agreed is None:
                agreed = (m, self._surroundings(m))
            patch = self._patch(m)
            x, y = self._to_screen(*point_of(m))
            if any(rx <= x < rx + rw and ry <= y < ry + rh for rx, ry, rw, rh in self.masks()):
                self._dodge()
                self._sleep(0.4)
                continue
            if not self._glide(x, y, lambda: self._still_there(m, patch)):
                continue
            self._guard_window(self.desktop.window_at(x, y), "目標視窗")
            self._check()
            if not self._still_there(m, patch, fresh=True):
                continue
            self._check()
            before = time.monotonic()
            self.desktop.click(button, count)
            self._after_action()
            return "" if self.watcher.last_change > before else "點了，但畫面沒有明顯變化"
        raise ControlError(f"「{step.target}」一直在移動，試了 {MAX_ATTEMPTS} 次都點不準")

    # 各種步驟 -------------------------------------------------------------
    def _do_click(self, step: Step) -> str:
        return self._click_at(step, lambda m: m.center, step.button, step.count)

    def _do_wait(self, step: Step) -> str:
        self._sleep(step.amount)
        return ""

    def _do_wait_for(self, step: Step) -> str:
        self._locate(step, WAIT_FOR_TIMEOUT)
        return "已出現"

    def _do_scroll(self, step: Step) -> str:
        self._guard_window(self.desktop.window_at(*self.desktop.position()), "游標下的視窗")
        before = time.monotonic()
        left = abs(int(step.amount))
        while left:
            try:
                self._check()
            except _Resume:
                continue  # 接著捲剩下的格數，不從頭來
            left -= 1
            self.desktop.scroll(1 if step.amount > 0 else -1)
            self.stop_event.wait(0.03)
        self._after_action()
        return "" if self.watcher.last_change > before else "畫面沒有捲動，可能已經到底"

    def _do_type(self, step: Step) -> str:
        if step.target:
            def box_center(m: Match):
                if m.is_edit:
                    return m.center
                box = find_input_box(self.watcher.gray, m)
                if box is None:
                    raise ControlError(f"找到「{step.target}」，但看不出旁邊哪裡是輸入框。"
                                       "可以先用「點擊」點進輸入框，再下「輸入 …」")
                return box[0] + box[2] // 2, box[1] + box[3] // 2
            self._click_at(step, box_center)
        window = self.desktop.active_window()
        self._guard_window(window, "目前輸入的視窗")
        focus = self.locator.focus_kind() if self.locator else None
        if focus == "password":
            raise ControlError("游標在密碼欄裡，請自己輸入")
        verdict, question = safety.check_step(step)
        if not step.target and focus != "edit" and verdict == safety.OK:
            verdict, question = safety.CONFIRM, "我看不出游標在哪一種欄位。確定不是密碼欄，要在那裡打字嗎？"
        if verdict == safety.CONFIRM:
            if not self.ask(question):
                raise ControlError("你沒有同意這個動作")
            if self.desktop.active_window() != window:
                raise ControlError("回答期間視窗焦點改變了，沒有打字")
        # 有變化不代表打對：打完要「多出」剛打的字才算確認（太長的會捲出輸入框，只看最後一段）
        tail = step.text.strip()[-12:]
        checkable = any(c.isalnum() for c in tail)
        already = self.finder.find(self.watcher.next_frame(), tail, loose=True) if checkable else []
        before = time.monotonic()
        size = self.desktop.TYPE_CHUNK
        for i in range(0, len(step.text), size):
            try:
                self._check()
            except _Resume:
                if i:  # 一個字都還沒打就沒有重複的問題，繼續即可
                    raise ControlError(f"打到第 {i} 個字時你接手了，為了避免重複輸入，剩下的沒有打")
            if self.desktop.active_window() != window:
                raise ControlError(f"打到第 {i} 個字時視窗焦點跑掉了，剩下的沒有打")
            self.desktop.type_text(step.text[i:i + size])
            self.stop_event.wait(0.012)
        self._after_action()
        if self.watcher.last_change <= before:
            raise ControlError("打完字但畫面沒有任何變化，可能沒有打進輸入框")
        now = self.finder.find(self.watcher.next_frame(), tail, loose=True) if checkable else []
        if len(now) <= len(already):  # 比數量，不比位置：畫面捲動也會讓舊的字換位置
            return f"送出 {len(step.text)} 個字，但畫面上沒認出來，請看一下有沒有打對"
        return f"{len(step.text)} 個字，畫面上看得到"

    def _press(self, keys: tuple[str, ...]):
        if keys[-1] == "esc":
            self._own_esc += 1
        self.desktop.tap(keys)

    def _do_keys(self, step: Step) -> str:
        window = self.desktop.active_window()
        self._guard_window(window, "目前的視窗")
        verdict, reason = safety.check_step(step)
        if verdict == safety.CONFIRM:
            if not self.ask(reason):
                raise ControlError("你沒有同意這個動作")
            if self.desktop.active_window() != window:
                raise ControlError("回答期間視窗焦點改變了，沒有按下按鍵")
        self._check()
        self._press(step.keys)
        self._after_action()
        return ""

    def _do_open(self, step: Step) -> str:
        if not self.ask(safety.check_step(step)[1]):
            raise ControlError("你沒有同意這個動作")
        try:
            self._press(("cmd",))
            self._sleep(0.8)
            self._in_start_menu()
            self.desktop.type_text(step.target)
            self._sleep(1.2)  # 等搜尋結果排好，太早按 Enter 會開到別的
            self._in_start_menu()
        except _Resume:  # 重來會把字打進別的視窗，所以不重來
            raise ControlError("開啟程式的途中你接手了，已停在這裡")
        self._press(("enter",))
        self._after_action(0.6, 5)
        return "已送出，請看一下開的是不是你要的程式"

    def _in_start_menu(self):
        window = self.desktop.active_window()
        if window is None or window.app.lower().removesuffix(".exe") not in _START_MENU_APPS:
            raise ControlError("開始功能表沒有打開，沒有繼續")


def _same_place(old: tuple, new: tuple) -> bool:
    """同名的東西換了地方，就可能是另一個按鈕（例如跳出來的廣告也有「下載」）。"""
    (m, a), (n, b) = old, new
    if abs(m.x - n.x) > MAX_SHIFT or abs(m.y - n.y) > MAX_SHIFT or a.shape != b.shape:
        return False
    ink = (cv2.absdiff(a, np.full_like(a, int(np.median(a)))) > 40) | (cv2.absdiff(b, np.full_like(b, int(np.median(b)))) > 40)
    different = cv2.absdiff(a, b) > 40
    return np.count_nonzero(different) <= max(25, 0.3 * np.count_nonzero(ink))


class _Resume(Exception):
    """使用者接手後同意繼續，從目前步驟重新開始。"""
