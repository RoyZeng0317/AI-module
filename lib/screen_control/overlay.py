"""畫面上方的狀態列：顯示目前步驟、「停止」按鈕、風險動作的「允許／不要」。

必須在主執行緒跑 Tk，所以 agent 在背景執行緒，兩邊只用 queue 溝通。點它不會搶走目標
視窗的焦點（X11 用 override-redirect，Windows 另設 WS_EX_NOACTIVATE）。
"""
from __future__ import annotations

import ctypes
import queue
import sys
import tkinter as tk

BG, FG, WARN = "#1f2937", "#f9fafb", "#fbbf24"


class Overlay:
    def __init__(self, on_stop):
        self._on_stop = on_stop
        self._answer = None
        self._edges: list[tk.Toplevel] = []
        self._queue: queue.Queue = queue.Queue()
        self.rect = self._leaving = (0, 0, 0, 0)
        self._at_bottom, self._text = False, ""
        self.root = root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=BG, padx=14, pady=8)
        self._label = tk.Label(root, bg=BG, fg=FG, font=("Microsoft JhengHei UI", 11), justify="left", wraplength=560)
        self._label.pack(side="left")
        self._stop = tk.Button(root, text="停止", command=self._stopped, bg="#dc2626", fg="white", relief="flat", padx=10, takefocus=0)
        self._stop.pack(side="right", padx=(12, 0))
        self._no = tk.Button(root, text="不要", command=lambda: self._reply(False), relief="flat", padx=10, takefocus=0)
        self._yes = tk.Button(root, text="允許", command=lambda: self._reply(True), bg=WARN, relief="flat", padx=10, takefocus=0)
        self._show("準備中…")
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            hwnd = ctypes.c_void_p(user32.GetParent(root.winfo_id()) or root.winfo_id())
            style = user32.GetWindowLongW(hwnd, -20)
            user32.SetWindowLongW(hwnd, -20, style | 0x08000000 | 0x80)  # NOACTIVATE | TOOLWINDOW
        root.after(30, self._poll)

    # 任何執行緒都可以呼叫 ---------------------------------------------------
    def status(self, text: str):
        self._queue.put(("status", text, None))

    def ask(self, text: str, answer, target=None):
        """answer(bool) 會在使用者按下按鈕時被呼叫；target 是要框起來給使用者看的 (x, y, w, h)。"""
        self._queue.put(("ask", text, (answer, target)))

    def dodge(self):
        """換到畫面另一端（上↔下），讓出被遮住的地方。"""
        self._queue.put(("dodge", "", None))

    def close(self):
        self._queue.put(("close", "", None))

    def masks(self):
        return [r for r in (self.rect, self._leaving) if r[2]]

    # Tk 執行緒 -------------------------------------------------------------
    def _poll(self):
        try:
            while True:
                kind, text, answer = self._queue.get_nowait()
                if kind == "close":
                    self.root.destroy()
                    return
                if kind == "dodge":
                    self._at_bottom = not self._at_bottom
                    self._show(self._text)
                    continue
                self._answer, target = answer or (None, None)
                self._frame(target)
                self._show(text)
        except queue.Empty:
            pass
        self.root.after(30, self._poll)

    def _frame(self, target):
        """在目標四周畫框。離標籤 6 像素，不會蓋到比對用的範圍。"""
        for edge in self._edges:
            edge.destroy()
        self._edges = []
        if not target:
            return
        x, y, w, h = target
        gap, thick = 6, 3
        for ex, ey, ew, eh in ((x - gap - thick, y - gap - thick, w + 2 * (gap + thick), thick),
                               (x - gap - thick, y + h + gap, w + 2 * (gap + thick), thick),
                               (x - gap - thick, y - gap, thick, h + 2 * gap), (x + w + gap, y - gap, thick, h + 2 * gap)):
            edge = tk.Toplevel(self.root, bg=WARN)
            edge.overrideredirect(True)
            edge.attributes("-topmost", True)
            edge.geometry(f"{ew}x{eh}+{ex}+{ey}")
            self._edges.append(edge)

    def _show(self, text: str):
        self._text = text
        asking = self._answer is not None
        self._label.configure(text=("⚠ " if asking else "● ") + text, fg=WARN if asking else FG)
        for button in (self._no, self._yes):
            if asking:
                button.pack(side="right", padx=(8, 0))
            else:
                button.pack_forget()
        self.root.update_idletasks()
        w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        x = (self.root.winfo_screenwidth() - w) // 2
        y = self.root.winfo_screenheight() - h - 60 if self._at_bottom else 8  # 60：避開工作列
        old, self.rect = self.rect, (x, y, w, h)
        self._leaving = old  # 改完位置之前舊的那塊也要遮，避免有一瞬間被自己看到
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.lift()
        self.root.update_idletasks()
        self.root.after(200, lambda: setattr(self, "_leaving", (0, 0, 0, 0)))

    def _reply(self, value: bool):
        answer, self._answer = self._answer, None
        self._frame(None)
        if answer:
            self._show("繼續…" if value else "已取消")
            answer(value)

    def _stopped(self):
        self._show("停止中…")
        self._on_stop()
