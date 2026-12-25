"""在螢幕畫面上找文字與輸入框（自製，不用任何訓練好的模型）。

作法：把要找的文字用系統字型自己畫出來，跟畫面做正規化相關比對；整句找到候選位置後
再「逐字」核對，避免「登入」配到「登出」這種只差一個字的錯誤。只能回答「這段文字在
哪裡」，不能讀出畫面上任意文字，也不懂圖示。
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COARSE = 0.50   # 整句比對門檻，只用來挑候選
CHAR_MIN = 0.72  # 每一個字都要達到的門檻
SIZES = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 32)
MAX_CANDIDATES = 40

_WIN_FONTS = ("msjh.ttc", "segoeui.ttf", "msyh.ttc", "mingliu.ttc", "arial.ttf")
_LINUX_FONTS = ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


@dataclass(frozen=True)
class Match:
    x: int
    y: int
    w: int
    h: int
    score: float          # 最不像的那個字的分數
    font: str = ""
    size: float = 0.0
    sign: int = 1         # 1＝深字淺底，-1＝淺字深底
    fit: float = 0.0      # 整句的相關分數，用來挑最合的字型與大小
    partial: bool = False  # 左右緊鄰還有其他文字，代表只認得標籤的一部分
    name: str = ""        # 作業系統回報的完整名稱（只有 uia.py 會填）
    is_edit: bool = False

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


def _is_cjk(text: str) -> bool:
    return any("\u2e80" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" for c in text)


@lru_cache(maxsize=2)
def _fonts(cjk: bool) -> tuple[str, ...]:
    if sys.platform == "win32":
        root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        found = [str(root / f) for f in _WIN_FONTS if (root / f).exists()]
        latin_only = ("segoeui.ttf", "arial.ttf")
    else:
        found = [f for f in _LINUX_FONTS if Path(f).exists()]
        latin_only = ("DejaVuSans.ttf", "LiberationSans-Regular.ttf")
    if cjk:
        found = [f for f in found if not f.endswith(latin_only)]
    return tuple(found)


@lru_cache(maxsize=512)
def _render(text: str, font_path: str, size: float):
    """回傳 (整句樣板, [(每個字的 x 起點, 終點)])，已裁到有筆畫的範圍；畫不出來回傳 None。"""
    font = ImageFont.truetype(font_path, size)
    width = int(font.getlength(text)) + 2 * int(size) + 4
    pad = int(size)
    image = Image.new("L", (width, int(size * 2.2)), 255)
    ImageDraw.Draw(image).text((pad, int(size * 0.4)), text, font=font, fill=0)
    arr = np.asarray(image)
    ys, xs = np.where(arr < 160)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min() - 1, xs.max() + 2, ys.min() - 1, ys.max() + 2
    spans = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        a = pad + font.getlength(text[:i]) - x0
        b = pad + font.getlength(text[:i + 1]) - x0
        spans.append((max(0, int(a)), min(x1 - x0, int(np.ceil(b)))))
    return arr[y0:y1, x0:x1].copy(), spans


@lru_cache(maxsize=2048)
def _glyphs(ch: str, font_path: str, size: float) -> tuple[np.ndarray, ...]:
    """同一個字的幾種畫法：系統字型微調版，加上四種次像素位移的平滑版。

    瀏覽器與 Windows 會把字放在非整數像素位置，只用一種畫法時正確的字也可能只有 0.6 分。
    """
    pieces = []
    plain = _render(ch, font_path, size)
    if plain is not None:
        pieces.append(plain[0])
    scale = 4
    font = ImageFont.truetype(font_path, size * scale)
    side = int(size * 2.2) * scale
    for shift in range(scale):
        image = Image.new("L", (side, side), 255)
        ImageDraw.Draw(image).text((int(size * 0.4) * scale + shift, int(size * 0.4) * scale), ch, font=font, fill=0)
        small = np.asarray(image.resize((side // scale, side // scale), Image.Resampling.BOX))
        ys, xs = np.where(small < 200)
        if len(xs):
            pieces.append(small[ys.min():ys.max() + 1, max(0, xs.min() - 1):xs.max() + 2].copy())
    return tuple(p for p in pieces if p.std() > 1)


def _verify_chars(gray: np.ndarray, x: int, y: int, height: int, text: str, spans, sign: int,
                  font: str, size: float) -> tuple[float, int, int]:
    """逐字比對，漂移量會累加，長句的字距誤差才不會誤判。回傳 (最不像的那個字的分數, 實際左緣, 實際右緣)。"""
    worst, drift = 1.0, 0.0
    chars = [c for c in text if not c.isspace()]
    mixed = _is_cjk(text)
    first, last = None, x
    for ch, (a, b) in zip(chars, spans):
        other_font = mixed and ch.isascii()  # 中英混排時，瀏覽器常用另一套字型畫英文，寬度也不同
        slack = round(size / 2) if other_font else 2
        left = int(round(x + a + drift))
        rx, ry = max(0, left - slack), max(0, y - 2)
        best, best_center, best_left, best_right = 0.0, None, 0, 0
        fonts = (font, *(f for f in _fonts(False) if f != font)) if other_font else (font,)
        for piece in (p for f in fonts for p in _glyphs(ch, f, size)):
            ph, pw = piece.shape
            roi = gray[ry:y + height + 2, rx:rx + max(b - a, pw) + 2 * slack]
            if roi.shape[0] < ph or roi.shape[1] < pw or roi.std() < 3:
                continue
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(roi, piece, cv2.TM_CCOEFF_NORMED) * sign)
            if score > best:
                best, best_left, best_right = score, rx + loc[0], rx + loc[0] + pw
                best_center = best_left + pw / 2
        if best_center is None:
            return 0.0, x, x
        worst = min(worst, best)
        if worst < CHAR_MIN:
            return worst, x, x
        first = best_left if first is None else first
        last = best_right
        if not other_font and ch not in "ilI.,|:;'!1":  # 太細的字定位不準，不拿來修正漂移
            drift += float(np.clip(best_center - (x + (a + b) / 2 + drift), -1, 1))
    return worst, x if first is None else first, last


def _scan(gray: np.ndarray, text: str, font: str, size: float) -> list[Match]:
    rendered = _render(text, font, size)
    if rendered is None:
        return []
    template, spans = rendered
    h, w = template.shape
    if h > gray.shape[0] or w > gray.shape[1]:
        return []
    result = np.nan_to_num(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED), posinf=0, neginf=0)
    strength = np.abs(result)
    matches = []
    for _ in range(MAX_CANDIDATES):
        _, coarse, _, (x, y) = cv2.minMaxLoc(strength)
        if coarse < COARSE:
            break
        sign = 1 if result[y, x] > 0 else -1
        score, left, right = _verify_chars(gray, x, y, h, text, spans, sign, font, size)
        if score >= CHAR_MIN:
            matches.append(Match(left, y, right - left, h, round(float(score), 3), font, size, sign, fit=float(coarse)))
        strength[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = 0
    return matches


def _overlaps(a: Match, b: Match) -> bool:
    ix = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    iy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return ix > 0 and iy > 0 and ix * iy > 0.3 * min(a.w * a.h, b.w * b.h)


def _ink_beside(gray: np.ndarray, m: Match, gap: int) -> bool:
    """標籤左右 gap 像素內有沒有其他筆畫；緊貼的 1 像素可能是自己的平滑邊，不看。"""
    inner = gray[m.y:m.y + m.h, m.x:m.x + m.w]
    contrast = float(inner.max()) - float(inner.min())
    for a, b in ((m.x - 1 - gap, m.x - 1), (m.x + m.w + 1, m.x + m.w + 1 + gap)):
        strip = gray[m.y:m.y + m.h, max(0, a):max(0, b)]
        # 逐欄看上下變化：按鈕直邊框整欄同色不算，有變化的才是筆畫
        if strip.size and float((strip.max(axis=0).astype(int) - strip.min(axis=0)).max()) > 0.45 * contrast:
            return True
    return False


class TextFinder:
    """在灰階畫面上找一段文字。沒有完整標籤時才回傳只配到一部分的，並標成 partial。"""

    def __init__(self, workers: int | None = None):
        self._pool = ThreadPoolExecutor(workers or min(8, os.cpu_count() or 4))

    def find(self, gray: np.ndarray, text: str, loose: bool = False) -> list[Match]:
        """loose：只問「看不看得到」，不管前後有沒有緊鄰的筆畫（例如輸入框裡的游標）。"""
        text = " ".join(text.split())
        if not text:
            return []
        fonts = _fonts(_is_cjk(text))
        if not fonts:
            raise RuntimeError("找不到可用的系統字型，無法在畫面上找文字")
        combos = [(f, float(s)) for s in SIZES for f in fonts]
        for variant in dict.fromkeys((text, text.capitalize(), text.title(), text.upper(), text.lower())):
            found = self._collect(gray, variant, combos, loose)
            if found:
                return found
        return []

    def _collect(self, gray, text, combos, loose) -> list[Match]:
        raw = [m for ms in self._pool.map(lambda c: _scan(gray, text, *c), combos) for m in ms]
        kept: list[Match] = []
        for m in sorted(raw, key=lambda m: -m.fit):
            if not any(_overlaps(m, k) for k in kept):
                kept.append(m)
        if loose:
            return kept
        cjk = _is_cjk(text)
        if not cjk:
            # 英文要是完整單字；"ok" 不可以配到 "look" 裡面
            kept = [m for m in kept if not _ink_beside(gray, m, max(2, round(m.size * 0.12)))]
        # 中文以字距判斷（空一格就算另一個標籤）；英文要連隔一個空格的字也算，「Don't save」不能當成「save」
        kept = [replace(m, partial=_ink_beside(gray, m, max(3, round(m.size * (0.2 if cjk else 0.45))))) for m in kept]
        return [m for m in kept if not m.partial] or kept


def _looks_like_button(gray: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """框裡有置中的文字就是按鈕；輸入框是空的，或文字靠左。"""
    inner = gray[y + 4:y + h - 4, x + 4:x + w - 4]
    if not inner.size:
        return True
    ink = np.where(inner.max(axis=0).astype(int) - inner.min(axis=0) > 50)[0]
    if len(ink) < 3:
        return False
    return abs(int(ink[0]) - (inner.shape[1] - 1 - int(ink[-1]))) <= 4 + 0.1 * w


def find_input_box(gray: np.ndarray, m: Match) -> tuple[int, int, int, int] | None:
    """標籤對應的輸入框 (x, y, w, h)：先看標籤是不是框內的提示文字，再看右邊，最後看下面。"""
    pad_x, pad_y = 700, 90
    x0, y0 = max(0, m.x - 60), max(0, m.y - 40)
    roi = gray[y0:m.y + m.h + pad_y, x0:m.x + m.w + pad_x]
    edges = cv2.Canny(roi, 20, 60)
    contours, _ = cv2.findContours(cv2.dilate(edges, np.ones((2, 2), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    inside, right, below = [], [], []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 60 or not 16 <= h <= 70 or w < 2 * h:
            continue
        # 上下兩條邊都要是連續的線，才是框，不是一排字
        top = edges[y:y + 4, x + 4:x + w - 4].max(axis=0).mean() / 255
        bottom = edges[y + h - 4:y + h, x + 4:x + w - 4].max(axis=0).mean() / 255
        if min(top, bottom) < 0.85:
            continue
        x, y = x + x0, y + y0
        if _looks_like_button(gray, x, y, w, h):
            continue
        cx, cy = m.center
        if x <= m.x and m.x + m.w <= x + w and y <= cy <= y + h:
            inside.append((w * h, (x, y, w, h)))
        elif x >= m.x + m.w - 4 and y <= cy <= y + h:
            right.append((x - m.x - m.w, (x, y, w, h)))
        elif 0 <= y - m.y - m.h + 4 <= 40 and x - 30 <= m.x <= x + w:
            below.append((y - m.y, (x, y, w, h)))
    for group in (inside, right, below):
        if group:
            return min(group)[1]
    return None
