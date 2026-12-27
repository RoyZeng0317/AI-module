"""找出照片裡的文字行（從零訓練的小型 U-Net）。

swin_handwriting.py 一次只能讀一行，所以要先知道每一行在哪裡。固定的亮度規則遇到木桌、陰影、
每行斜度不同、旁邊有電路圖的照片就會切錯；這裡改成讓模型學「哪些像素是文字行的中線」，
再沿著中線把每一行拉平、裁緊，裁出來的樣子才會跟辨識模型訓練時看到的一樣。

訓練頁面是即時合成的：把真人手寫的文字行、算式、電路圖貼到紙上，再加上桌面、透視、陰影與雜訊，
所以每個像素的答案都是已知的，不需要人工標註。

用法：
    python tranning/text_lines.py --train data/handwriting/iam/train.json data/handwriting/casia/train.json \
        --val data/handwriting/iam/val.json data/handwriting/casia/val.json --gnt-dir data/handwriting/hwdb1
    python tranning/text_lines.py --show photo.jpg --save boxes.png      # 把找到的行畫出來看
"""

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from train_utils import fraction, limit_cpu, open_image, positive_int, run_cli

DEFAULT_OUT_DIR = Path(__file__).parent / "text_line_runs"
PAGE = 1024             # 找行時把照片的長邊縮到這個大小
STRIDE = 2              # 輸出是輸入的一半大
BAND = 0.5              # 標註的帶子高度是行高的一半，上下兩行才不會黏在一起
WIDTHS = (16, 24, 48, 80, 128)


# ---------------------------------------------------------------- 模型

def _block(inside: int, outside: int, dilation: int = 1) -> nn.Sequential:
    layers = []
    for a, b in ((inside, outside), (outside, outside)):
        layers += [nn.Conv2d(a, b, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(b),
                   nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class LineFinder(nn.Module):
    """輸入 (N, 1, H, W) 的灰階圖，輸出一半大小的 logits：這個位置是不是文字行的中線帶。"""

    def __init__(self, widths: tuple[int, ...] = WIDTHS):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 5, stride=STRIDE, padding=2, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        self.down = nn.ModuleList([_block(widths[0], widths[0])]
                                  + [_block(a, b) for a, b in zip(widths, widths[1:])])
        self.context = _block(widths[-1], widths[-1], dilation=3)      # 看得夠遠，才分得出紙和桌面
        self.up = nn.ModuleList([_block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1])])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        x, skips = self.stem(x), []
        for i, block in enumerate(self.down):
            x = block(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        x = x + self.context(x)
        for block, skip in zip(self.up, skips[-2::-1]):
            x = block(torch.cat([F.interpolate(x, size=skip.shape[2:], mode="nearest"), skip], 1))
        return self.head(x)[:, 0]


# ---------------------------------------------------------------- 合成頁面

class Handwriting:
    """合成頁面用的素材：真人手寫的文字行，以及拼算式和電路圖標籤用的單字。"""

    SYMBOLS = "0123456789+-=×÷√()/<>.abcdefhiklmnrstvxyzABCDEFGILMNPQRSTUVWXZ"

    def __init__(self, manifests: list[Path], gnt_dir: Path | None = None, split: str = "train",
                 limit: int = 6000, seed: int = 0):
        rng = random.Random(seed)
        self.lines = []
        for manifest in manifests:
            records = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
            for record in rng.sample(records, min(limit, len(records))):
                if (ink := _ink_of(np.array(open_image(Path(manifest).parent / record["image"]).convert("L")))) is not None:
                    self.lines.append(ink)
        if not self.lines:
            raise ValueError("清單裡沒有可用的文字行")
        self.glyphs = defaultdict(list)
        if gnt_dir:
            from handwriting_data import CharBank
            bank = CharBank(None, gnt_dir)
            for char in self.SYMBOLS:
                for _ in range(40):
                    if (glyph := bank(char, 48, split, rng)) is not None \
                            and (ink := _ink_of(np.asarray(glyph), crop=False)) is not None:
                        self.glyphs[char].append(ink)


def _ink_of(gray: np.ndarray, crop: bool = True) -> np.ndarray | None:
    """白底黑字 → 墨水濃度（0 是紙、255 是最黑的筆畫），裁掉四周空白。"""
    low, high = np.percentile(gray, (1, 90))
    if high - low < 30:
        return None
    ink = np.clip((high - 8 - gray.astype(np.float32)) * 255 / (high - 8 - low), 0, 255).astype(np.uint8)
    if not crop:
        return ink
    rows, columns = np.flatnonzero((ink > 100).sum(1) > 1), np.flatnonzero((ink > 100).any(0))
    if len(rows) < 6 or len(columns) < 6:
        return None
    return ink[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


class PageMaker:
    """一次產生一張練習照片與答案。"""

    def __init__(self, source: Handwriting, seed: int = 0):
        self.source, self.rng = source, random.Random(seed)
        self.noise = np.random.default_rng(seed)

    # ---- 紙上的內容

    def _piece(self, height: int, width: int, short: bool = False) -> np.ndarray:
        """從一行手寫切出不超過 width 的一段，從字與字的空隙切開。"""
        ink = self.rng.choice(self.source.lines)
        ink = cv2.resize(ink, (max(6, round(ink.shape[1] * height / ink.shape[0] * self.rng.uniform(0.85, 1.15))),
                               height), interpolation=cv2.INTER_AREA)
        if short:                                 # 單獨一兩個字詞，例如標題、單字表、「解：」
            width = min(width, round(height * self.rng.uniform(1, 5)))
            start = self.rng.randint(0, max(0, ink.shape[1] - width))
            ink = ink[:, start:]
            empty = np.flatnonzero(ink.max(0) < 60)
            ink = ink[:, empty[0] if len(empty) and empty[0] < ink.shape[1] - 2 * height else 0:]
        elif self.rng.random() < 0.3:
            width = max(2 * height, round(width * self.rng.uniform(0.15, 0.8)))
        if ink.shape[1] > width:
            empty = np.flatnonzero(ink[:, :width].max(0) < 60)
            empty = empty[empty > min(width, 2 * height) * 0.5]
            ink = ink[:, :empty[-1] if len(empty) else width]
        columns = np.flatnonzero(ink.max(0) > 100)
        return ink[:, columns[0]:columns[-1] + 1] if len(columns) else ink

    def _row_of(self, chars: str, size: int) -> np.ndarray:
        parts = []
        for char in chars:
            if self.source.glyphs.get(char):
                glyph = self.rng.choice(self.source.glyphs[char])
                shape = max(2, round(glyph.shape[1] * size / 48)), max(2, round(glyph.shape[0] * size / 48))
                glyph = cv2.resize(glyph, shape, interpolation=cv2.INTER_AREA)[:size]
                top = (size - glyph.shape[0]) // 2
                cell = np.pad(glyph, ((top, size - glyph.shape[0] - top), (0, max(1, size // 10))))
                parts.append(cell)
        return np.hstack(parts) if parts else np.zeros((size, 2), np.uint8)

    def _number(self) -> str:
        r = self.rng
        return r.choice(["{}", "{}.{}", "{}×10", "{}{}", "-{}.{}", "√({}.{})"]).format(r.randint(1, 99), r.randint(0, 99))

    def _equation(self, height: int, width: int) -> np.ndarray:
        """一行算式，含分數與上標。"""
        r, parts = self.rng, []
        small = max(8, round(height * 0.42))
        while sum(p.shape[1] for p in parts) < width * 0.5 and len(parts) < 9:
            kind = r.random()
            if kind < 0.35:                       # 分數
                top, bottom = (self._row_of(r.choice([self._number(), r.choice("RLCVabxy") + self._number()]), small)
                               for _ in range(2))
                w = max(top.shape[1], bottom.shape[1]) + small // 2
                part = np.zeros((height, w), np.uint8)
                for row, y in ((top, 0), (bottom, height - small)):
                    x = (w - row.shape[1]) // 2
                    part[y:y + small, x:x + row.shape[1]] = row
                cv2.line(part, (1, height // 2), (w - 2, height // 2 + r.randint(-1, 1)), 230, max(1, height // 28))
            else:
                size = round(height * r.uniform(0.45, 0.7))
                row = self._row_of(r.choice([self._number(), r.choice("SVWIRLCxyab"), "(" + self._number() + ")"]), size)
                part = np.zeros((height, row.shape[1]), np.uint8)
                part[(height - size) // 2:(height - size) // 2 + size] = row
                if r.random() < 0.4:
                    power = self._row_of(str(r.randint(2, 9)), small)
                    block = np.zeros((height, power.shape[1]), np.uint8)
                    y = 0 if r.random() < 0.7 else height - small
                    block[y:y + small] = power
                    part = np.hstack([part, block])
            size = round(height * 0.5)
            sign = np.zeros((height, 1), np.uint8)
            row = self._row_of(r.choice("==+-×"), size)
            sign = np.zeros((height, row.shape[1]), np.uint8)
            sign[(height - size) // 2:(height - size) // 2 + size] = row
            parts += [part, sign]
        ink = np.hstack(parts[:-1])
        if ink.shape[1] > width:
            ink = cv2.resize(ink, (width, height), interpolation=cv2.INTER_AREA)
        return ink

    def _paste(self, page, band, ink, x: float, y: float, slope: float, curve: float = 0.0) -> None:
        """把一行貼到頁面：(x, y) 是行首中線的位置，slope 往下為正；同時畫出答案。"""
        h, w = ink.shape
        steps = np.linspace(0, 1, 12)
        bend = curve * h * 4 * steps * (1 - steps)
        points = np.stack([x + steps * w * math.cos(slope), y + steps * w * math.sin(slope) + bend], 1)
        x1, y1 = np.floor(points.min(0) - h).astype(int)
        x2, y2 = np.ceil(points.max(0) + h).astype(int)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(page.shape[1], x2), min(page.shape[0], y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        gx, gy = np.meshgrid(np.arange(x1, x2, dtype=np.float32) - x, np.arange(y1, y2, dtype=np.float32) - y)
        along = gx * math.cos(slope) + gy * math.sin(slope)
        t = np.clip(along / w, 0, 1)
        across = -gx * math.sin(slope) + gy * math.cos(slope) - curve * h * 4 * t * (1 - t)
        piece = cv2.remap(ink, along, across + h / 2, cv2.INTER_LINEAR, borderValue=0)
        np.maximum(page[y1:y2, x1:x2], piece, out=page[y1:y2, x1:x2])
        band[y1:y2, x1:x2][(np.abs(across) <= max(2.0, h * BAND / 2)) & (along >= 0) & (along <= w)] = 255

    def _drawing(self, page, x: int, y: int, w: int, h: int, pen: int) -> None:
        """電路圖、方框、座標圖、塗鴉：看起來有筆畫，但不是文字行，所以不畫答案。"""
        r, kind = self.rng, self.rng.random()

        def wobble(*points):
            points = np.array(points, np.float32)
            dense = [points[0]]
            for a, b in zip(points, points[1:]):
                count = max(2, int(np.hypot(*(b - a)) // 14))
                dense += [a + (b - a) * i / count + self.noise.normal(0, 0.8, 2) for i in range(1, count + 1)]
            cv2.polylines(page, [np.round(dense).astype(np.int32)], False, r.randint(180, 255), pen, cv2.LINE_AA)

        def label(px, py):
            size = r.randint(12, 30)
            ink = self._row_of(r.choice(["R", "L", "C", "V", "I", "10", "5", "2", "a", "b", "+", "-", "R1", "C2"]), size)
            py, px = int(max(0, py)), int(max(0, px))
            region = page[py:py + size, px:px + ink.shape[1]]
            np.maximum(region, ink[:region.shape[0], :region.shape[1]], out=region)

        if kind < 0.6:                            # 電路：橫直導線，中間接元件
            count = r.randint(1, 4)
            columns = [x + round(w * i / count) for i in range(count + 1)]
            rows = [y, y + h] + ([y + h // 2] if r.random() < 0.2 else [])
            wires = [((a, row), (b, row)) for row in rows for a, b in zip(columns, columns[1:])]
            wires += [((c, y), (c, y + h)) for c in columns]
            for (ax, ay), (bx, by) in wires:
                if r.random() < 0.08:
                    continue
                part, along = r.random(), np.array([bx - ax, by - ay], np.float32)
                length = float(np.hypot(*along))
                if length < 24:
                    continue
                along /= length
                side = np.array([-along[1], along[0]])
                size = min(length * 0.45, r.uniform(24, 70))
                start, end = np.array([ax, ay]) + along * (length - size) / 2, np.array([ax, ay]) + along * (length + size) / 2
                if part < 0.35:
                    wobble((ax, ay), (bx, by))
                    continue
                wobble((ax, ay), start)
                wobble(end, (bx, by))
                middle = (start + end) / 2
                if part < 0.6:                    # 電阻
                    wobble(start, *[start + along * size * (i + 0.5) / 6 + side * size * 0.17 * (-1) ** i for i in range(6)], end)
                elif part < 0.75:                 # 線圈
                    for i in range(4):
                        cv2.ellipse(page, tuple(int(v) for v in start + along * size * (i + 0.5) / 4),
                                    (max(2, int(size / 7)),) * 2, 0, 0, 360, 220, pen, cv2.LINE_AA)
                elif part < 0.88:                 # 電容、電池
                    for shift in (-0.1, 0.1):
                        center = middle + along * size * shift
                        wobble(center - side * size * 0.35, center + side * size * 0.35)
                    wobble(start, middle - along * size * 0.1)
                    wobble(middle + along * size * 0.1, end)
                else:                             # 電源、電表
                    cv2.circle(page, tuple(int(v) for v in middle), max(4, int(size / 2)), 220, pen, cv2.LINE_AA)
                    label(*(middle - size / 4))
                if r.random() < 0.7:
                    label(*(middle + side * r.choice((-1, 1)) * size * 0.6))
        elif kind < 0.75:                         # 座標圖
            wobble((x, y), (x, y + h), (x + w, y + h))
            t = np.linspace(0, 1, 40)
            curve = 0.5 + 0.4 * np.sin(t * r.uniform(3, 20)) * np.exp(-t * r.uniform(0, 3))
            wobble(*np.stack([x + t * w, y + h * curve], 1))
            label(x + w, y + h)
        elif kind < 0.9:                          # 方框、箭頭
            for _ in range(r.randint(1, 5)):
                ax, ay = x + r.randint(0, w // 2), y + r.randint(0, h // 2)
                bx, by = ax + r.randint(20, w // 2 + 20), ay + r.randint(15, h // 2 + 15)
                if r.random() < 0.5:
                    wobble((ax, ay), (bx, ay), (bx, by), (ax, by), (ax, ay))
                else:
                    wobble((ax, ay), (bx, by), (bx - 10, by - 3))
        else:                                     # 塗黑的圖案
            cv2.ellipse(page, (x + w // 2, y + h // 2), (max(5, w // 5), max(5, h // 4)), 0, 0, 360, 230, -1)

    def _content(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """一張紙的墨水與答案。"""
        r = self.rng
        page, band = np.zeros((height, width), np.uint8), np.zeros((height, width), np.uint8)
        if r.random() < 0.04:
            return page, band
        size = r.uniform(12, 60) if r.random() < 0.8 else r.uniform(60, 95)     # 行高
        columns = [(0.0, 1.0)]
        if width > 24 * size and r.random() < 0.2:
            middle = r.uniform(0.42, 0.58)
            columns = [(0.0, middle - 0.02), (middle + 0.02, 1.0)]
        base, pitch, math_page = math.radians(r.gauss(0, 2.5)), r.uniform(1.02, 2.4), r.random() < 0.45
        has_drawing, short_page = r.random() < 0.45, r.random() < 0.15
        for left, right in columns:
            margin = r.uniform(0.01, 0.1) * width
            x1, x2 = left * width + margin, right * width - r.uniform(0.0, 0.08) * width
            y, slope, end = r.uniform(0.6, 4) * size, base, height * r.choice((1, 1, 1, r.uniform(0.3, 1)))
            while y < end:
                kind = r.random()
                if has_drawing and kind < 0.14:
                    h = round(size * r.uniform(3, 8))
                    w = round((x2 - x1) * r.uniform(0.35, 0.95))
                    x = round(x1 + r.random() * (x2 - x1 - w))
                    if h > 20 and w > 40:
                        self._drawing(page, x, round(y + size * 0.4), w, h, max(1, round(size / r.uniform(12, 26))))
                    y += h + size * r.uniform(1.4, 2.2)
                    continue
                h = max(9, round(size * r.uniform(0.85, 1.15)))
                equation = math_page and kind < 0.6 and self.source.glyphs
                if equation:
                    h = round(h * r.uniform(1.0, 1.9))
                room = x2 - x1
                x = x1 + (r.uniform(0, 0.4) * room if r.random() < 0.25 else r.uniform(0, 0.03) * room)
                room_left = max(2 * h, round(x2 - x))
                ink = self._equation(h, room_left) if equation \
                    else self._piece(h, room_left, short=r.random() < (0.8 if short_page else 0.08))
                step = h * pitch
                if equation:
                    y += h * 0.15
                # 斜度一行一行慢慢變，差太多上下行會撞在一起
                slope += r.uniform(-1, 1) * min(0.03, 0.35 * h * max(0.0, pitch - 1.05) / max(ink.shape[1] / 2, 1))
                slope = min(max(slope, base - 0.09), base + 0.09)
                shift = -math.tan(slope) * (x1 + room / 2 - x) if slope else 0
                self._paste(page, band, ink, x, y + shift, slope, r.uniform(-0.25, 0.25) if r.random() < 0.3 else 0)
                gap = x + ink.shape[1] + h * r.uniform(2.5, 6)
                if ink.shape[1] < room * 0.4 and r.random() < 0.35 and x2 - gap > 3 * h:      # 同一列右邊另有一段
                    other = self._piece(h, round(x2 - gap))
                    self._paste(page, band, other, gap, y + shift + (gap - x) * math.tan(slope), slope)
                if r.random() < 0.04:             # 底線、刪除線
                    level = y + shift + h * r.choice((0.0, 0.6))
                    cv2.line(page, (round(x), round(level)),
                             (round(x + ink.shape[1]), round(level + ink.shape[1] * math.tan(slope))), 230, 2, cv2.LINE_AA)
                y += step + (h * r.uniform(0.5, 2) if r.random() < 0.1 else 0)
        return page, band

    # ---- 紙、桌面與光線

    def _texture(self, height: int, width: int) -> np.ndarray:
        """桌面：素色、木紋、布紋、格子、鍵盤。"""
        r, base = self.rng, self.rng.uniform(15, 235)
        kind, contrast = r.random(), r.uniform(4, 45)
        flat = np.full((height, width), base, np.float32)
        if kind < 0.25:
            return flat
        if kind < 0.7:                            # 木紋：拉長的雜訊
            grain = np.zeros((height, width), np.float32)
            for thick in (2, 5, 14):
                small = self.noise.normal(0, 1, (max(2, height // thick), max(2, width // r.randint(120, 400))))
                grain += cv2.resize(small.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
            yy = (np.arange(height)[:, None] + 12 * np.sin(np.arange(width)[None] / r.uniform(80, 300))).astype(np.float32)
            xx = np.repeat(np.arange(width, dtype=np.float32)[None], height, 0)
            flat += cv2.remap(grain, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * contrast * 0.6
            for _ in range(r.randint(0, 4)):      # 木板接縫
                cv2.line(flat, (0, y := r.randint(0, height)), (width, y + r.randint(-20, 20)), base * 0.4, r.randint(1, 5))
            turn = r.choice((None, cv2.ROTATE_90_CLOCKWISE))
            return flat if turn is None else cv2.resize(cv2.rotate(flat, turn), (width, height))
        if kind < 0.85:                           # 布紋、格子桌布
            y, x = np.mgrid[:height, :width].astype(np.float32)
            period = r.uniform(3, 60)
            return flat + contrast * 0.5 * (np.sign(np.sin(x / period)) + np.sign(np.sin(y / period)))
        key = r.randint(24, 70)                   # 鍵盤
        flat = flat.astype(np.uint8)
        for top in range(0, height, key):
            for left in range(0, width, key):
                cv2.rectangle(flat, (left + 3, top + 3), (left + key - 3, top + key - 3), base + contrast * 1.5, -1)
                cv2.putText(flat, chr(r.randint(65, 90)), (left + 6, top + key // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            key / 90, 255 - base, 1, cv2.LINE_AA)
        return flat.astype(np.float32)

    def _light(self, height: int, width: int) -> np.ndarray:
        r = self.rng
        y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j].astype(np.float32)
        light = 1 + r.uniform(0, 0.35) * (x * r.uniform(-1, 1) + y * r.uniform(-1, 1))
        for _ in range(r.choice((0, 0, 1, 1, 2))):
            shadow = np.zeros((height, width), np.float32)
            center = np.array([r.uniform(0, width), r.uniform(0, height)])
            angles = np.sort(self.noise.uniform(0, 2 * np.pi, 7))
            points = center + np.stack([np.cos(angles), np.sin(angles)], 1) * self.noise.uniform(0.15, 0.9, (7, 1)) * width
            cv2.fillPoly(shadow, [points.astype(np.int32)], 1.0)
            if (soft := r.choice((0, 3, 10, 30, 60))):
                shadow = cv2.blur(cv2.blur(shadow, (2 * soft + 1,) * 2), (2 * soft + 1,) * 2)
            light *= 1 - shadow * (r.uniform(0.15, 0.6) if r.random() < 0.85 else r.uniform(-0.35, 0))
        return light

    def __call__(self, height: int = PAGE, width: int = 768) -> tuple[np.ndarray, np.ndarray]:
        """回傳 (照片, 答案)，都是 uint8，答案 255 是文字行的中線帶。"""
        r = self.rng
        ink, band = self._content(height, width)
        paper = np.full((height, width), r.uniform(170, 252), np.float32)
        if (ruled := r.random()) < 0.35:          # 橫線、方格
            gap, shade = r.randint(14, 70), r.uniform(8, 90)
            paper[r.randint(0, gap)::gap] -= shade
            if ruled < 0.12:
                paper[:, r.randint(0, gap)::gap] -= shade
        paper -= ink.astype(np.float32) / 255 * (paper - r.uniform(10, 120)) * r.uniform(0.55, 1)
        if r.random() < 0.6:                      # 放在桌上拍：四個角隨機，常有一兩邊超出畫面
            corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            size = np.float32([width, height])
            center, zoom = size / 2, r.uniform(0.55, 1.12)
            turn = math.radians(r.gauss(0, 4))
            moved = (corners - center) * zoom @ np.float32([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
            moved += center + size * np.float32([r.uniform(-0.18, 0.18), r.uniform(-0.18, 0.18)])
            moved += self.noise.uniform(-0.05, 0.05, (4, 2)).astype(np.float32) * size
            matrix = cv2.getPerspectiveTransform(corners, moved)
            inside = cv2.warpPerspective(np.ones((height, width), np.float32), matrix, (width, height), flags=cv2.INTER_LINEAR)
            photo = cv2.warpPerspective(paper, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            photo = photo * inside + self._texture(height, width) * (1 - inside)
            band = cv2.warpPerspective(band, matrix, (width, height))
        else:
            photo = paper
        photo = photo * self._light(height, width)
        if r.random() < 0.08:                     # 黑板、深色模式
            photo = 255 - photo
        if r.random() < 0.4:
            photo = cv2.GaussianBlur(photo, (0, 0), r.uniform(0.4, 1.3))
        photo = photo * r.uniform(0.45, 1.05) + self.noise.normal(0, r.uniform(0, 7), photo.shape)
        photo = photo.clip(0, 255).astype(np.uint8)
        if r.random() < 0.4:
            photo = cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 95)])[1], 0)
        return photo, band


class Pages(torch.utils.data.Dataset):
    """第 index 張頁面固定由 seed + index 決定，重跑會得到同一批。"""

    def __init__(self, source: Handwriting, count: int, seed: int, crop: int | None = 640):
        self.source, self.count, self.seed, self.crop = source, count, seed, crop

    def __len__(self):
        return self.count

    def __getitem__(self, index: int):
        cv2.setNumThreads(1)
        maker = PageMaker(self.source, self.seed + index)
        shape = maker.rng.choice(((PAGE, 768), (768, PAGE), (PAGE, 576)))
        photo, band = maker(*shape)
        if self.crop:
            size = [min(self.crop, side) for side in shape]
            y, x = (maker.rng.randint(0, side - part) for side, part in zip(shape, size))
            photo, band = (np.pad(image[y:y + size[0], x:x + size[1]], ((0, self.crop - size[0]), (0, self.crop - size[1])))
                           for image in (photo, band))
        target = cv2.resize(band, None, fx=1 / STRIDE, fy=1 / STRIDE, interpolation=cv2.INTER_AREA)
        return torch.from_numpy(photo)[None].float() / 255, torch.from_numpy(target).float() / 255


def line_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐點交叉熵＋Dice：文字帶只佔畫面一小部分，只用交叉熵會傾向什麼都不標。"""
    probability = logits.sigmoid()
    overlap = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + overlap


# ---------------------------------------------------------------- 訓練

def train(train_manifests: list[Path], val_manifests: list[Path], out_dir: Path = DEFAULT_OUT_DIR,
          gnt_dir: Path | None = None, steps: int = 5000, batch_size: int = 6, lr: float = 2e-3,
          workers: int = 2, val_pages: int = 60, every: int = 500, device: str | None = None,
          init_from: Path | None = None) -> list[dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = Pages(Handwriting(train_manifests, gnt_dir, "train"), steps * batch_size, seed=random.Random(steps + bool(init_from)).randrange(10 ** 6, 10 ** 9))
    held_out = Pages(Handwriting(val_manifests, gnt_dir, "val", limit=300), val_pages, seed=1, crop=None)
    torch.manual_seed(0)
    model = LineFinder().to(device)
    if init_from:
        model.load_state_dict(_weights(init_from, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    history, best, total, start = [], -1.0, 0.0, time.time()
    loader = torch.utils.data.DataLoader(pages, batch_size, num_workers=workers)
    for step, (photos, targets) in enumerate(loader, 1):
        model.train()
        loss = line_loss(model(photos.to(device)), targets.to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        total += loss.item()
        if step % every and step != steps:
            continue
        result = evaluate(model, held_out)
        history.append({"step": step, "loss": round(total / (step - (history[-1]["step"] if history else 0)), 4), **result})
        total = 0.0
        print(f"第 {step}/{steps} 步，loss={history[-1]['loss']}，找到 {result['recall']:.1%}，"
              f"正確 {result['precision']:.1%}，已花 {(time.time() - start) / 60:.0f} 分鐘", flush=True)
        if result["f1"] >= best:
            best = result["f1"]
            save(model, out_dir / "best_model.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def save(model: LineFinder, path: Path) -> None:
    """存半精度，檔案小一半，讀進來再轉回來。"""
    torch.save({key: value.half() if value.is_floating_point() else value for key, value in model.state_dict().items()}, path)


def _weights(path: Path, device: str) -> dict:
    saved = torch.load(path, map_location=device, weights_only=True)
    return {key: value.float() if value.is_floating_point() else value for key, value in saved.items()}


def evaluate(model: LineFinder, pages: Pages) -> dict:
    """以「行」計分：找到的行和答案的行重疊超過一半才算對。"""
    hit = found = real = 0
    for index in range(len(pages)):
        photo, target = pages[index]
        answer = _components(target.numpy() > 0.5)
        guess = _components(predict(model, (photo[0].numpy() * 255).round().astype(np.uint8)) > 0.5)
        real, found = real + len(answer), found + len(guess)
        for a in answer:
            hit += any((a & g).sum() > 0.5 * (a | g).sum() for g in guess)
    recall, precision = hit / max(1, real), hit / max(1, found)
    return {"recall": round(recall, 4), "precision": round(precision, 4),
            "f1": round(2 * recall * precision / max(1e-9, recall + precision), 4)}


def _components(mask: np.ndarray) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 20 and stats[i, cv2.CC_STAT_WIDTH] >= 5]


# ---------------------------------------------------------------- 使用

_loaded: dict = {}


def load(out_dir: Path = DEFAULT_OUT_DIR, device: str | None = None) -> LineFinder | None:
    """沒有訓練好的模型時回傳 None，由呼叫的人改用規則切行。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(out_dir) / "best_model.pt"
    if not path.exists():
        return None
    key = str(path.resolve()), path.stat().st_mtime_ns, device
    if key not in _loaded:
        model = LineFinder().to(device).eval()
        model.load_state_dict(_weights(path, device))
        _loaded.clear()
        _loaded[key] = model
    return _loaded[key]


@torch.no_grad()
def predict(model: LineFinder, gray: np.ndarray) -> np.ndarray:
    """每個位置是文字行中線的機率，大小是輸入的一半。"""
    h, w = gray.shape
    unit = STRIDE * 2 ** (len(WIDTHS) - 1)
    padded = np.pad(gray, ((0, -h % unit), (0, -w % unit)), mode="edge")
    model.eval()
    photo = torch.from_numpy(padded.copy())[None, None].float().to(next(model.parameters()).device) / 255
    return model(photo)[0].sigmoid().cpu().numpy()[:math.ceil(h / STRIDE), :math.ceil(w / STRIDE)]


class Line:
    """一行文字：中線 y = curve(x)，x 從 left 到 right，height 是行高（原圖的像素）。"""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, height: float):
        self.left, self.right, self.height = float(xs.min()), float(xs.max()) + 1, height
        self.xs, self.ys = xs, ys
        degree = 0 if len(xs) < 4 else 1 if self.right - self.left < 8 * height else 2
        self.curve = np.poly1d(np.polyfit(xs, ys, degree))

    @property
    def slope(self) -> float:
        return float((self.curve(self.right) - self.curve(self.left)) / max(1.0, self.right - self.left))

    @property
    def middle(self) -> tuple[float, float]:
        x = (self.left + self.right) / 2
        return x, float(self.curve(x))

    @property
    def box(self) -> tuple[int, int, int, int]:
        ys = self.curve(np.linspace(self.left, self.right, 9))
        return (round(self.left), round(float(ys.min()) - self.height / 2),
                round(self.right), round(float(ys.max()) + self.height / 2))


def find_lines(model: LineFinder, gray: np.ndarray, threshold: float = 0.5) -> list[Line]:
    """照片 → 依閱讀順序排好的文字行。"""
    lines = _find_at(model, gray, PAGE, threshold)
    # 近拍的大字超過模型學過的大小，會碎成好幾塊；縮到三分之一再找一次，補上特別高的行
    tall = 85 * max(1.0, max(gray.shape) / PAGE)
    for big in _find_at(model, gray, PAGE // 3, threshold):
        if big.height < tall:
            continue
        inside = [l for l in lines if big.left - big.height < l.middle[0] < big.right + big.height
                  and abs(l.middle[1] - _level(big, l.middle[0])) < 0.6 * big.height]
        whole = [l for l in inside if l.right - l.left > 0.5 * (big.right - big.left)]
        if len(whole) < 2:                               # 兩行以上完整的小字，不能併成一行大字
            lines = [l for l in lines if l not in inside] + [big]
    if len(lines) >= 4:                                  # 夠多行才知道這一頁的字通常多高
        usual = float(np.median([l.height for l in lines]))
        lines = [part for l in lines if l.height > 0.4 * usual
                 for part in (_split(gray, l) if l.height > 1.4 * usual else [l])]
    return reading_order(lines)


def _split(gray: np.ndarray, line: Line) -> list[Line]:
    """行距很小時兩行會被當成一行；拉平後中間有一條幾乎沒有筆畫的空隙，就從那裡切開。"""
    strip, height, _ = _level_strip(gray, line)
    top = strip.shape[0] // 2 - round(0.75 * height)
    strip = strip[max(0, top):strip.shape[0] - max(0, top)]
    if height < 16 or strip.shape[1] < 6 * height:       # 短的多半是分數，不是兩行字
        return [line]
    size = round(height) | 1
    flat = cv2.divide(strip, np.maximum(cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)), 1), scale=255)
    threshold, _ = cv2.threshold(flat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = flat <= threshold
    rows = np.convolve(ink.mean(1), np.ones(3) / 3, "same")
    a, b = round(0.35 * len(rows)), round(0.65 * len(rows))
    cut = a + int(rows[a:b].argmin())
    halves = ink[:cut], ink[cut:]
    # 兩半都要從頭到尾有字；只有一段有字的是上標、分子
    pieces = 12
    filled = [np.mean([part.any() for part in np.array_split(half, pieces, axis=1)]) for half in halves]
    if rows[cut] > 0.3 * min(rows[:cut].max(), rows[cut:].max()) or min(filled) < 0.6:
        return [line]
    unit = line.height / height
    parts = []
    for half, start in ((halves[0], 0), (halves[1], cut)):
        used = np.flatnonzero(half.mean(1) > 0.15 * rows.max())
        middle = start + (used[0] + used[-1]) / 2 - (len(rows) - 1) / 2
        parts.append(Line(line.xs, line.curve(line.xs) + middle * unit, float(used[-1] - used[0] + 1) * unit))
    return parts


def _find_at(model: LineFinder, gray: np.ndarray, side: int, threshold: float) -> list[Line]:
    scale = min(1.0, side / max(gray.shape))
    size = [max(1, round(n * scale)) for n in gray.shape[::-1]]
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    chance = predict(model, small)
    unit = STRIDE / scale
    lines = []
    for mask in _components(chance > threshold):
        if chance[mask].mean() < 0.65:
            continue
        columns = np.flatnonzero(mask.any(0))
        thick = mask[:, columns].sum(0)
        centers = (mask[:, columns] * np.arange(len(mask))[:, None]).sum(0) / thick
        solid = thick >= 0.5 * np.median(thick)          # 頭尾變尖的地方中線不準
        height = float(np.median(thick[solid])) * unit / BAND
        line = Line((columns[solid] + 0.5) * unit, (centers[solid] + 0.5) * unit, height)
        if line.right - line.left >= 0.6 * height:
            lines.append(line)
    return _join(lines)


def _join(lines: list[Line]) -> list[Line]:
    """同一行中間斷開的兩段接起來；隔得遠的（單字表的兩欄）不接。"""
    lines = sorted(lines, key=lambda line: line.left)
    i = 0
    while i < len(lines):
        a = lines[i]
        for j in range(i + 1, len(lines)):
            b = lines[j]
            size = min(a.height, b.height)
            x = (a.right + b.left) / 2
            if -0.5 * size < b.left - a.right < 1.5 * size and max(a.height, b.height) < 1.8 * size \
                    and abs(_level(a, x) - _level(b, x)) < 0.35 * size:
                weights = [line.right - line.left for line in (a, b)]
                lines[i] = Line(np.concatenate([a.xs, b.xs]), np.concatenate([a.ys, b.ys]),
                                float(np.average([a.height, b.height], weights=weights)))
                del lines[j]
                break
        else:
            i += 1
    return lines


def _level(line: Line, x: float) -> float:
    """中線延伸到 x 的高度；超出範圍用直線延伸，二次曲線會彎掉。"""
    edge = min(max(x, line.left), line.right)
    return float(line.curve(edge)) + line.slope * (x - edge)


def reading_order(lines: list[Line]) -> list[Line]:
    """由上到下；兩欄時先左欄再右欄，橫跨兩欄的標題留在原本的位置；同一列的由左到右。"""
    if not lines:
        return []
    slope = float(np.median([line.slope for line in lines]))
    level = {id(line): line.middle[1] - slope * line.middle[0] for line in lines}
    if (middle := _gutter(lines)) is not None:
        across = sorted((l for l in lines if l.left < middle < l.right), key=lambda l: level[id(l)])
        rest, ordered = [l for l in lines if l not in across], []
        for title in across + [None]:
            above = [l for l in rest if title is None or level[id(l)] < level[id(title)]]
            rest = [l for l in rest if l not in above]
            for side in (True, False):
                ordered += _by_rows([l for l in above if (l.middle[0] < middle) is side], level)
            ordered += [title] if title else []
        return ordered
    return _by_rows(lines, level)


def _gutter(lines: list[Line]) -> float | None:
    """兩欄之間空白的位置；不是兩欄就回傳 None。"""
    edges = sorted({l.left for l in lines} | {l.right for l in lines})
    spaces = []
    for a, b in zip(edges, edges[1:]):
        middle = (a + b) / 2
        spaces.append((sum(l.left < middle < l.right for l in lines), a - b, middle))
    for across, _, middle in sorted(spaces):             # 最少行跨過、最寬的空白優先
        if across > 0.3 * len(lines):
            break
        left, right = [l for l in lines if l.right <= middle], [l for l in lines if l.left >= middle]
        if min(len(left), len(right)) < 3:
            continue
        # 「apple　蘋果」這種單字表每段都很短，而且左右一一對齊，要一列一列橫著讀，不算兩欄
        paired = np.mean([any(abs(_level(l, middle) - _level(o, middle)) < 0.4 * l.height for o in right) for l in left])
        short = any(np.median([(l.right - l.left) / l.height for l in side]) < 5 for side in (left, right))
        if not (short and paired > 0.6):
            return middle
    return None


def _by_rows(lines: list[Line], level: dict[int, float]) -> list[Line]:
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda line: level[id(line)]):
        same = rows and all(abs(level[id(line)] - level[id(o)]) < 0.5 * min(line.height, o.height)
                            and (line.left >= o.right or o.left >= line.right) for o in rows[-1])
        rows[-1].append(line) if same else rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda line: line.left)]


def _level_strip(gray: np.ndarray, line: Line, size: int = 80) -> tuple[np.ndarray, float, int]:
    """沿著中線把一行拉平，上下各取 1.1 倍行高。回傳 (影像, 影像裡的行高, 左右各多取了幾個像素)。"""
    unit = max(1.0, line.height / size)                  # 每個輸出像素對應原圖幾個像素
    height = line.height / unit
    reach, around = round(1.1 * height), round(height)
    count = max(2, round((line.right - line.left) * math.hypot(1, line.slope) / unit))
    t = np.linspace(line.left, line.right, count + 1)
    t = np.concatenate([t[0] + (t[1] - t[0]) * np.arange(-around, 0), t, t[-1] + (t[1] - t[0]) * np.arange(1, around + 1)])
    ys = np.array([_level(line, x) for x in t])
    slope = np.gradient(ys, t)
    normal = np.stack([-slope, np.ones_like(slope)]) / np.hypot(1, slope)
    offsets = np.arange(-reach, reach + 1)[:, None] * unit
    grid = (t + offsets * normal[0]).astype(np.float32), (ys + offsets * normal[1]).astype(np.float32)
    source = gray if unit < 1.5 else cv2.GaussianBlur(gray, (0, 0), unit * 0.4)      # 縮小前先模糊，細筆畫才不會斷
    return cv2.remap(source, *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), height, around


def crop_line(gray: np.ndarray, line: Line) -> np.ndarray | None:
    """把一行拉平、去陰影、擦掉別行的筆畫與格線，再裁緊。沒有筆畫時回傳 None。"""
    return _clean(*_level_strip(gray, line))


def _find_rules(ink: np.ndarray, height: float, around: int) -> np.ndarray:
    """作業紙的橫線。拉平的是文字，橫線相對會有點斜，所以每個角度都試。

    要夠長，而且延伸到文字的左右兩端之外，才不會把分數線、底線、「一」當成格線擦掉。
    """
    tall, wide = ink.shape
    solid, rule = cv2.dilate(ink, np.ones((3, 1), np.uint8)), np.zeros_like(ink)
    kernel = np.ones((1, max(12, round(1.5 * height))), np.uint8)
    for slope in np.tan(np.radians(np.arange(-8, 8.1, 0.5))):
        shear = np.float32([[1, 0, 0], [slope, 1, -slope * wide / 2]])
        level = cv2.morphologyEx(cv2.warpAffine(solid, shear, (wide, tall), flags=cv2.INTER_NEAREST),
                                 cv2.MORPH_OPEN, kernel)
        if not level.any():
            continue
        spread = cv2.dilate(level, np.ones((5, 1), np.uint8))      # 照片裡的線有一點彎
        margin = max(1, around - round(0.3 * height))
        rows = (spread.mean(1) > 0.4) & (spread[:, :margin].any(1) | spread[:, -margin:].any(1))
        level[~rows] = 0
        if rows.any():
            rule |= cv2.warpAffine(level, shear, (wide, tall), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return cv2.dilate(rule, np.ones((3, 1), np.uint8))


def _dots(stats: np.ndarray, keep: np.ndarray, height: float) -> np.ndarray:
    """i、j 的點、冒號上面那點、引號：又小又圓，而且正下方不遠就是這一行的筆畫。"""
    left, top, wide, tall, area = stats.T
    small = (np.maximum(wide, tall) <= 0.28 * height) & (area >= 0.0008 * height ** 2) & ~keep
    small[0] = False
    kept = np.flatnonzero(keep)
    for i in np.flatnonzero(small):
        gap = top[kept] - (top[i] + tall[i])
        beside = (left[kept] < left[i] + wide[i] + 0.15 * height) & (left[kept] + wide[kept] > left[i] - 0.15 * height)
        small[i] = (beside & (gap > -0.1 * height) & (gap < 0.3 * height)).any()
    return small


def _clean(strip: np.ndarray, height: float, around: int) -> np.ndarray | None:
    middle = strip.shape[0] // 2
    # 深底淺字要先反相。比的是筆畫比附近的紙亮還是暗，不是整行亮不亮：半行在陰影裡時，整行的亮度分布會騙人
    local = strip.astype(np.int16) - cv2.medianBlur(strip, max(3, round(1.2 * height)) | 1)      # 筆畫佔不到一半，中位數就是紙
    local = local[max(0, middle - round(height / 2)):middle + round(height / 2) + 1]
    if np.percentile(local, 97) > 1.3 * -np.percentile(local, 3):
        strip = 255 - strip
    size = max(5, round(1.2 * height)) | 1               # 太小會把筆畫密的漢字當成底色
    ground = cv2.morphologyEx(cv2.medianBlur(strip, 3), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    ground = cv2.GaussianBlur(ground, (size, size), 0)
    flat = cv2.divide(strip, np.maximum(ground, 1), scale=255)

    core = flat[max(0, middle - round(height / 2)):middle + round(height / 2) + 1]
    # 雜訊看相鄰像素的差別；跟整行的中位數比的話，陰影交界會被算成雜訊，整行就被丟掉
    noise = 1.4826 * float(np.median(cv2.absdiff(core, cv2.medianBlur(core, 5))))
    if np.median(core) - np.percentile(core, 1) < max(20, 4 * noise):
        return None
    threshold, _ = cv2.threshold(core, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (flat <= min(threshold, np.median(core) - max(12, 3 * noise))).astype(np.uint8)

    # 格線常比字淡很多，用寬鬆的門檻找；方格紙的直線會從頭到尾貫穿
    spread = 1.4826 * float(np.median(np.abs(core.astype(np.float32) - np.median(core))))
    faint = (flat < np.median(core) - max(8, 3 * spread)).astype(np.uint8)
    rule = _find_rules(faint, height, around)
    rule |= cv2.morphologyEx(cv2.dilate(faint, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN,
                             np.ones((round(0.95 * strip.shape[0]), 1), np.uint8))
    rule &= faint
    if height >= 40 and rule.any():                      # 字太小時格線和筆畫糊在一起，硬擦會連字一起擦掉
        stroke = flat < np.median(flat[rule > 0]) - 40   # 明顯比格線深的是跨過格線的筆畫
        rule = cv2.dilate(rule, np.ones((3, 3), np.uint8)) & ~stroke
        flat[rule > 0] = np.median(core)
        ink &= 1 - rule

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    zone = labels[max(0, middle - round(0.45 * height)):middle + round(0.45 * height) + 1]
    touching = np.bincount(zone.ravel(), minlength=count)
    least = max(4, 0.0015 * height ** 2)
    keep = (touching >= 0.25 * stats[:, cv2.CC_STAT_AREA]) & (stats[:, cv2.CC_STAT_AREA] >= least)
    # 行首行尾多取的那一段可能帶到桌面或隔壁欄：離文字太遠的不要
    start, end = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH]
    keep &= (end > around - 0.4 * height) & (start < strip.shape[1] - around + 0.4 * height)
    keep &= ((start > 0) | (end > around + height)) & ((end < strip.shape[1]) | (start < strip.shape[1] - around - height))
    keep[0] = False
    if not keep.any():
        return None
    keep |= _dots(stats, keep, height)
    # 只擦掉別行的筆畫和桌面，紙的紋路要留著：全部塗成純白跟訓練時看到的紙不一樣，漢字之間會多出空格
    others = (stats[:, cv2.CC_STAT_AREA] >= least) & ~keep
    others[0] = False
    near = cv2.dilate(others[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    flat[(near > 0) & ~keep[labels]] = np.median(core)
    kept = stats[keep]
    left, top = kept[:, cv2.CC_STAT_LEFT].min(), kept[:, cv2.CC_STAT_TOP].min()
    right = (kept[:, cv2.CC_STAT_LEFT] + kept[:, cv2.CC_STAT_WIDTH]).max()
    bottom = (kept[:, cv2.CC_STAT_TOP] + kept[:, cv2.CC_STAT_HEIGHT]).max()
    # 一筆拖得很長的尾巴會讓整行縮小、字變得太小，所以高度最多取行高的 1.35 倍
    top, bottom = max(top, middle - round(0.68 * height)), min(bottom, middle + round(0.68 * height) + 1)
    pad = max(3, round((bottom - top) * 0.12))           # 跟訓練資料的留白比例一致
    flat = np.pad(flat, pad, constant_values=255)
    return flat[top:bottom + 2 * pad, left:right + 2 * pad]


def draw(gray: np.ndarray, lines: list[Line]) -> np.ndarray:
    """把找到的行畫在照片上，標上順序。"""
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pen = max(1, round(max(gray.shape) / 700))
    for number, line in enumerate(lines, 1):
        xs = np.linspace(line.left, line.right, 20)
        for shift in (-0.5, 0.5):
            points = np.stack([xs, line.curve(xs) + shift * line.height], 1).round().astype(np.int32)
            cv2.polylines(image, [points], False, (0, 0, 255), pen, cv2.LINE_AA)
        cv2.putText(image, str(number), (max(0, round(line.left) - 14 * pen), round(line.curve(line.left))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * pen, (255, 0, 0), pen, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description="找出照片裡的文字行（U-Net，從零訓練）")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path, nargs="+", metavar="MANIFEST")
    action.add_argument("--show", type=Path, metavar="IMAGE", help="印出找到的行；搭配 --save 存成標好的圖")
    parser.add_argument("--val", type=Path, nargs="+", metavar="MANIFEST")
    parser.add_argument("--gnt-dir", type=Path, help="HWDB1 的資料夾，用來拼算式與電路圖標籤")
    parser.add_argument("--init-from", type=Path, help="從自己訓練過的 best_model.pt 繼續練")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=positive_int, default=5000)
    parser.add_argument("--batch-size", type=positive_int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu", type=fraction, default=0.4, help="最多用多少比例的 CPU 核心，1 = 不限制")
    args = parser.parse_args()
    limit_cpu(args.cpu)
    if args.train:
        if not args.val:
            parser.error("--train 需要搭配 --val")
        train(args.train, args.val, args.out_dir, args.gnt_dir, args.steps, args.batch_size, workers=args.workers,
              init_from=args.init_from)
        return
    model = load(args.out_dir)
    if model is None:
        raise FileNotFoundError(f"{args.out_dir} 沒有訓練好的模型")
    gray = np.array(open_image(args.show).convert("L"))
    lines = find_lines(model, gray)
    for number, line in enumerate(lines, 1):
        print(f"{number}. 位置 {line.box}，斜度 {math.degrees(math.atan(line.slope)):.1f} 度")
    if not lines:
        print("沒有找到文字行", file=sys.stderr)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(args.save.suffix or ".png", draw(gray, lines))[1].tofile(args.save)


if __name__ == "__main__":
    run_cli(main)
