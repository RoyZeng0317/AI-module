"""寫程式生圖：把一句描述寫成 Pillow 的 Python 程式，再執行程式得到圖片。

不需要訓練，也不用任何躁點。流程分三步：
  1. write_code(描述)   → 看懂形狀／顏色／大小／數量／位置，寫出一支可以自己修改的 .py
  2. check_code(程式)   → 只放行畫圖需要的語法，其他（讀檔、連網、執行指令）一律拒絕
  3. run_code(程式, 夾) → 用獨立的 Python 行程執行，有時間上限，並確認真的產生 PNG

寫程式這一步是規則，不是神經網路：看不懂的內容會直接說明，不會亂畫。之後 sinco 的程式碼
模型若會自己寫畫圖程式，直接把輸出交給 check_code()／run_code() 即可，不必改這支。

用法：
    python -m tranning.imagegen.code_draw "藍色背景，左上角一個黃色太陽，中間一棟紅色房子"
    python -m tranning.imagegen.code_draw --run my_drawing.py
"""

import argparse
import ast
import math
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "output" / "image"
CANVAS = 1024  # 程式先畫 1024，再縮成 512，邊緣才會平滑
MAX_COUNT = 12
TIMEOUT = 20

COLORS = {
    "紅": (220, 40, 40), "橙": (245, 140, 30), "黃": (250, 205, 40), "綠": (40, 160, 70), "藍": (40, 90, 220),
    "紫": (140, 70, 190), "粉紅": (250, 150, 185), "黑": (25, 25, 25), "白": (255, 255, 255), "灰": (140, 140, 140),
    "棕": (135, 85, 45), "天藍": (135, 205, 250), "深藍": (20, 35, 95), "金": (225, 175, 50),
}
_COLOR_WORDS = {
    "紅": "red", "橙": "orange", "黃": "yellow", "綠": "green", "藍": "blue", "紫": "purple", "粉紅": "pink",
    "黑": "black", "白": "white", "灰": "gray", "棕": "brown", "天藍": "sky blue", "深藍": "navy", "金": "gold",
}
_COLOR_ALIASES = {"橘": "橙", "粉": "粉紅", "咖啡": "棕", "褐": "棕", "淺藍": "天藍", "水藍": "天藍", "grey": "灰",
                  "light blue": "天藍", "dark blue": "深藍"}
SHAPES = {
    "圓形": ("圓形", "圓圈", "圓", "circle"), "橢圓形": ("橢圓形", "橢圓", "ellipse", "oval"),
    "正方形": ("正方形", "方形", "方塊", "square"), "長方形": ("長方形", "矩形", "rectangle"),
    "三角形": ("三角形", "三角", "triangle"), "菱形": ("菱形", "diamond"), "星星": ("星形", "星星", "star"),
    "愛心": ("愛心", "心形", "heart"), "太陽": ("太陽", "sun"), "月亮": ("月亮", "彎月", "moon"),
    "雲": ("雲朵", "白雲", "雲", "cloud"), "樹": ("樹木", "大樹", "樹", "tree"), "房子": ("房子", "房屋", "house"),
    "花": ("花朵", "花", "flower"), "笑臉": ("笑臉", "smiley face", "smiley"), "貓": ("貓咪", "貓", "cat"),
}
DEFAULT_COLOR = {"太陽": "黃", "月亮": "黃", "星星": "黃", "愛心": "紅", "雲": "白", "樹": "綠", "房子": "紅",
                 "花": "粉紅", "笑臉": "黃", "貓": "橙"}
SIZES = {"大": ("很大的", "巨大", "大", "big", "large", "huge"), "小": ("很小的", "小", "small", "tiny")}
COUNTS = {"兩": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "一": 1,
          "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "one": 1, "an": 1, "a": 1}
# 位置：畫布上的 (x, y) 比例；兩個字的角落要排在單邊前面
PLACES = {
    (.22, .22): ("左上角", "左上方", "左上", "top left", "upper left"),
    (.78, .22): ("右上角", "右上方", "右上", "top right", "upper right"),
    (.22, .78): ("左下角", "左下方", "左下", "bottom left", "lower left"),
    (.78, .78): ("右下角", "右下方", "右下", "bottom right", "lower right"),
    (.5, .5): ("正中央", "正中間", "中央", "中間", "center", "middle"),
    (.22, .5): ("左邊", "左側", "左方", "left"), (.78, .5): ("右邊", "右側", "右方", "right"),
    (.5, .22): ("上面", "上方", "頂部", "top"), (.5, .78): ("下面", "下方", "底部", "bottom"),
}
# 「A 在 B 的左邊」這種相對位置：(x 方向, y 方向)
RELATIONS = {
    (-1, 0): ("左邊", "左側", "左方", "to the left of", "left of"),
    (1, 0): ("右邊", "右側", "右方", "to the right of", "right of"),
    (0, -1): ("上面", "上方", "above", "on top of"), (0, 1): ("下面", "下方", "below", "under"),
    (0, 0): ("裡面", "裏面", "裡", "中間", "inside"),
}
_NEGATION = re.compile(r"不要|不能有|不是|沒有|別畫|\b(?:no|not|without|don't)\b")
_FILLER = re.compile(r"請|幫我|畫出|畫|生成|產生|做|一張|圖片|圖案|圖|顏色|色|背景|有|的|在|是|個|顆|朵|棵|棟|隻|片|座|間|"
                     r"\b(?:please|draw|make|picture|image|of|the|on|in|at|to|with|there|is|are|background|it)\b|[\s。.!！:：'\"「」]")
_SPLIT = re.compile(r"[，,、;；。\n]|以及|還有|和|跟|與|\band\b|\bwith\b")


class PromptError(ValueError):
    """描述看不懂；訊息會直接給使用者看。"""


def _find(text, table):
    """找出 text 裡出現的 (位置, 結束, key)，長詞優先，重疊的只算一次。"""
    words = sorted(((w, key) for key, group in table.items() for w in ([group] if isinstance(group, str) else group)),
                   key=lambda pair: -len(pair[0]))
    found, used = [], set()
    for word, key in words:
        pattern = rf"\b{re.escape(word)}(?:e?s)?\b" if word.isascii() else re.escape(word)
        for m in re.finditer(pattern, text):
            if not used & set(range(*m.span())):
                used |= set(range(*m.span()))
                found.append((*m.span(), key))
    return sorted(found, key=lambda item: item[0])


def _blank(text, spans):
    chars = list(text)
    for start, end, *_ in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


_COLOR_TABLE = {name: (name, _COLOR_WORDS[name], *(a for a, n in _COLOR_ALIASES.items() if n == name)) for name in COLORS}


def _parse_object(text):
    """一個物件的描述 → dict；看不懂的字放在 unknown。"""
    shapes = _find(text, SHAPES)
    if not shapes:
        raise PromptError(f"看不懂「{text.strip()}」要畫什麼。目前會畫：{'、'.join(SHAPES)}")
    if len(shapes) > 1:
        raise PromptError(f"「{text.strip()}」裡有好幾個圖形，請用逗號分開")
    shape = shapes[0][2]
    rest = _blank(text, shapes)  # 先拿掉形狀，「三角形」的三才不會被當成數量
    places = _find(rest, PLACES)
    rest = _blank(rest, places)
    colors = _find(rest, _COLOR_TABLE)
    rest = _blank(rest, colors)
    sizes = _find(rest, SIZES)
    rest = _blank(rest, sizes)
    count, digits = 1, re.search(r"\d+", rest)
    if digits:
        count, rest = int(digits.group()), _blank(rest, [digits.span()])
    else:
        # 只看緊接量詞的中文數字
        words = re.search(r"([一二兩三四五六七八九十]+)\s*(?=[個顆朵棵棟隻片座間])", rest)
        if words:
            if words.group(1) not in COUNTS:
                raise PromptError(f"數量最多 {MAX_COUNT} 個，請改用阿拉伯數字")
            count, rest = COUNTS[words.group(1)], _blank(rest, [words.span()])
        else:
            english = _find(rest, {w: w for w in COUNTS if w.isascii()})
            if english:
                count, rest = COUNTS[english[0][2]], _blank(rest, english)
    if not 1 <= count <= MAX_COUNT:
        raise PromptError(f"數量要在 1 到 {MAX_COUNT} 之間")
    if len(colors) > 1:
        raise PromptError(f"「{text.strip()}」有好幾種顏色，每個圖形請只指定一種")
    return {"shape": shape, "color": colors[0][2] if colors else None,
            "size": sizes[0][2] if sizes else None, "count": count, "place": places[0][2] if places else None,
            "unknown": _FILLER.sub("", rest)}


def _split_relation(text):
    """「A 在 B 的上面」/「A above B」→ (A, B, 方向)；不是相對位置就回傳 None。"""
    if len(_find(text, SHAPES)) != 2:
        return None
    hits = _find(text, RELATIONS)
    if len(hits) != 1:
        return None
    start, end, direction = hits[0]
    if text[start:end].isascii():
        return text[:start], text[end:], direction
    first, _, second = text[:start].partition("在")
    return (first, second, direction) if second and not text[end:].strip() else None


def parse(prompt):
    """描述 → {"background": 顏色名, "objects": [...], "unknown": [...]}。"""
    text = " ".join(prompt.lower().split())
    if not text:
        raise PromptError("請輸入要畫的內容，例如：紅色圓形在藍色正方形上面")
    if len(text) > 500:
        raise PromptError("描述請在 500 字以內")
    if _NEGATION.search(text):
        raise PromptError("目前看不懂「不要／沒有」這類否定說法，請直接描述想畫的內容")
    background, objects, unknown = "白", [], []
    for clause in filter(None, (c.strip() for c in _SPLIT.split(text))):
        if "背景" in clause or "background" in clause:
            colors = _find(clause, _COLOR_TABLE)
            if len(colors) != 1 or _find(clause, SHAPES):
                raise PromptError(f"背景請單獨寫一種顏色，例如「天藍色背景，黃色太陽」（看到的是「{clause}」）")
            background = colors[0][2]
            unknown.append(_FILLER.sub("", _blank(clause, colors)))
            continue
        pair = _split_relation(clause)
        if pair:
            item, anchor = _parse_object(pair[0]), _parse_object(pair[1])
            if item["count"] > 1 or anchor["count"] > 1:
                raise PromptError("相對位置目前只支援一個圖形對一個圖形")
            item["relation"] = pair[2]
            objects += [anchor, item]  # 先畫底下的，item 永遠緊接在 anchor 後面
        else:
            objects.append(_parse_object(clause))
    if not objects:
        raise PromptError(f"只看到背景，還沒說要畫什麼。目前會畫：{'、'.join(SHAPES)}")
    if sum(o["count"] for o in objects) > MAX_COUNT:
        raise PromptError(f"一張圖最多 {MAX_COUNT} 個圖形")
    below = None
    for o in objects:
        behind = below if o.get("relation") == (0, 0) else background  # 「裡面」是疊在前一個圖形上
        if o["color"] == behind:
            raise PromptError(f"{o['color']}色的{o['shape']}跟後面的顏色一樣會看不見，請換一種顏色")
        if not o["color"]:
            default = DEFAULT_COLOR.get(o["shape"], "藍")
            o["color"] = default if default != behind else "灰"
        below = o["color"]
    unknown += [o.pop("unknown") for o in objects]
    return {"background": background, "objects": objects, "unknown": [u for u in unknown if u]}


_SPARE = [(.5, .5), (.5, .22), (.5, .78), (.22, .5), (.78, .5), (.22, .22), (.78, .22), (.22, .78), (.78, .78)]
_SCALE = {"大": 1.4, "小": .6, None: 1}


def _layout(objects):
    """決定每個圖形的中心與半徑（單位：畫布像素），回傳 [(物件, [(x, y, r), ...])]。"""
    roots = [o for o in objects if "relation" not in o]
    if any(o["place"] for o in roots):  # 有人指定位置時，沒指定的依序放到空位，避免疊在一起
        spare = [p for p in _SPARE if p not in [o["place"] for o in roots]]
        for o in roots:
            if not o["place"] and spare:
                o["place"] = spare.pop(0)
    slots = sum(o["count"] for o in roots)
    per_row = min(slots, 4)
    rows = math.ceil(slots / per_row)
    cell_w, cell_h = CANVAS / per_row, CANVAS / rows
    placed, slot = [], 0

    def clamp(v, half):
        return min(max(v, half + 20), CANVAS - half - 20)

    for i, o in enumerate(objects):
        if "relation" in o:
            continue  # 已跟著前一個圖形一起排好
        n, scale = o["count"], _SCALE[o["size"]]
        partner = objects[i + 1] if i + 1 < len(objects) and "relation" in objects[i + 1] else None
        if o["place"]:
            r = min(CANVAS * min(.135, .34 / n) * scale, (CANVAS / 2 - 20) / (1 + (n - 1) * 1.05))
            px = clamp(o["place"][0] * CANVAS, (n - 1) * 1.05 * r + r)
            spots = [(px + (k - (n - 1) / 2) * 2.1 * r, clamp(o["place"][1] * CANVAS, r), r) for k in range(n)]
        else:
            r = CANVAS * .26 * scale if slots == 1 else min(cell_w, cell_h) * .42 * min(scale, 1)
            r = min(r, min(cell_w, cell_h) * .2) if partner else r
            spots = []
            for _ in range(n):
                in_row = min(per_row, slots - slot // per_row * per_row)
                spots.append(((slot % per_row + .5 + (per_row - in_row) / 2) * cell_w, (slot // per_row + .5) * cell_h, r))
                slot += 1
        if not partner:
            placed.append((o, spots))
            continue
        (dx, dy), (x, y, r) = partner["relation"], spots[0]
        r2 = r * .5 if dx == dy == 0 else r * _SCALE[partner["size"]]
        gap = r + r2
        x2, y2 = x + dx * gap / 2, y + dy * gap / 2  # 兩個圖形以原本的位置為中心分開
        x, y = x - dx * gap / 2, y - dy * gap / 2
        shift_x = clamp(x2, r2) - x2 + clamp(x, r) - x
        shift_y = clamp(y2, r2) - y2 + clamp(y, r) - y
        placed += [(o, [(x + shift_x, y + shift_y, r)]), (partner, [(x2 + shift_x, y2 + shift_y, r2)])]
    return placed


def _shape_lines(shape, color, x, y, r):
    """一個圖形的畫圖指令；座標都直接寫成數字，方便使用者改。"""
    fill, dark = COLORS[color], tuple(int(c * .6) for c in COLORS[color])
    ink = COLORS["黑"]

    def box(cx, cy, rx, ry=None):
        ry = rx if ry is None else ry
        return tuple(round(v) for v in (cx - rx, cy - ry, cx + rx, cy + ry))

    def pts(pairs):
        return [(round(x + px * r), round(y + py * r)) for px, py in pairs]

    def polar(n, outer, inner, turn=-90):
        return [((outer if i % 2 == 0 else inner) * math.cos(math.radians(turn + 180 * i / n)),
                 (outer if i % 2 == 0 else inner) * math.sin(math.radians(turn + 180 * i / n))) for i in range(2 * n)]

    def ellipse(b, c=fill):
        return f"draw.ellipse({b}, fill={c})"

    def polygon(p, c=fill):
        return f"draw.polygon({pts(p)}, fill={c})"

    def rect(b, c=fill):
        return f"draw.rectangle({b}, fill={c})"

    if shape == "圓形":
        return [ellipse(box(x, y, r))]
    if shape == "橢圓形":
        return [ellipse(box(x, y, r, r * .6))]
    if shape == "正方形":
        return [rect(box(x, y, r * .88))]
    if shape == "長方形":
        return [rect(box(x, y, r, r * .6))]
    if shape == "三角形":
        return [polygon([(0, -.9), (-.9, .9), (.9, .9)])]
    if shape == "菱形":
        return [polygon([(0, -1), (.7, 0), (0, 1), (-.7, 0)])]
    if shape == "星星":
        return [polygon(polar(5, 1, .4))]
    if shape == "愛心":
        curve = [(16 * math.sin(t) ** 3 / 17,
                  -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) / 17)
                 for t in (math.tau * i / 60 for i in range(60))]
        return [polygon(curve)]
    if shape == "太陽":
        return [polygon(polar(12, 1, .72)), ellipse(box(x, y, r * .66), fill),
                f"draw.ellipse({box(x, y, r * .62)}, outline={dark}, width={max(2, round(r * .03))})"]
    if shape == "月亮":
        outer = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in range(50, 311, 5)]
        inner = [(.42 + .8 * math.cos(math.radians(a)), .8 * math.sin(math.radians(a))) for a in range(286, 73, -5)]
        return [polygon(outer + inner)]
    if shape == "雲":
        return [ellipse(box(x + dx * r, y + dy * r, s * r)) for dx, dy, s in
                ((-.55, .15, .4), (-.1, -.15, .5), (.45, .1, .45))] + [rect(box(x - .05 * r, y + .35 * r, .5 * r, .2 * r))]
    if shape == "樹":
        return [rect(box(x, y + .65 * r, .13 * r, .35 * r), COLORS["棕"])] + [
            ellipse(box(x + dx * r, y + dy * r, s * r)) for dx, dy, s in ((-.35, .05, .42), (.35, .05, .42), (0, -.45, .52))]
    if shape == "房子":
        return [rect(box(x, y + .4 * r, .7 * r, .55 * r), COLORS["白"] if color != "白" else COLORS["灰"]),
                f"draw.rectangle({box(x, y + .4 * r, .7 * r, .55 * r)}, outline={dark}, width={max(2, round(r * .03))})",
                polygon([(0, -.95), (-.95, -.12), (.95, -.12)]),
                rect(box(x - .3 * r, y + .65 * r, .16 * r, .3 * r), COLORS["棕"]),
                rect(box(x + .3 * r, y + .35 * r, .18 * r), COLORS["天藍"])]
    if shape == "花":
        return [rect(box(x, y + .55 * r, .05 * r, .45 * r), COLORS["綠"])] + [
            ellipse(box(x + .33 * r * math.cos(a), y - .35 * r + .33 * r * math.sin(a), .25 * r))
            for a in (math.tau * i / 6 for i in range(6))] + [
            ellipse(box(x, y - .35 * r, .2 * r), COLORS["黃"] if color != "黃" else COLORS["橙"])]
    eye = COLORS["白"] if color == "黑" else ink
    if shape == "笑臉":
        return [ellipse(box(x, y, r)), ellipse(box(x - .35 * r, y - .25 * r, .11 * r), eye),
                ellipse(box(x + .35 * r, y - .25 * r, .11 * r), eye),
                f"draw.arc({box(x, y + .05 * r, .55 * r)}, 20, 160, fill={eye}, width={max(3, round(r * .07))})"]
    # 貓
    whisker = max(2, round(r * .025))
    lines = [polygon([(-.8, -.95), (-.85, -.1), (-.2, -.6)]), polygon([(.8, -.95), (.85, -.1), (.2, -.6)]),
             ellipse(box(x, y + .1 * r, .88 * r, .8 * r)),
             ellipse(box(x - .35 * r, y - .05 * r, .1 * r, .15 * r), eye),
             ellipse(box(x + .35 * r, y - .05 * r, .1 * r, .15 * r), eye),
             polygon([(-.09, .22), (.09, .22), (0, .33)], COLORS["粉紅"] if color != "粉紅" else ink),
             f"draw.arc({box(x - .14 * r, y + .36 * r, .14 * r)}, 0, 180, fill={eye}, width={whisker * 2})",
             f"draw.arc({box(x + .14 * r, y + .36 * r, .14 * r)}, 0, 180, fill={eye}, width={whisker * 2})"]
    for side in (-1, 1):
        for y0, y1 in ((.22, .12), (.34, .38)):
            lines.append(f"draw.line({pts([(side * .3, y0), (side * .8, y1)])}, fill={eye}, width={whisker})")
    return lines


def write_code(prompt):
    """描述 → (Python 程式, 看不懂而略過的字)。描述裡的原文不會被放進程式。"""
    scene = parse(prompt)
    lines = ["from PIL import Image, ImageDraw", "",
             f"# 背景：{scene['background']}色",
             f'image = Image.new("RGB", ({CANVAS}, {CANVAS}), {COLORS[scene["background"]]})',
             "draw = ImageDraw.Draw(image)"]
    for item, spots in _layout(scene["objects"]):
        for x, y, r in spots:
            lines += ["", f"# {item['color']}色的{item['shape']}",
                      *_shape_lines(item["shape"], item["color"], x, y, r)]
    lines += ["", "# 縮小一半，讓邊緣平滑", f"image = image.resize(({CANVAS // 2}, {CANVAS // 2}), Image.LANCZOS)",
              'image.save("drawing.png")', ""]
    return "\n".join(lines), scene["unknown"]


# ── 檢查與執行 ───────────────────────────────────────────────────────────────

_NODES = (ast.Module, ast.ImportFrom, ast.Import, ast.alias, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If,
          ast.Name, ast.Load, ast.Store, ast.Attribute, ast.Call, ast.keyword, ast.Constant, ast.Tuple, ast.List,
          ast.Subscript, ast.Slice, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
          ast.UnaryOp, ast.USub, ast.UAdd, ast.Not, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
          ast.BoolOp, ast.And, ast.Or, ast.IfExp, ast.ListComp, ast.GeneratorExp, ast.comprehension)
_BUILTINS = {"range", "int", "float", "round", "min", "max", "abs", "len", "enumerate", "zip"}
_ATTRS = {"new", "Draw", "ellipse", "rectangle", "rounded_rectangle", "polygon", "line", "arc", "chord", "pieslice",
          "point", "resize", "save", "append", "LANCZOS", "sin", "cos", "pi", "tau", "radians", "sqrt"}


def check_code(code):
    """只允許純畫圖程式，違反就丟 ValueError。擋的是寫錯或亂寫的程式，不是防駭客的沙盒。"""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ValueError(f"不是合法的 Python 程式：{exc}") from None
    nodes = list(ast.walk(tree))
    called = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    names = _BUILTINS | {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    names |= {"Image", "ImageDraw", "math"}
    saves = 0
    for n in nodes:
        where = f"第 {getattr(n, 'lineno', '?')} 行"
        if not isinstance(n, _NODES):
            raise ValueError(f"{where}：不允許 {type(n).__name__}")
        if isinstance(n, ast.Import) and [(a.name, a.asname) for a in n.names] != [("math", None)]:
            raise ValueError(f"{where}：只能匯入 math 與 PIL 的 Image、ImageDraw")
        if isinstance(n, ast.ImportFrom) and (n.module != "PIL" or n.level or any(
                a.name not in ("Image", "ImageDraw") or a.asname for a in n.names)):
            raise ValueError(f"{where}：只能匯入 math 與 PIL 的 Image、ImageDraw")
        if isinstance(n, ast.Name) and (n.id.startswith("_") or n.id not in names):
            raise ValueError(f"{where}：不允許使用 {n.id}")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and abs(n.value) > 4096:
            raise ValueError(f"{where}：數字太大（上限 4096）")
        if isinstance(n, ast.Attribute):
            if n.attr not in _ATTRS or not isinstance(n.ctx, ast.Load):
                raise ValueError(f"{where}：不允許使用 .{n.attr}")
            if n.attr == "save" and id(n) not in called:
                raise ValueError(f"{where}：save 只能直接呼叫")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr == "save":
                saves += 1
                if n.keywords or [getattr(a, "value", None) for a in n.args] != ["drawing.png"]:
                    raise ValueError(f'{where}：只能存成 save("drawing.png")')
            if n.func.attr in ("new", "resize"):
                sizes = [a for a in n.args if isinstance(a, ast.Tuple)]
                first = sizes[0].elts if sizes else []
                if len(first) != 2 or not all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in first):
                    raise ValueError(f"{where}：圖片尺寸要直接寫數字，例如 (512, 512)")
    if saves != 1:
        raise ValueError('程式要有剛好一次 image.save("drawing.png")')


def run_code(code, out_dir, timeout=TIMEOUT):
    """檢查後在 out_dir 存成 drawing.py 並執行，回傳 PNG 路徑。"""
    from PIL import Image
    check_code(code)
    python = shutil.which("python") if getattr(sys, "frozen", False) else sys.executable
    if not python:
        raise RuntimeError("找不到 Python，無法執行畫圖程式")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script, picture = out_dir / "drawing.py", out_dir / "drawing.png"
    if script.exists() or picture.exists():
        raise FileExistsError(f"{out_dir} 已有作品，不覆蓋")
    script.write_text(code, encoding="utf-8")
    try:
        # -I：不讀使用者環境變數與目前資料夾的模組
        done = subprocess.run([python, "-I", str(script)], cwd=out_dir, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"畫圖程式超過 {timeout} 秒，已停止") from None
    if done.returncode:
        raise RuntimeError(f"畫圖程式執行失敗：{(done.stderr.strip().splitlines() or ['沒有錯誤訊息'])[-1]}")
    with Image.open(picture) as image:
        image.verify()
    return picture


def new_folder():
    return OUTPUT_DIR / uuid.uuid4().hex[:12]


def draw(prompt, out_dir=None):
    """描述 → (PNG 路徑, 程式路徑, 略過的字)。"""
    code, unknown = write_code(prompt)
    picture = run_code(code, out_dir or new_folder())
    return picture, picture.with_name("drawing.py"), unknown


def main():
    parser = argparse.ArgumentParser(description="寫 Python 程式生圖（不使用躁點、不需訓練）")
    parser.add_argument("prompt", nargs="?", help="要畫的內容")
    parser.add_argument("--run", type=Path, metavar="PY", help="檢查並執行自己改過的畫圖程式")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if bool(args.prompt) == bool(args.run):
        parser.error("請給一句描述，或用 --run 指定程式")
    try:
        if args.run:
            print(f"圖片：{run_code(args.run.read_text(encoding='utf-8'), args.out_dir or new_folder())}")
            return
        picture, script, unknown = draw(args.prompt, args.out_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"錯誤：{exc}\n")
    print(f"圖片：{picture}\n程式：{script}")
    if unknown:
        print(f"沒看懂、已略過：{'、'.join(unknown)}")


if __name__ == "__main__":
    main()
