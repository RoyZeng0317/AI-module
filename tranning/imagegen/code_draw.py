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
    "深紅": (145, 15, 25), "深綠": (15, 85, 45), "淺綠": (150, 220, 140),
}
_COLOR_WORDS = {
    "紅": "red", "橙": "orange", "黃": "yellow", "綠": "green", "藍": "blue", "紫": "purple", "粉紅": "pink",
    "黑": "black", "白": "white", "灰": "gray", "棕": "brown", "天藍": "sky blue", "深藍": "navy", "金": "gold",
    "深紅": "dark red", "深綠": "dark green", "淺綠": "light green",
}
_COLOR_ALIASES = {"橘": "橙", "粉": "粉紅", "咖啡": "棕", "褐": "棕", "淺藍": "天藍", "水藍": "天藍", "grey": "灰",
                  "light blue": "天藍", "dark blue": "深藍",
                  "金黃": "金"}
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
_ENGLISH_COUNTS = {"a couple of": 2, "a dozen": 12, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                   "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "one": 1, "an": 1, "a": 1}
_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"兩": 2}
_MEASURE = "個顆朵棵棟隻片座間張"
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
    (1, 0): ("右邊", "右側", "右方", "旁邊", "to the right of", "right of", "next to", "beside"),
    (0, -1): ("上面", "上方", "上有", "上的", "above", "on top of"),
    (0, 1): ("下面", "下方", "下有", "下的", "below", "under"),
    (0, 0): ("裡面", "裏面", "裡", "中間", "inside"),
}
_SIMPLIFIED = str.maketrans("红黄绿蓝紫橘圆椭长阳爱脸猫树云颗两栋只个间边侧顶里画帮请图颜还与没别无张场满许",
                            "紅黃綠藍紫橘圓橢長陽愛臉貓樹雲顆兩棟隻個間邊側頂裡畫幫請圖顏還與沒別無張場滿許")
_NEGATION = re.compile(r"不要|不能有|不是|沒有|不用|別畫|別用|\b(?:no|not|without|don't)\b")
_DETAIL = re.compile(r"花蕊|花瓣|花園|屋頂|窗戶|樹幹|樹葉|眼睛|耳朵|前面|後面|\b(?:door|window|roof|eyes?|ears?)\b")
# 這些數量說法沒有明確數字；猜錯會畫出錯的圖，所以請使用者講清楚
_VAGUE = re.compile(rf"很多|許多|好多|大量|無數|幾\s*[{_MEASURE}]|一些|一堆|一群|[零一二兩三四五六七八九十]*[百千萬]+|[二兩三四五六七八九十]排|"
                    r"第\s*[\d一二三四五六七八九十]+|-\s*\d+|\d+\s*\.\s*\d+|\d+\s*[x×*]\s*\d+|"
                    r"\b(?:many|some|few|several|lots|dozens|hundreds?|thousands?)\b")
_FILLER = re.compile(r"我想要|我想|我要|想要|請|幫我|幫忙|畫面|畫出|畫|生成|產生|做|一排|一張|圖片|圖案|圖|顏色|色|背景|有|的|在|是|各|很|比較|"
                     rf"一點|一|[{_MEASURE}]|"
                     r"\b(?:i want|i'd like|please|can you|draw|make|me|a|an|picture|image|color|colour|of|the|on|in|at|to|with|"
                     r"there|is|are|background|it|x)\b|[.。!！?？:：'\"「」]")
_JOIN = r"以及|還有|和|跟|與|、|\band\b"
_SPLIT = re.compile(rf"({_JOIN}|[，,;；。]|\bwith\b)")


class PromptError(ValueError):
    """描述看不懂；訊息會直接給使用者看。"""


def _find(text, table, plural=True):
    """找出 text 裡出現的 (位置, 結束, key)，長詞優先，重疊的只算一次。"""
    words = sorted(((w, key) for key, group in table.items() for w in ([group] if isinstance(group, str) else group)),
                   key=lambda pair: -len(pair[0]))
    found, used = [], set()
    for word, key in words:
        pattern = rf"\b{re.escape(word)}{'(?:e?s)?' if plural else ''}\b" if word.isascii() else re.escape(word)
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


_COLOR = "|".join(re.escape(w) for w in sorted((w for ws in _COLOR_TABLE.values() for w in ws), key=len, reverse=True))
_BACKGROUND = re.compile(
    rf"背景(?:顏色)?(?:是|為|用)?\s*(?P<a>{_COLOR})\s*色?的?|(?P<b>{_COLOR})\s*色?的?\s*背景(?:的|上|中|裡)*|"
    rf"(?P<d>{_COLOR})\s*色?底(?![部下])(?:的|上|，|,)*|\bon\s+(?P<e>{_COLOR})\s*(?=$|[,.，。])|"
    rf"\b(?:(?:on|with|in|against)\s+)?(?:an?\s+|the\s+)?(?P<c>{_COLOR})\s+background\b")
_SKY = re.compile(rf"(?:在\s*)?(?:(?P<a>{_COLOR})\s*色?的?\s*)?(?P<sky>夜空|星空|黑夜|夜晚|晚上|天空|天上)(?:是\s*(?P<b>{_COLOR})\s*色?的?)?(?:中|上|裡|下)*|"
                  rf"(?:在\s*)?(?P<day>藍天|白天)(?:的|中|上|裡|下)*|"
                  rf"\b(?:(?:in|under|with|on)\s+)?(?:an?\s+|the\s+)?(?:(?P<c>{_COLOR})\s+)?(?P<night>night\s+)?(?P<sky2>sky)\b(?:\s+(?:with|and)\b)?")
_SCENERY = re.compile(r"草地|草原|草皮|海邊|大海|海上|沙灘|山上|山頂|河邊|馬路|\b(?:grass|sea|beach|hill|road)\b")
_ON_IT = re.compile(r"\b(?P<up>on top|above)(?: of)?(?: it)?\s*$|\b(?P<down>below|under|underneath)(?: it)?\s*$|\b(?P<inside>inside)(?: it)?\s*$")


def _color_name(word):
    return next(name for name, words in _COLOR_TABLE.items() if word in words)


def _clean(text):
    return " ".join(_FILLER.sub(" ", text).split())


def _chinese_number(word):
    tens, ten, ones = word.rpartition("十")
    if not ten:
        return _DIGITS[word] if len(word) == 1 else None
    if len(tens) > 1 or len(ones) > 1:
        return None
    return (_DIGITS[tens] if tens else 1) * 10 + (_DIGITS[ones] if ones else 0)


def _take_count(text):
    """回傳 (數量或 None, 拿掉數量後的文字)。"""
    found = [(m.span(), int(m.group())) for m in re.finditer(r"\d+", text)]
    found += [(m.span(1), _chinese_number(m.group(1)))
              for m in re.finditer(rf"([零一二兩三四五六七八九十]+)\s*(?=[{_MEASURE}])", text)]
    if not found:
        found = [((start, end), _ENGLISH_COUNTS[key])
                 for start, end, key in _find(text, {w: w for w in _ENGLISH_COUNTS}, plural=False)]
        found = [f for f in found if f[1] > 1] or found[:1]
    if not found:
        if re.search(r"[二兩三四五六七八九十]", text):
            raise PromptError(f"「{text.strip()}」的數量看不懂，請寫成「3個」這樣")
        return None, text
    if len(found) > 1:
        raise PromptError("同一個圖形寫了好幾個數量，請只寫一個")
    span, count = found[0]
    if count is None or not 1 <= count <= MAX_COUNT:
        raise PromptError(f"數量要在 1 到 {MAX_COUNT} 之間")
    return count, _blank(text, [span])


def _attributes(text):
    """顏色、大小、位置、數量；看不懂的字放在 unknown。"""
    places = _find(text, PLACES)
    rest = _blank(text, places)
    colors = _find(rest, _COLOR_TABLE)
    rest = _blank(rest, colors)
    sizes = _find(rest, SIZES)
    count, rest = _take_count(_blank(rest, sizes))
    if len(colors) > 1:
        raise PromptError("每個圖形請只指定一種顏色")
    if len(sizes) > 1:
        raise PromptError("每個圖形請只指定一種大小，不同大小請分開寫")
    if len(places) > 1:
        raise PromptError("每個圖形請只指定一個位置，不同的圖形請用逗號分開")
    return {"color": colors[0][2] if colors else None, "size": sizes[0][2] if sizes else None, "count": count,
            "place": places[0][2] if places else None, "unknown": _clean(rest)}


def _parse_object(text):
    shapes = _find(text, SHAPES)
    if not shapes:
        raise PromptError(f"看不懂「{text.strip()}」要畫什麼。目前會畫：{'、'.join(SHAPES)}")
    if len(shapes) > 1:
        raise PromptError(f"「{text.strip()}」裡有好幾個圖形，請用逗號分開")
    # 先拿掉形狀，「三角形」的三才不會被當成數量
    return {"shape": shapes[0][2], **_attributes(_blank(text, shapes))}


def _split_relation(text):
    """「A 在 B 的上面」「B 上面有 A」「A above B」→ (A, B, 方向)；不是相對位置就回傳 None。"""
    shapes = _find(text, SHAPES)
    if len(shapes) != 2:
        return None
    # 「左邊的圓形在正方形上面」：只看緊跟在第二個圖形後面，或夾在兩個圖形中間的方位
    hits = [h for h in _find(text, RELATIONS) if h[0] >= shapes[0][1]]
    if len(hits) != 1:
        return None
    start, end, direction = hits[0]
    if text[start:end].isascii():
        return text[:start], text[end:], direction
    if start >= shapes[1][1]:
        middle = text.find("在", shapes[0][1], shapes[1][0])
        return (text[:middle], text[middle + 1:start], direction) if middle >= 0 and not _clean(text[end:]) else None
    return text[end:], text[:start], direction


def _anchor_index(anchor, objects):
    """相對位置提到的圖形若前面已經說過，就用同一個，不要再畫一個；否則加到清單。"""
    for i in range(len(objects) - 1, -1, -1):
        if objects[i]["shape"] == anchor["shape"] and anchor["color"] in (None, objects[i]["color"]):
            break
    else:
        objects.append(anchor)
        i = len(objects) - 1
    if (objects[i]["count"] or 1) > 1:
        raise PromptError(f"有好幾個{anchor['shape']}，不知道要以哪一個為準")
    return i


def _mentioned(item, objects):
    """「圓形和方形，方形是紅色的」：後面又提到同一個圖形時，回傳它的編號，沒有就是 None。"""
    hits = [i for i, o in enumerate(objects) if o["shape"] == item["shape"] and (
        not item["color"] or o["color"] in (None, item["color"]))]
    return hits[-1] if len(hits) == 1 and not item["count"] else None


def _attach(item, index, direction, objects):
    """讓 item 跟著 objects[index]；item 若是前面說過的圖形就搬過來，不重複畫。"""
    old = _mentioned(item, objects)
    if old is not None and old != index and "relation" not in objects[old] and (
            objects[old]["count"] or 1) == 1 and not any(o.get("anchor") == old for o in objects):
        earlier = objects.pop(old)
        item = {k: item[k] or earlier[k] for k in item}
        item["place"] = None
        for o in objects:
            if o.get("anchor", -1) > old:
                o["anchor"] -= 1
        index -= index > old
    objects.append({**item, "relation": direction, "anchor": index})
    return index


def _parse_objects(text):
    """逐段解析；「紅色和藍色的圓形」「左上角和右上角各一朵雲」這種共用圖形的說法也會展開。"""
    clauses, joiner = [], ""  # [(前面的連接詞, 內容)]
    for i, part in enumerate(_SPLIT.split(text)):
        if i % 2:
            joiner = part
        elif _clean(part):
            pieces = [part]
            shapes = _find(part, SHAPES)
            if len(shapes) == 2 and _find(part[:shapes[0][0]], PLACES):
                # 「左邊一個圓形右邊一個正方形」：兩個都是畫面上的位置
                between = [h for h in _find(part, PLACES) if shapes[0][1] <= h[0] and h[1] <= shapes[1][0]]
                if len(between) == 1:
                    pieces = [part[:between[0][0]], part[between[0][0]:]]
            clauses += [(joiner if k == 0 else "，", piece.strip()) for k, piece in enumerate(pieces)]

    def joined(j):
        return bool(re.fullmatch(_JOIN, clauses[j][0]))

    objects, shared, follow = [], [], None  # follow：(基準編號, 方向)，給「上面有A和B」「…，右邊有C」沿用
    for j, (before, clause) in enumerate(clauses):
        if not _find(clause, SHAPES):
            extra = _attributes(clause)
            if extra["unknown"] or not (extra["color"] or extra["place"] or extra["size"]):
                _parse_object(clause)  # 一定會丟出「看不懂要畫什麼」
            if j + 1 < len(clauses) and joined(j + 1):
                shared.append(extra)
            elif objects and not shared and not extra["count"] and all(
                    not (extra[k] and objects[-1][k]) for k in ("color", "size", "place")):
                objects[-1].update({k: extra[k] for k in ("color", "size", "place") if extra[k]})
            else:
                raise PromptError(f"看不懂「{clause}」是在說哪個圖形")
            continue
        pair = _split_relation(clause)
        if pair:
            if shared:
                raise PromptError(f"看不懂「{clause}」跟前面的關係，請分開寫")
            item = _parse_object(pair[0])
            index = _anchor_index(_parse_object(pair[1]), objects)
            if item["place"]:
                raise PromptError(f"「{clause}」同時有畫面位置和相對位置，請只寫一種")
            follow = (_attach(item, index, pair[2], objects), pair[2])
            continue
        on_it = _ON_IT.search(clause)
        if before == "with" and on_it and objects and not shared:
            index = len(objects) - 1
            if (objects[index]["count"] or 1) > 1:
                raise PromptError("相對位置只能以一個圖形為準")
            item = _parse_object(clause[:on_it.start()])
            direction = (0, -1) if on_it["up"] else (0, 1) if on_it["down"] else (0, 0)
            objects.append({**item, "relation": direction, "anchor": index})
            continue
        if follow and not shared:
            start = re.match(rf"\s*({'|'.join(w for ws in RELATIONS.values() for w in ws if not w.isascii())})\s*(?:則|還)?有", clause)
            if start:  # 「房子左邊有樹，右邊有花」：右邊仍然是指房子的右邊
                direction = next(d for d, ws in RELATIONS.items() if start.group(1) in ws)
                follow = (follow[0], direction)
                objects.append({**_parse_object(clause[start.end():]), "relation": direction, "anchor": follow[0]})
                continue
        item = _parse_object(clause)
        if follow and joined(j) and not shared and not item["place"]:
            objects.append({**item, "relation": follow[1], "anchor": follow[0]})
            continue
        follow = None
        old = _mentioned(item, objects)
        start = _find(clause, SHAPES)[0]
        if old is not None and not shared and _clean(clause[:start[0]]) == "" and re.match(
                r"\s*(?:在|是|\bis\b|\bon\b|\bat\b)", clause[start[1]:]):
            for key in ("color", "size", "place"):
                if item[key] and objects[old][key] not in (None, item[key]):
                    raise PromptError(f"「{clause}」跟前面說的不一樣，請只寫一次")
                objects[old][key] = item[key] or objects[old][key]
            continue
        if objects and re.match(r"(?:在)?(?:正?中間|中央)", clause) and "relation" not in objects[-1] and not objects[-1]["place"]:
            if objects[-1]["count"] == 2:  # 「兩棵樹，中間有一棟房子」：房子在兩棵樹之間
                one = {**objects.pop(), "count": 1}
                objects += [{**one, "place": (.22, .5)}, {**one, "place": (.78, .5), "unknown": ""}]
            elif (objects[-1]["count"] or 1) > 2:
                raise PromptError("「中間」是哪兩個圖形的中間不清楚，請改寫位置")
        if "各" in clause and not shared:
            k, back = j, len(objects) - 1
            while k > 0 and joined(k) and back >= 0 and not objects[back]["count"]:
                objects[back]["count"] = item["count"]  # 「星星和月亮各三個」
                k, back = k - 1, back - 1
            if k == j:
                raise PromptError(f"看不懂「{clause}」的「各」是指哪些，請分開寫")
        for extra in shared:
            if "各" not in clause and ((not extra["count"] and (item["count"] or 1) > 1)
                                      or ((extra["count"] or 1) > 1 and not item["count"])):
                raise PromptError(f"「{clause}」的數量要怎麼分配不清楚，請每種各寫一個數量")
            objects.append({**item, **{k: v for k, v in extra.items() if v}, "unknown": ""})
        shared = []
        objects.append(item)
    if shared:
        raise PromptError("最後少了要畫的圖形")
    return objects


def parse(prompt):
    """描述 → {"background": 顏色名, "objects": [...], "unknown": [...], "notes": [...]}。"""
    text = " ".join(prompt.lower().split()).translate(_SIMPLIFIED).replace("圓圓的", "")
    if not text:
        raise PromptError("請輸入要畫的內容，例如：紅色圓形在藍色正方形上面")
    if len(text) > 500:
        raise PromptError("描述請在 500 字以內")
    for pattern, message in ((_NEGATION, "目前看不懂「{}」這類否定說法，請直接描述想畫的內容"),
                             (_DETAIL, "目前不能指定「{}」這種細節或前後關係"),
                             (_SCENERY, "目前不會畫「{}」這種場景，可以改用「綠色背景」這類說法"),
                             (_VAGUE, "「{}」不是明確的數量，請寫 1 到 " + str(MAX_COUNT) + " 之間的數字")):
        hit = pattern.search(text)
        if hit:
            raise PromptError(message.format(hit.group().strip()))
    text = re.sub(r"([紅黃綠藍紫黑白灰])\1的", r"\1色的", text)
    names = "|".join(w for ws in SHAPES.values() for w in sorted(ws, key=len, reverse=True) if not w.isascii())
    text = re.sub(rf"({names})的?左右(?:兩邊|兩側)?各有?([^，,;；。]+)", r"\1左邊有\2，右邊有\2", text)
    text = re.sub(r"左右(?:兩邊|兩側)?各", "左邊和右邊各", text)
    text = re.sub(r"四個?(?:角落|角)各", "左上角和右上角和左下角和右下角各", text)

    chosen = []
    for pattern in (_BACKGROUND, _SKY):
        for m in pattern.finditer(text):
            found = m.groupdict()
            words = [found[k] for k in "abcde" if found.get(k)]
            if words:
                chosen.append(_color_name(words[0]))
            elif not chosen:
                chosen.append("深藍" if (found["sky"] or "").startswith(("夜", "星", "黑", "晚")) or found["night"] else "天藍")
        text = pattern.sub(" ", text)
    if len(set(chosen)) > 1:
        raise PromptError("背景請只指定一種顏色")
    if "背景" in text or "background" in text:
        raise PromptError("看不懂背景要什麼顏色，請寫成「天藍色背景」")

    objects = _parse_objects(text)
    if not objects:
        raise PromptError(f"只看到背景，還沒說要畫什麼。目前會畫：{'、'.join(SHAPES)}")
    for o in objects:
        o["count"] = o["count"] or 1
    if sum(o["count"] for o in objects) > MAX_COUNT:
        raise PromptError(f"一張圖最多 {MAX_COUNT} 個圖形")
    spots = [o["place"] for o in objects if o["place"] and "relation" not in o]
    if len(spots) != len(set(spots)):
        raise PromptError("有兩種圖形放在同一個位置會重疊，請改成不同位置")

    background, notes = chosen[0] if chosen else "白", []
    if not chosen and any((o["color"] or DEFAULT_COLOR.get(o["shape"])) == "白" and o.get("relation") != (0, 0)
                          for o in objects):
        background = "天藍"
        notes.append("背景改成天藍色，白色才看得見")
    for o in objects:
        behind = objects[o["anchor"]]["color"] if o.get("relation") == (0, 0) else background  # 「裡面」是疊在前一個圖形上
        if o["color"] == behind:
            raise PromptError(f"{o['color']}色的{o['shape']}跟後面的顏色一樣會看不見，請換一種顏色")
        if not o["color"]:
            default = DEFAULT_COLOR.get(o["shape"], "藍")
            o["color"] = default if default != behind else "灰"
    unknown = [u for u in (o.pop("unknown") for o in objects) if u]
    return {"background": background, "objects": objects, "unknown": unknown, "notes": notes}


_SPARE = [(.5, .5), (.5, .22), (.5, .78), (.22, .5), (.78, .5), (.22, .22), (.78, .22), (.22, .78), (.78, .78)]
_SCALE = {"大": 1.4, "小": .6, None: 1}


def _group(objects, root):
    """以 root 為原點、半徑 1，算出所有跟著它的圖形：[(編號, [(x, y, r), ...])]。"""
    done = {root: [(0, 0, 1)]}
    pending = [i for i, o in enumerate(objects) if "relation" in o]  # anchor 一定排在前面
    for i in pending:
        if i in done or objects[i]["anchor"] not in done:
            continue
        anchor, direction = objects[i]["anchor"], objects[i]["relation"]
        ax, ay, ar = done[anchor][0]
        same = [k for k in pending if objects[k]["anchor"] == anchor and objects[k]["relation"] == direction]
        total = sum(objects[k]["count"] for k in same)  # 同一側的全部排成一排
        slot = 0
        for k in same:
            done[k] = []
            for _ in range(objects[k]["count"]):
                r = ar * (min(.5, .8 / total) if direction == (0, 0) else min(_SCALE[objects[k]["size"]], 1.4))
                side = (slot - (total - 1) / 2) * 2.1 * (r if direction == (0, 0) else ar)
                dx, dy = direction
                done[k].append((ax + dx * (ar + r) + (side if not dx else 0), ay + dy * (ar + r) + (side if dx else 0), r))
                slot += 1
    return sorted(done.items())


def _place_all(objects, shrink):
    roots = [i for i, o in enumerate(objects) if "relation" not in o]
    if any(objects[i]["place"] for i in roots):  # 有人指定位置時，沒指定的依序放到空位
        spare = [p for p in _SPARE if p not in [objects[i]["place"] for i in roots]]
        for i in roots:
            if not objects[i]["place"] and spare:
                objects[i]["place"] = spare.pop(0)
    slots = sum(objects[i]["count"] for i in roots)
    per_row = slots if slots <= 6 else {9: 3, 10: 5}.get(slots, 4)
    rows = math.ceil(slots / per_row)
    cell_w, cell_h = CANVAS / per_row, CANVAS / rows
    spots, slot = {}, 0

    def fit(members, cx, cy, unit, limit):
        """把一組圖形縮放到 limit 以內，中心放在 (cx, cy)，並整組移回畫布內。"""
        flat = [c for _, circles in members for c in circles]
        x0, x1 = min(x - r for x, _, r in flat), max(x + r for x, _, r in flat)
        y0, y1 = min(y - r for _, y, r in flat), max(y + r for _, y, r in flat)
        unit = min(unit, limit / max(x1 - x0, y1 - y0))
        half_w, half_h = (x1 - x0) * unit / 2 + 20, (y1 - y0) * unit / 2 + 20
        cx, cy = min(max(cx, half_w), CANVAS - half_w), min(max(cy, half_h), CANVAS - half_h)
        for i, circles in members:
            spots.setdefault(i, []).extend((cx + (x - (x0 + x1) / 2) * unit, cy + (y - (y0 + y1) / 2) * unit, r * unit)
                                           for x, y, r in circles)

    for i in roots:
        o, members = objects[i], _group(objects, i)
        scale, n = _SCALE[o["size"]], o["count"]
        if o["place"]:
            if n > 1:
                members = [(i, [((k - (n - 1) / 2) * 2.1, 0, 1) for k in range(n)])]
            fit(members, *(v * CANVAS for v in o["place"]), CANVAS * min(.135, .34 / n) * scale * shrink, CANVAS - 40)
            continue
        for _ in range(n):
            in_row = min(per_row, slots - slot // per_row * per_row)
            cell = min(cell_w, cell_h)
            unit = CANVAS * .26 * scale if slots == 1 else cell * .42 * min(scale, 1)
            limit = cell * .8 if len(members) > 1 else CANVAS - 40
            fit(members, (slot % per_row + .5 + (per_row - in_row) / 2) * cell_w, (slot // per_row + .5) * cell_h,
                unit * shrink, limit)
            slot += 1
    return spots


def _overlaps(objects, spots):
    flat = [(x, y, r) for i in spots if objects[i].get("relation") != (0, 0) for x, y, r in spots[i]]
    return any(abs(a[0] - b[0]) < .9 * (a[2] + b[2]) and abs(a[1] - b[1]) < .9 * (a[2] + b[2])
               for k, a in enumerate(flat) for b in flat[:k])


def _layout(objects):
    """決定每個圖形的中心與半徑（單位：畫布像素），回傳 [(物件, [(x, y, r), ...])]。"""
    for shrink in (1, .85, .7, .55, .4):
        spots = _place_all(objects, shrink)
        if not _overlaps(objects, spots):
            return [(objects[i], spots[i]) for i in sorted(spots)]
    raise PromptError("這些圖形照指定的位置會疊在一起，請減少數量或換位置")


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
    """描述 → (Python 程式, 要告訴使用者的提醒)。描述裡的原文不會被放進程式。"""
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
    return "\n".join(lines), scene["notes"] + [f"沒看懂、已略過：{u}" for u in scene["unknown"]]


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
    """描述 → (PNG 路徑, 程式路徑, 要告訴使用者的提醒)。"""
    code, notes = write_code(prompt)
    picture = run_code(code, out_dir or new_folder())
    return picture, picture.with_name("drawing.py"), notes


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
        picture, script, notes = draw(args.prompt, args.out_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"錯誤：{exc}\n")
    print(f"圖片：{picture}\n程式：{script}")
    for note in notes:
        print(note)


if __name__ == "__main__":
    main()
