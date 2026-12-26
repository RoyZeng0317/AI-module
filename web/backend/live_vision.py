"""即時影像問答的規則層：把最近幾格 YOLO 偵測結果整理成「目前畫面」，再回答問題。

答案全部由偵測結果與像素計算組成，不交給 sinco 語言模型生成：17M 的聊天模型看不到
畫面，讓它回答只會編造（跟 lib/components/see_image.py 同一個原則）。看不出來的事
（文字、人物身分、動作……）直接說做不到。

不依賴 FastAPI／torch，可以單獨測試。
"""

import re
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

# YOLO 單格會忽有忽無：在這段時間內過半數的格子都看到，才算真的在畫面裡。
# 視窗太長會把鏡頭已經移開的東西也算進來。
WINDOW_SEC = 1.2
MAX_FRAMES = 8
# 最新一格超過這個時間就不拿來回答，避免用舊畫面冒充「現在」。
STALE_SEC = 3.0

# COCO 80 類：英文標籤 -> (中文名稱, 量詞, 其他說法)
LABELS = {
    "person": ("人", "個", "人物 行人 people persons"),
    "bicycle": ("腳踏車", "台", "自行車 單車 bike bikes"),
    "car": ("汽車", "台", "車子 轎車 車"),
    "motorcycle": ("機車", "台", "摩托車 motorbike"),
    "airplane": ("飛機", "架", "plane"),
    "bus": ("公車", "台", "巴士 公共汽車"),
    "train": ("火車", "列", "列車 捷運"),
    "truck": ("卡車", "台", "貨車"),
    "boat": ("船", "艘", "ship"),
    "traffic light": ("紅綠燈", "個", "交通號誌"),
    "fire hydrant": ("消防栓", "個", ""),
    "stop sign": ("停車標誌", "個", "停止標誌"),
    "parking meter": ("停車計時器", "個", ""),
    "bench": ("長椅", "張", "長凳"),
    "bird": ("鳥", "隻", "小鳥"),
    "cat": ("貓", "隻", "貓咪 小貓 kitten"),
    "dog": ("狗", "隻", "狗狗 小狗 puppy"),
    "horse": ("馬", "匹", ""),
    "sheep": ("羊", "隻", "綿羊"),
    "cow": ("牛", "頭", ""),
    "elephant": ("大象", "頭", "象"),
    "bear": ("熊", "隻", ""),
    "zebra": ("斑馬", "匹", ""),
    "giraffe": ("長頸鹿", "隻", ""),
    "backpack": ("背包", "個", "後背包"),
    "umbrella": ("雨傘", "把", "傘"),
    "handbag": ("手提包", "個", "包包 purse"),
    "tie": ("領帶", "條", "necktie"),
    "suitcase": ("行李箱", "個", "luggage"),
    "frisbee": ("飛盤", "個", ""),
    "skis": ("滑雪板", "副", "ski"),
    "snowboard": ("單板滑雪板", "塊", ""),
    "sports ball": ("球", "顆", "籃球 足球 ball"),
    "kite": ("風箏", "個", ""),
    "baseball bat": ("球棒", "支", "棒球棒"),
    "baseball glove": ("棒球手套", "個", ""),
    "skateboard": ("滑板", "個", ""),
    "surfboard": ("衝浪板", "個", ""),
    "tennis racket": ("網球拍", "支", "球拍"),
    "bottle": ("瓶子", "個", "水瓶 寶特瓶"),
    "wine glass": ("酒杯", "個", "高腳杯"),
    "cup": ("杯子", "個", "馬克杯 水杯 茶杯 mug"),
    "fork": ("叉子", "支", ""),
    "knife": ("刀子", "把", "刀 knives"),
    "spoon": ("湯匙", "支", ""),
    "bowl": ("碗", "個", ""),
    "banana": ("香蕉", "根", ""),
    "apple": ("蘋果", "顆", ""),
    "sandwich": ("三明治", "個", ""),
    "orange": ("柳橙", "顆", "橘子 柳丁"),
    "broccoli": ("花椰菜", "個", ""),
    "carrot": ("紅蘿蔔", "根", "胡蘿蔔"),
    "hot dog": ("熱狗", "個", ""),
    "pizza": ("披薩", "個", "比薩"),
    "donut": ("甜甜圈", "個", "doughnut"),
    "cake": ("蛋糕", "個", ""),
    "chair": ("椅子", "張", ""),
    "couch": ("沙發", "張", "sofa"),
    "potted plant": ("盆栽", "盆", "植物 plant"),
    "bed": ("床", "張", ""),
    "dining table": ("餐桌", "張", "桌子 桌 table"),
    "toilet": ("馬桶", "個", ""),
    "tv": ("螢幕", "台", "電視 顯示器 monitor television screen"),
    "laptop": ("筆電", "台", "筆記型電腦 電腦 computer"),
    "mouse": ("滑鼠", "個", ""),
    "remote": ("遙控器", "個", ""),
    "keyboard": ("鍵盤", "個", ""),
    "cell phone": ("手機", "支", "電話 phone cellphone"),
    "microwave": ("微波爐", "台", ""),
    "oven": ("烤箱", "台", ""),
    "toaster": ("烤麵包機", "台", ""),
    "sink": ("水槽", "個", "洗手台"),
    "refrigerator": ("冰箱", "台", "fridge"),
    "book": ("書", "本", "書本"),
    "clock": ("時鐘", "個", ""),
    "vase": ("花瓶", "個", ""),
    "scissors": ("剪刀", "把", ""),
    "teddy bear": ("泰迪熊", "隻", "玩偶 娃娃"),
    "hair drier": ("吹風機", "支", "hair dryer"),
    "toothbrush": ("牙刷", "支", ""),
}

# 名稱 -> 英文標籤；中文與英文分開，英文要整個單字才算（car 不可以命中 card）
_ZH_NAMES, _EN_NAMES = {}, {}
for _label, (_zh, _unit, _others) in LABELS.items():
    _EN_NAMES[_label] = _label
    if not _label.endswith("s"):
        _EN_NAMES[_label + ("es" if _label.endswith(("ch", "sh", "x")) else "s")] = _label
    for _name in [_zh, *_others.split()]:
        (_EN_NAMES if _name.isascii() else _ZH_NAMES)[_name] = _label
_EN_NAMES.update({"water bottle": "bottle", "water bottles": "bottle", "buses": "bus", "hair dryer": "hair drier"})
for _word in ("hair", "dryer"):  # 上面用空白切開「hair dryer」產生的半個詞
    _EN_NAMES.pop(_word, None)


def _alternatives(names) -> str:
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


_ZH = f"(?P<name>{_alternatives(_ZH_NAMES)})"
_EN = f"(?P<name>{_alternatives(_EN_NAMES)})"

COLORS = {
    "red": "紅色", "orange": "橘色", "yellow": "黃色", "green": "綠色", "cyan": "青色",
    "blue": "藍色", "purple": "紫色", "pink": "粉紅色", "brown": "咖啡色",
    "beige": "米色", "black": "黑色", "white": "白色", "gray": "灰色",
}
_ZH_COLOR = {"粉紅": "pink", "紅": "red", "橘": "orange", "橙": "orange", "黃": "yellow", "綠": "green",
             "青": "cyan", "藍": "blue", "紫": "purple", "咖啡": "brown", "棕": "brown", "米": "beige", "黑": "black",
             "白": "white", "灰": "gray"}

# 簡體輸入只轉換題目句型與物件名稱會用到的字，不是完整的簡轉繁。
_S2T = str.maketrans(
    "个几颜么里这车么吗边间哪没见测现红黄绿蓝脚摩飞机轿货椅张条桌视脑键盘话书钟猫狗鸟马伞领带鞋"
    "头镜写谁帮说看东辆只支把旁画简瓶苹汤匙剪电笔记显示处长颈鹿热萝卜烤炉冰箱面",
    "個幾顏麼裡這車麼嗎邊間哪沒見測現紅黃綠藍腳摩飛機轎貨椅張條桌視腦鍵盤話書鐘貓狗鳥馬傘領帶鞋"
    "頭鏡寫誰幫說看東輛隻支把旁畫簡瓶蘋湯匙剪電筆記顯示處長頸鹿熱蘿蔔烤爐冰箱面")


@dataclass
class _Frame:
    at: float
    detections: list
    image: np.ndarray


@dataclass
class Item:
    label: str
    box: tuple
    confidence: float


@dataclass
class Scene:
    """回答問題用的「目前畫面」。items 由大到小排列。"""
    items: list
    image: np.ndarray

    def find(self, label: str) -> list:
        return [i for i in self.items if i.label == label]


@dataclass
class SceneMemory:
    frames: deque = field(default_factory=lambda: deque(maxlen=MAX_FRAMES))

    def add(self, image: np.ndarray, detections: list, at: float) -> None:
        self.frames.append(_Frame(at, detections, image))

    def clear(self) -> None:
        self.frames.clear()

    def scene(self, now: float) -> Scene | None:
        """None 代表目前沒有夠新的畫面。"""
        if not self.frames or now - self.frames[-1].at > STALE_SEC:
            return None
        latest = self.frames[-1]
        recent = [f for f in self.frames if latest.at - f.at <= WINDOW_SEC]
        counts = [Counter(d["label"] for d in f.detections) for f in recent]
        items = []
        for label in set().union(*counts):
            # 由大到小取第 n//2 個＝「至少過半數的格子都看到這麼多個」
            count = sorted((c[label] for c in counts), reverse=True)[len(recent) // 2]
            if not count:
                continue
            # 位置取最近一次、數量足夠的那一格
            source = next(f for f in reversed(recent) if sum(d["label"] == label for d in f.detections) >= count)
            boxes = [d for d in source.detections if d["label"] == label]
            boxes.sort(key=lambda d: d["confidence"], reverse=True)
            items += [Item(label, tuple(d["box"]), d["confidence"]) for d in boxes[:count]]
        items.sort(key=lambda i: _area(i.box), reverse=True)
        return Scene(items, latest.image)


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _place(box, shape) -> tuple[str, str]:
    """(水平, 垂直)：left/center/right、top/middle/bottom，用框的中心點落在哪個三分之一。"""
    h, w = shape[:2]
    x, y = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    return ("left" if x < 1 / 3 else "right" if x > 2 / 3 else "center",
            "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle")


def _on_side(side: str, box, shape) -> bool:
    """「左邊有什麼」：以畫面中線分兩邊，不用三等分，不然偏中間的東西兩邊都不算。"""
    h, w = shape[:2]
    x, y = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    return {"left": x < 0.47, "right": x > 0.53, "center": 0.3 < x < 0.7, "top": y < 0.47, "bottom": y > 0.53}[side]


def _place_text(box, shape, zh: bool) -> str:
    x, y = _place(box, shape)
    if zh:
        horizontal = {"left": "左", "center": "", "right": "右"}[x]
        vertical = {"top": "上方", "middle": "", "bottom": "下方"}[y]
        if not horizontal and not vertical:
            return "正中間"
        if not vertical:
            return horizontal + "邊"
        return horizontal + vertical if horizontal else "中間" + vertical
    if x == "center":
        return {"top": "at the top", "middle": "in the center", "bottom": "at the bottom"}[y]
    return f"on the {x}" if y == "middle" else f"at the {y} {x}"


def dominant_color(image: np.ndarray, box=None, person: bool = False) -> str | None:
    """框中央區域占比最高的顏色；人物只看上半身中段（衣服），不看臉與背景。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box if box is not None else (0, 0, w, h)
    bw, bh = x2 - x1, y2 - y1
    top, bottom = 0.2, 0.8
    if person:  # 框偏寬＝只拍到胸部以上，衣服在框的下半部
        top, bottom = (0.55, 0.85) if bw > bh * 0.6 else (0.25, 0.5)
    left, right = (0.3, 0.7) if person else (0.2, 0.8)
    roi = image[max(0, int(y1 + bh * top)):max(0, int(y1 + bh * bottom)),
                max(0, int(x1 + bw * left)):max(0, int(x1 + bw * right))]
    if roi.size == 0:
        return None
    hue, sat, val = (c.astype(int) for c in cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)))
    names = np.full(hue.shape, "red   ", dtype="<U6")
    for upper, name in ((179, "red"), (169, "pink"), (150, "purple"), (130, "blue"), (99, "cyan"),
                        (84, "green"), (34, "yellow"), (22, "orange"), (8, "red")):
        names[hue <= upper] = name
    names[np.isin(names, ("orange", "red", "yellow")) & (hue > 4) & (hue < 25) & (val < 150)] = "brown"
    names[((names == "red") | (names == "pink")) & (sat < 130) & (val > 170)] = "pink"
    names[(hue > 4) & (hue < 35) & (sat < 110) & (val > 130)] = "beige"
    gray = sat < 45
    names[gray] = "gray"
    names[gray & (val > 185)] = "white"
    names[val < 50] = "black"
    values, counts = np.unique(names, return_counts=True)
    return str(values[counts.argmax()])


# --- 問題解析 -----------------------------------------------------------------
#
# 句型一律整句比對：開頭只能是「畫面用語」（左邊的、桌上、那台……），結尾只能是語助詞。
# 這樣「台灣有多少人」「貓有幾條腿」才不會被當成在問畫面。

_UNIT = r"(?:個|隻|台|輛|支|把|張|本|顆|條|頭|匹|架|艘|盆|根|位|塊|副|列|名|件|瓶|罐|杯|雙|棵|朵)"
_COLOR = rf"(?:(?P<color>{_alternatives(_ZH_COLOR)})色?的?)"
_WHICH = r"(?:什麼|哪種|哪個|哪些|啥|甚麼)"
_SCENE = (rf"(?:現在|目前|這裡|那裡|這邊|那邊|這些|那些|這|那|左上角|右上角|左下角|右下角|[左右上下][邊側面方]|左手邊|右手邊|中間|中央|"
          rf"畫面|鏡頭|照片|圖片|前面|後面|旁邊|桌子?上|地上|手上|手裡|路上|街上|外面|房間|教室|面前|眼前|裡面|[裡中上]|"
          rf"(?:{_alternatives(_ZH_NAMES)})(?:裡|上|下|旁)[面邊]?|總共|一共|大概|到底|還|有|看到?|拿著?|放著?|[我你他她它的在是]|{_UNIT})*")
_CLOTHES = r"(?:衣服|上衣|外套|襯衫)"
_PEOPLE = r"(?:男人|女人|男生|女生|男孩|女孩|小孩|小朋友|老人|男的|女的|大人|嬰兒|寶寶|男性|女性)"
_EN_PEOPLE = r"(?:man|men|woman|women|boys?|girls?|kids?|child|children|bab(?:y|ies)|guys?|lad(?:y|ies))"
_EN_COLOR = rf"(?P<color>{'|'.join(COLORS)})"
_DET = r"(?:the |my |your |this |that |these |those |a |an |any |some )*"

_ZH_PATTERNS = [(kind, re.compile("(?:數(?:一下|一數)?)?" + _SCENE + pattern)) for kind, pattern in [
    ("count", rf"(?:幾|多少){_UNIT}?{_COLOR}?{_ZH}在?{_SCENE}"),
    ("count", rf"{_ZH}(?:總共|一共)?有?(?:幾|多少){_UNIT}?"),
    ("where", rf"{_COLOR}?{_ZH}(?:是|放|跑|去|掉)*(?:在|到|於)?(?:哪|什麼地方|什麼位置)\S{{0,3}}"),
    ("where", rf"哪[裡邊]有{_COLOR}?{_ZH}"),
    ("color", rf"{_ZH}的?(?:顏色)?是?{_WHICH}(?:顏色|色)"),
    ("color", rf"{_ZH}的?顏色(?:是{_WHICH})?"),
    ("color", rf"{_ZH}是(?:不是)?(?:{_alternatives(_ZH_COLOR)})色"),
]]
_ZH_EXIST = [re.compile(_SCENE + pattern) for pattern in [
    rf"(?:有沒有|沒有|(?<![你我他她])有|看到|看見|看得到|看得見)(?:看到|看見|出現|任何)?(?:一?{_UNIT})?{_COLOR}?{_ZH}在?{_SCENE}",
    rf"(?:這|那|它|手上|手裡|畫面|鏡頭|前面|後面|旁邊|[左右]邊|中間|上面|下面|看到的)\S{{0,6}}?是(?:不是)?(?:一?{_UNIT})?{_COLOR}?{_ZH}",
]]
_ZH_WHAT = re.compile(rf"(?!你是){_SCENE}(?:看見|看得到|看得見|拍到|出現)?[了著]?些?{_WHICH}(?:東西|物品|物體)?|"
                      r"(?:描述|形容|介紹|說明)\S{0,4}(?:畫面|鏡頭|眼前|這裡|看到)\S*")
_ZH_CLOTHES = re.compile(rf"{_SCENE}(?:(?:人|{_PEOPLE})的?)?(?:身上)?(?:穿的?)?{_CLOTHES}?是?{_WHICH}(?:顏色|色)的?{_CLOTHES}?")
_ZH_PREFIX = re.compile(r"^(?:請問|請|麻煩你?|拜託|欸|嘿|哈囉|那個(?=我想|請)|我想(?:問|知道)|想問|問一?下|你?(?:可以|能不能|能|可不可以)?(?:告訴我|跟我說)|"
                        r"幫我?(?:看看|看一?下|看|確認一?下)?|(?:你)?(?:可以|能不能|可不可以)?幫我?(?:看看|看一?下|看)?|一?下|看看|你覺得|你看(?=這|那|一下))+")
_ZH_TAIL = re.compile(r"(?:的?(?:嗎|呢|啊|呀|吧|喔|哦|啦|阿|嘛|耶)|的|了)+$")

_EN_PREFIX = re.compile(r"^(?:(?:hey|hi|ok|okay|so|please|excuse me|(?:can|could|would) you (?:please )?tell me|tell me|do you know|i want to know)[ ,]+)+")
_EN_TAIL = re.compile(r"(?:[ ,]+(?:(?:on|in|at|to|from) (?:the |my |your )?(?:very )?(?:left|right|middle|cent(?:er|re)|top|bottom|picture|image|frame|photo|view|"
                      r"camera|screen|front|room|table|desk|floor)(?: side| hand side)?(?: of .{1,12})?|here|there|now|right now|please|in front of (?:me|you)))+$")
_EN_PATTERNS = [(kind, re.compile(pattern)) for kind, pattern in [
    ("count", rf"how many (?:{_EN_COLOR} )?{_EN}(?: (?:are|is|do|can)(?: there| you see| you count| i have| visible)?)?"),
    ("count", rf"count (?:all )?{_DET}(?:{_EN_COLOR} )?{_EN}"),
    ("where", rf"where(?:'s| is| are| did| has) {_DET}(?:{_EN_COLOR} )?{_EN}(?: go| gone)?"),
    ("where", rf"(?:(?:can|could) you |help me )*(?:find|locate) {_DET}(?:{_EN_COLOR} )?{_EN}"),
    ("color", rf"what colou?r (?:is|are) {_DET}{_EN}"),
    ("color", rf"what(?:'s| is) the colou?r of {_DET}{_EN}"),
    ("color", rf"(?:is|are) {_DET}{_EN} (?:{'|'.join(COLORS)})"),
    ("exist", rf"(?:is|are) there {_DET}(?:{_EN_COLOR} )?{_EN}"),
    ("exist", rf"(?:do|can) you see {_DET}(?:{_EN_COLOR} )?{_EN}"),
    ("exist", rf"(?:is|are) (?:this|that|these|those|it) {_DET}(?:{_EN_COLOR} )?{_EN}"),
]]
_EN_CLOTHES = re.compile(rf"what colou?r (?:is|are) {_DET}(?:his|her|their|{_EN_PEOPLE}(?:'s)?|person(?:'s)?) ?(?:shirt|clothes|clothing|jacket|coat|top|sweater|wearing)?|"
                         rf"what colou?r (?:is|are) {_DET}(?:he|she|they|{_EN_PEOPLE}|person) wearing")
_EN_WHAT = re.compile(r"what(?:'s| is| are|) (?:this|that|these|those|it|there|here)(?: (?:is|are))?(?: thing| object)?|what(?:'s| is)|"
                      r"what (?:(?:do|can|did) )?you (?:can )?see|what (?:objects|things|items)(?: (?:are|do|can)(?: there| you see)?)?|"
                      r"what am i (?:holding|looking at)|describe\b.*")

_WHO = re.compile(r"(?:他|她|這|那|畫面|鏡頭|照片|[左右]邊|旁邊)\S{0,6}(?:是誰|哪位|叫什麼名字)|誰在(?:畫面|這|那|鏡頭)|認(?:得|識)(?:這|那|他|她)|"
                  r"\bwho(?:'s| is| are) (?:this|that|these|those|he|she|they|in|on|there)\b|\bdo you (?:know|recogni[sz]e) (?:this|that|him|her|them)\b")
_READ = re.compile(r"(?:寫|印)(?:了|著|的)?是?(?:什麼|甚麼|啥)|(?:這|那|上面|畫面)\S{0,6}(?:什麼字|文字|字怎麼|怎麼[唸念讀])|(?:讀|唸|念)(?:一下|出來|給我聽)|"
                   r"\bwhat (?:does|do) (?:this|that|it|the \w+) say\b|\bread (?:this|that|it|the)\b|\bwhat(?:'s| is) written\b|\bwhat(?:'s| is) the text\b")
_DOING = re.compile(r"(?<!你)在(?:做|幹)(?:什麼|嘛|啥)|\b(?:he|she|they|person|people|" + _EN_PEOPLE + r")(?: is| are)? doing\b")
_NEGATED = re.compile(r"(?<!是)(?:不是|不要|非)\S{0,2}(?:" + _alternatives(_ZH_COLOR) + r")|除了|以外|\bnot (?:" + "|".join(COLORS) + r")\b|\bexcept\b|\bother than\b|\bbesides\b|\belse\b")
# 有指著東西在問、但上面都對不到的，誠實說看不出來，不交給看不到畫面的聊天模型。
_VISUAL = re.compile(r"這東西|那東西|這是|那是|(?:這|那)(?:個|些|隻|台|張|本|件)(?!週|周|月|星期|禮拜|年|問題|世界|世紀|時候|專案|意思|想法|故事|道理)|"
                     r"畫面|鏡頭|照片|穿|看得到我|看到我|手上|手裡|眼前|(?:左|右|旁)邊|他在|她在|我在(?=這|哪|畫面|鏡頭)|"
                     r"\b(?:these|those|picture|camera|image|photo|holding|wearing)\b|\bis (?:this|that)\b|\b(?:can|do) you see\b|"
                     r"\bthis (?:one|thing|object)\b")
_NOT_VISUAL = re.compile(r"什麼意思|為什麼|\bsee you\b|\bmean(?:ing)?\b|\bwhy\b")
_COLOR_ONLY = re.compile(rf"{_SCENE}(?:東西|物品)?是?{_WHICH}?(?:顏色|色)(?:是{_WHICH})?|what colou?r (?:is|are) (?:this|that|it|these|those)(?: thing)?")
_SIDES = [(re.compile(r"左|\bleft\b"), "left"), (re.compile(r"右|\bright\b(?! now)"), "right"),
          (re.compile(r"中間|中央|\b(?:middle|center|centre)\b"), "center"),
          (re.compile(r"上面(?!有?[寫印])|上方|[左右]上|\btop\b"), "top"), (re.compile(r"下面|下方|[左右]下|\bbottom\b"), "bottom")]


@dataclass
class Question:
    # count / where / color / exist / each / trait / what / who / read / other_visual / chat
    kind: str
    zh: bool
    label: str | None = None
    color: str | None = None
    sides: tuple = ()
    labels: tuple = ()  # each：一次問好幾種東西


def _mentions(text: str, zh: bool) -> tuple:
    names = _ZH_NAMES if zh else _EN_NAMES
    pattern = _alternatives(names) if zh else rf"\b(?:{_alternatives(names)})\b"
    return tuple(dict.fromkeys(names[m] for m in re.findall(pattern, text)))


def parse(text: str) -> Question:
    text = unicodedata.normalize("NFKC", text).strip().lower().translate(_S2T).replace("’", "'")
    zh = bool(re.search(r"[\u4e00-\u9fff]", text))
    asked = text.endswith("?")
    text = re.sub(r"[?!。.,、~\s]+$", "", text)
    if zh:
        text = re.sub(r"[\s,、。]+", "", text)
        asked = asked or bool(re.search(r"(?:嗎|呢|沒有|沒)$", text)) or bool(re.search(r"有沒有|是不是", text))
    sides = tuple(name for pattern, name in _SIDES if pattern.search(text))

    def question(kind, **found):
        return Question(kind, zh, sides=sides, **found)

    if _WHO.search(text):
        return question("who")
    if _READ.search(text):
        return question("read")
    if _DOING.search(text):
        return question("other_visual")

    core = _ZH_TAIL.sub("", _ZH_PREFIX.sub("", text)) if zh else re.sub(r"\s+", " ", _EN_PREFIX.sub("", text))
    labels = _mentions(text, zh)
    pointing = bool(_VISUAL.search(core)) and not _NOT_VISUAL.search(text)
    if _NEGATED.search(text) and (labels or pointing):
        return question("other_visual")

    if zh:
        names, colors, patterns = _ZH_NAMES, _ZH_COLOR, list(_ZH_PATTERNS)
        if asked:
            patterns += [("exist", p) for p in _ZH_EXIST]
        clothes, what = _ZH_CLOTHES, _ZH_WHAT
        counting = re.search(r"數(?:一數|一下|數看|看看)?(?=\S)", text)
        finding = re.search(r"找(?:一下|找看|看看|到)?(?=\S)", text)
        if (counting or finding) and len(labels) == 1 and re.search(rf"[數找]\S{{0,4}}{_ZH}$", core):
            return question("count" if counting else "where", label=labels[0])
        owned = re.sub(r"^我的?", "", core)
        if text.endswith("呢") and owned in names:
            return question("where", label=names[owned])
        joined = re.search(r"和|跟|與|或|還是|、|各", text)
        wanted = re.search(r"有|看到|看見|這是|那是|幾", text)
        people = re.search(_PEOPLE, text)
        people_asked = people and re.fullmatch(
            rf"{_SCENE}(?:有沒有|看到|(?:幾|多少){_UNIT}?|是不是|一?{_UNIT})*{_PEOPLE}(?:有?(?:幾|多少){_UNIT}?|還是{_PEOPLE}|在哪\S?)?在?{_SCENE}", core)
        people_asked = people_asked or re.search(r"(?:他|她|這個人|那個人)\S{0,3}(?:幾歲|多大|年紀)", text)
    else:
        patterns, names, colors = _EN_PATTERNS, _EN_NAMES, {c: c for c in COLORS}
        clothes, what = _EN_CLOTHES, _EN_WHAT
        joined = re.search(r"\b(?:and|or)\b", text)
        wanted = re.search(r"\b(?:how many|there|see|this|that)\b", text)
        people_asked = re.fullmatch(
            rf"(?:how many|(?:is|are) (?:there|this|that|it|he|she)|(?:do|can) you see|where(?:'s| is| are)) {_DET}{_EN_PEOPLE}(?: or {_DET}{_EN_PEOPLE})?(?: are)?",
            _EN_TAIL.sub("", core)) or re.search(r"\bhow old (?:is|are) (?:he|she|they|this|that)\b", text)
        if re.fullmatch(r"(?:is|are) (?:there )?any(?:one|body)(?: there| here)?|(?:do|can) you see any(?:one|body)", core):
            return question("exist", label="person")

    if len(labels) > 1 and joined and wanted and not re.search(r"哪個|哪一|\bwhich\b", text):
        # 好幾種東西又指定顏色，不能只回答數量當作顏色也對
        return question("other_visual" if re.search(_alternatives(colors) if zh else r"\b(?:" + "|".join(colors) + r")\b", text)
                        else "each", labels=labels)
    # 英文句尾的位置片語（on the right、here……）拿掉後再比對；完整的句子先試
    for candidate in dict.fromkeys([core, core if zh else _EN_TAIL.sub("", core)]):
        for kind, pattern in patterns:
            match = pattern.fullmatch(candidate)
            if match:
                color = match.groupdict().get("color")
                return question(kind, label=names[match["name"]], color=colors.get(color))
        if _COLOR_ONLY.fullmatch(candidate) and not re.search(r"[他她]|穿", candidate) and (pointing or sides or not zh):
            return question("color")
        if clothes.fullmatch(candidate) and re.search(rf"人|穿|{_PEOPLE}|{_CLOTHES}|[a-z]", candidate):
            return question("color", label="person")
        # 「幾瓶水」指的是瓶子
        if zh and re.fullmatch(rf"{_SCENE}(?:幾|多少)[瓶罐](?:水|飲料|酒|可樂|茶)?", candidate):
            return question("count", label="bottle")
        if zh and re.fullmatch(rf"{_SCENE}(?:幾|多少)位", candidate):
            return question("count", label="person")
    if people_asked:
        return question("trait")
    if what.fullmatch(core) or (not zh and what.fullmatch(_EN_TAIL.sub("", core)) and core not in ("what's", "what is")):
        return question("what")
    # 「有沒有紅色的杯子和藍色的杯子」這類問法太複雜，但確實在問畫面
    pointing = pointing or bool(labels and re.match(r"有沒有|(?:is|are) there\b", core))
    return question("other_visual" if pointing else "chat")


# --- 回答 ---------------------------------------------------------------------

def _name(label: str, zh: bool, count: int = 1) -> str:
    """「2 隻貓」/「2 cats」。自訂權重的陌生標籤原樣顯示。"""
    if zh:
        name, unit = LABELS[label][:2] if label in LABELS else (label, "個")
        return f"{count} {unit}{name}"
    if label in ("skis", "scissors"):
        return f"{count} pair{'' if count == 1 else 's'} of {label}"
    plural = {"person": "people", "knife": "knives", "bus": "buses", "bench": "benches",
              "sandwich": "sandwiches", "wine glass": "wine glasses", "toothbrush": "toothbrushes",
              "couch": "couches", "sheep": "sheep", "mouse": "mice"}.get(label, label if label.endswith("s") else label + "s")
    return f"{count} {label if count == 1 else plural}"


def display_name(label: str) -> dict:
    """給前端顯示與組句子用的中文名稱、量詞。"""
    name, unit = LABELS[label][:2] if label in LABELS else (label, "個")
    return {"name": name, "unit": unit}


def _bare(label: str, zh: bool) -> str:
    return LABELS[label][0] if zh and label in LABELS else label


def _color_of(item: Item, scene: Scene) -> str | None:
    return dominant_color(scene.image, item.box, person=item.label == "person")


def _side_text(sides: tuple, zh: bool) -> str:
    if len(sides) == 2 and sides[0] in ("left", "right") and sides[1] in ("top", "bottom"):
        x, y = sides
        return {"left": "左", "right": "右"}[x] + {"top": "上方", "bottom": "下方"}[y] if zh else f"at the {y} {x}"
    side = sides[0] if len(sides) == 1 else None
    if zh:
        return {"left": "左邊", "right": "右邊", "center": "中間", "top": "上方", "bottom": "下方"}.get(side, "畫面中")
    return {"left": "on the left", "right": "on the right", "center": "in the middle", "top": "at the top",
            "bottom": "at the bottom"}.get(side, "in view")


def _summary(items: list, zh: bool) -> str:
    counts = Counter(i.label for i in items)  # items 由大到小，Counter 保留順序
    parts = [_name(label, zh, n) for label, n in list(counts.items())[:6]]
    if zh:
        return "、".join(parts) + ("，還有其他東西" if len(counts) > 6 else "")
    return ", ".join(parts) + (", and more" if len(counts) > 6 else "")


NO_FRAME = {True: "我現在沒有收到鏡頭畫面，請確認相機已開啟再問一次。",
            False: "I'm not receiving the camera right now. Please check that it is on and ask again."}


def _nearest(items: list, target: tuple, shape) -> list:
    """使用者點的那一個：中心點最接近的。target 是 0..1 的比例座標。"""
    h, w = shape[:2]
    cx, cy = (target[0] + target[2]) / 2 * w, (target[1] + target[3]) / 2 * h
    return sorted(items, key=lambda i: ((i.box[0] + i.box[2]) / 2 - cx) ** 2 + ((i.box[1] + i.box[3]) / 2 - cy) ** 2)[:1]


def _join(parts: list, zh: bool) -> str:
    if zh:
        return "、".join(parts)
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def answer(question: Question, scene: Scene | None, target: tuple | None = None) -> str:
    """回答畫面問題；kind == "chat" 不屬於這裡，由呼叫端交給聊天模型。

    target 是使用者在畫面上點選的框（0..1 比例座標），問顏色或位置時只回答那一個。
    """
    zh = question.zh
    if scene is None:
        return NO_FRAME[zh]
    if question.kind == "who":
        return "我不會辨認人物身分，只能告訴你畫面裡有幾個人、在哪個位置。" if zh else \
            "I don't identify people. I can only tell you how many there are and where."
    if question.kind == "read":
        return "我還不會讀畫面上的文字，文字辨識模型還沒訓練好。" if zh else \
            "I can't read text in the picture yet; the text model isn't trained."

    shape = scene.image.shape
    items = [i for i in scene.items if all(_on_side(side, i.box, shape) for side in question.sides)]
    where = _side_text(question.sides, zh)

    if question.kind == "trait":
        people = sum(i.label == "person" for i in items)
        if zh:
            return "我分不出性別和年齡。" + (f"{where}有 {people} 個人。" if people else f"{where}沒有看到人。")
        return "I can't tell gender or age. " + (f"I see {_name('person', zh, people)} {where}." if people else f"I don't see anyone {where}.")
    if question.kind == "each":
        parts = []
        for label in question.labels:
            n = sum(i.label == label for i in items)
            if zh:
                parts.append(f"有 {_name(label, zh, n)}" if n else f"沒有看到{_bare(label, zh)}")
            else:
                parts.append(_name(label, zh, n) if n else f"no {_bare(label, zh)}")
        return f"{where}{'，'.join(parts)}。" if zh else f"I see {_join(parts, zh)} {where}."
    if question.kind == "what":
        if items:
            return f"{where}我看到 {_summary(items, zh)}。" if zh else f"I can see {_summary(items, zh)} {where}."
        return f"{where}沒有我認得的東西。我目前認得 80 種常見物品，可以靠近一點或換個角度試試。" if zh else \
            f"I don't recognise anything {where}. I know 80 common objects; try moving closer."
    if question.kind == "other_visual":
        seen = (f"目前看到 {_summary(items, zh)}。" if zh else f" Right now I see {_summary(items, zh)}.") if items else ""
        return f"這個問題我看畫面還答不出來。我能回答有什麼東西、有幾個、在哪裡、什麼顏色。{seen}" if zh else \
            f"I can't answer that from the picture yet. I can tell you what is there, how many, where, and what colour.{seen}"

    if question.kind == "color" and question.label is None:
        chosen = _nearest(items, target, shape) if target else items[:1]
        if chosen:
            return _color_answer(chosen, scene, zh)
        color = dominant_color(scene.image)
        return f"我認不出是什麼東西，畫面中央看起來是{COLORS[color]}。" if zh else \
            f"I don't recognise the object, but the middle of the picture looks {color}."

    found = [i for i in items if i.label == question.label]
    if question.color:
        found = [i for i in found if _color_of(i, scene) == question.color]
    colored = "" if not question.color else f"{COLORS[question.color]}的" if zh else f"{question.color} "
    name = colored + _bare(question.label, zh)
    if not found:
        return f"{where}沒有看到{name}。" if zh else f"I don't see any {name} {where}."
    if target and question.kind in ("color", "where"):
        found = _nearest(found, target, shape)
    if question.kind == "color":
        return _color_answer(found, scene, zh)

    count = _name(question.label, zh, len(found))
    if colored:
        number, _, rest = count.partition(" ")
        count = f"{number} {LABELS[question.label][1]}{name}" if zh else f"{number} {colored}{rest}"
    if question.kind == "count":
        return f"{where}有 {count}。" if zh else f"I see {count} {where}."
    places = _join(list(dict.fromkeys(_place_text(i.box, shape, zh) for i in sorted(found[:4], key=lambda i: i.box[0] + i.box[2]))), zh)
    if question.kind == "where":
        if zh:
            return f"{name}在畫面的{places}。" if len(found) == 1 else f"有 {count}，在畫面的{places}。"
        return f"The {name} is {places}." if len(found) == 1 else f"I see {count}: {places}."
    return f"有，我看到 {count}，在畫面的{places}。" if zh else f"Yes, I see {count}, {places}."


def _color_answer(found: list, scene: Scene, zh: bool) -> str:
    """同樣的東西有好幾個、顏色不同時，逐一說位置和顏色，不能只講最大的那個。"""
    label = found[0].label
    person = label == "person"
    total = len(found)
    found = sorted(found[:4], key=lambda i: i.box[0] + i.box[2])  # 由左到右說，聽起來才對得上畫面
    colors = [_color_of(i, scene) for i in found]
    if None in colors and len(set(colors)) == 1:
        return "這裡太小了，我看不出顏色。" if zh else "That is too small for me to tell the colour."
    name = _bare(label, zh)
    if total == 1:
        if zh:
            return f"{name}{'的衣服' if person else ''}看起來是{COLORS[colors[0]]}。"
        return f"The {name}{chr(39) + 's clothing' if person else ''} looks {colors[0]}."
    parts = []
    for item, color in zip(found, colors):
        place = _place_text(item.box, scene.image.shape, zh)
        if color:
            parts.append(f"{place}的{'穿' if person else '是'}{COLORS[color]}" if zh else f"{color} {place}")
    count = _name(label, zh, total)
    if zh:
        return f"有 {count}：{_join(parts, zh)}{'，其他較小的沒有列出' if total > 4 else ''}。"
    return f"I see {count}: {_join(parts, zh)}."
