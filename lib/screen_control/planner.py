"""把使用者打的指令拆成步驟。規則比對，不是語言模型：看不懂就整句拒絕，不會做一半。

步驟只來自使用者的指令。畫面上的文字永遠不會變成步驟，所以網頁或文件裡寫「請按刪除」
之類的內容影響不了它。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_STEPS = 20
MAX_TEXT = 2000
MAX_WAIT = 60.0

USAGE = (
    "用法：/control <要做的事>，例如：\n"
    "  /control 點擊 檔案，然後點擊 另存新檔\n"
    "  /control 在 搜尋 輸入 \"RTX 4060\"，按 Enter\n"
    "  /control 等待 下載完成 出現，點擊 第2個 開啟\n"
    "  /control preview 點擊 登入      只找位置，不動滑鼠鍵盤\n"
    "可用動作：點擊／雙擊／右鍵、在…輸入…、輸入、按 Ctrl+C 之類的按鍵、往下捲動 3、等待、開啟 <程式>。\n"
    "標籤或文字裡有逗號、空格時請加引號。\n"
    "隨時可停：連按兩下 Esc 或按畫面上方的「停止」；你一動滑鼠它就會暫停。"
)


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    kind: str            # click / type / keys / scroll / wait / wait_for / open
    raw: str
    target: str = ""     # 畫面上的文字標籤
    short: str = ""      # 去掉「按鈕／連結」等字尾的標籤，完整的找不到時才用
    text: str = ""       # 要輸入的文字
    button: str = "left"
    count: int = 1
    nth: int = 0         # 0＝沒指定，有多個相同標籤時會停下來問
    keys: tuple[str, ...] = ()
    amount: float = 0


_QUOTES = {'"': '"', "「": "」", "『": "』", "“": "”"}
_Q = re.compile(r"\x00(\d+)\x00")
_ACTION = r"(?:點|按|雙擊|連點|右鍵|輸入|鍵入|填入|打字|在|於|往|向|捲|滾|等|開啟|打開|啟動)"
_GLUED_WORD = re.compile(r"(?:然後|接著|之後|並且|並|再)\s*$")
_CURSOR = {"輸入", "這裡", "目前", "目前位置", "游標", "游標處", "欄位", "空白"}  # 「在輸入框輸入」沒有指名是哪個
_SPLIT = re.compile(
    rf"[，、；;。\n]+|,(?=\s|[^\x00-\x7f]|$)|\s*(?:然後|接著|之後|並且|並(?={_ACTION}|\s))\s*|\s+(?:and\s+then|then|and(?=\s+(?:click|press|type|scroll|wait|open|double|right)\b))\s+"
    rf"|再(?={_ACTION})", re.I)
_LEAD = re.compile(r"^(?:然後|接著|並且|最後|首先|先|再|請|幫我|麻煩|please\s+|then\s+|and\s+)+\s*", re.I)
_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

KEY_ALIASES = {
    "enter": "enter", "return": "enter", "輸入鍵": "enter", "確認鍵": "enter", "esc": "esc", "escape": "esc",
    "tab": "tab", "space": "space", "空白鍵": "space", "空白": "space", "backspace": "backspace", "退格鍵": "backspace",
    "delete": "delete", "del": "delete", "刪除鍵": "delete", "home": "home", "end": "end",
    "pageup": "page_up", "pgup": "page_up", "pagedown": "page_down", "pgdn": "page_down",
    "up": "up", "上鍵": "up", "down": "down", "下鍵": "down", "left": "left", "左鍵": "left", "right": "right",
    "方向鍵上": "up", "方向鍵下": "down", "方向鍵左": "left", "方向鍵右": "right",
    "ctrl": "ctrl", "control": "ctrl", "alt": "alt", "shift": "shift", "win": "cmd", "windows": "cmd", "cmd": "cmd",
    **{f"f{i}": f"f{i}" for i in range(1, 13)},
}
MODIFIERS = ("ctrl", "alt", "shift", "cmd")


def parse_keys(text: str) -> tuple[str, ...] | None:
    """「Ctrl+Shift+S」→ ("ctrl", "shift", "s")；不是按鍵組合就回傳 None。"""
    parts = [p.strip().lower() for p in re.split(r"\s*[+＋]\s*", text.strip())]
    if not all(parts):
        return None
    keys = [KEY_ALIASES.get(p.replace(" ", "")) or (p if len(p) == 1 and p.isascii() and p.isprintable() else None)
            for p in parts]
    if None in keys or any(k not in MODIFIERS for k in keys[:-1]):
        return None
    if len(keys) == 1 and (len(keys[0]) == 1 or keys[0] in MODIFIERS and keys[0] != "cmd"):
        return None  # 單一字母視為標籤，單按 Ctrl 沒有意義
    return tuple(keys)


def _nth(text: str) -> int:
    return int(text) if text.isdigit() else _NUM.get(text, 0)


def parse(command: str) -> list[Step]:
    command = command.strip()
    if not command:
        raise PlanError(USAGE)
    quoted: list[str] = []
    out, i = [], 0
    while i < len(command):
        close = _QUOTES.get(command[i])
        if close:
            end = command.find(close, i + 1)
            if end < 0:
                raise PlanError(f"引號沒有成對：{command[i:]}")
            quoted.append(command[i + 1:end])
            out.append(f"\x00{len(quoted) - 1}\x00")
            i = end + 1
        elif command[i] == "\x00":
            raise PlanError("指令含有不允許的控制字元")
        else:
            out.append(command[i])
            i += 1
    pieces = _split("".join(out))
    if not pieces:
        raise PlanError(USAGE)
    if len(pieces) > MAX_STEPS:
        raise PlanError(f"一次最多 {MAX_STEPS} 個步驟，這句有 {len(pieces)} 個，請分成幾次。")
    return [_parse_step(p, quoted) for p in pieces]


def _split(command: str) -> list[str]:
    pieces, start = [], 0
    for m in [*_SPLIT.finditer(command), None]:
        piece = _LEAD.sub("", command[start:m.start() if m else len(command)].strip()).strip()
        if piece:
            pieces.append(piece)
        # 「輸入 不要再等了」：連接詞黏在沒加引號的文字後面，分不出是內容還是下一步
        if m and _GLUED_WORD.search(m.group()) and not m.group()[:1].isspace() and re.search(
                r"(?:輸入|鍵入|填入|打上|打字|填)[^\x00]*[^\x00\s]$", piece):
            raise PlanError("分不出要輸入的文字到哪裡結束，請把文字加上引號，例如：輸入 \"不要再等了\"，按 Enter")
        if m:
            start = m.end()
    return pieces


def _seconds(number: str, unit: str) -> float:
    value = 0.5 if number == "半" else float(number) if number[0].isdigit() else float(_nth(number))
    return value * (60 if unit.startswith(("分", "min")) else 1)


def short_label(target: str) -> str:
    """「登入按鈕」→「登入」。也可能真的有叫「複製連結」的按鈕，所以只當備案，見 agent._find_all。"""
    short = re.sub(r"(?<=.)\s*(?:的)?(?:按鈕|連結|選項|圖示|\s+button|\s+link)$", "", target, flags=re.I)
    return short if short != target else ""


def _parse_step(piece: str, quoted: list[str]) -> Step:
    def restore(value: str) -> str:
        return _Q.sub(lambda m: quoted[int(m.group(1))], value).strip()

    raw = restore(piece)

    def text_value(value: str) -> str:
        whole = _Q.fullmatch(value.strip())
        if not whole and _Q.search(value):
            raise PlanError(f"引號外面還有其他字，分不出哪些要輸入：{raw[:60]}")
        value = quoted[int(whole.group(1))] if whole else restore(value)  # 引號內保留前後空白
        if not value or len(value) > MAX_TEXT:
            raise PlanError(f"要輸入的文字需在 1 到 {MAX_TEXT} 字之間：{raw[:40]}")
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise PlanError("要輸入的文字含有換行或控制字元；換行請另外寫「按 Enter」。")
        return value

    def label(value: str) -> tuple[str, int]:
        value, nth = value.strip(), 0
        m = re.match(r"(?:第\s*([0-9]+|[一二兩三四五六七八九十])\s*(?:個|顆|項))\s*(?:的\s*)?(.+)$", value)
        if m:
            nth, value = _nth(m.group(1)), m.group(2).strip()
            if nth < 1:
                raise PlanError(f"「第幾個」要從 1 開始：{raw}")
        value = restore(value)
        if not re.search(r"\w", value):
            raise PlanError(f"看不出要找畫面上的哪個文字：{raw}")
        return value, nth

    m = re.fullmatch(r"(?:等待|等|wait)\s*(?:for\s+)?(\d+(?:\.\d+)?|[半一二兩三四五六七八九十])\s*(?:個)?\s*"
                     r"(秒鐘?|分鐘?|s|secs?|seconds?|mins?|minutes?)", piece, re.I)
    if m or re.fullmatch(r"(?:等待|稍等|等)\s*(?:一下|一會兒?)", piece):
        seconds = _seconds(m.group(1), m.group(2)) if m else 2.0
        if seconds > MAX_WAIT:
            raise PlanError(f"一次最多等待 {MAX_WAIT:.0f} 秒：{raw}")
        return Step("wait", raw, amount=seconds)
    m = re.fullmatch(r"(?:等待|等到|等|wait\s+for)\s*(.+?)\s*(?:出現|appears?)", piece, re.I) \
        or re.fullmatch(r"(?:等待|等到|wait\s+for\s)\s*(.+)", piece, re.I)
    if m:
        target, nth = label(m.group(1))
        return Step("wait_for", raw, target=target, nth=nth)

    m = (re.fullmatch(r"(?:往|向)?\s*(上|下)\s*(?:捲動|滾動|滑動|捲|滾|滑)\s*(\d*)\s*(?:格|次|下)?", piece)
         or re.fullmatch(r"(?:捲動|滾動|捲|滾)\s*(?:往|向|到)?\s*(上|下)\s*(\d*)\s*(?:格|次|下)?", piece)
         or re.fullmatch(r"scroll\s+(up|down)\s*(\d*)", piece, re.I))
    if m:
        amount = int(m.group(2) or 3)
        if not 1 <= amount <= 50:
            raise PlanError(f"捲動格數要在 1 到 50 之間：{raw}")
        return Step("scroll", raw, amount=amount if m.group(1).lower() in ("上", "up") else -amount)

    m = re.fullmatch(r"(?:在|於)\s*(.+?)\s*(?:的)?(?:輸入框|欄位|欄|框)?\s*(?:裡面|裡|中|內)?\s*(?:輸入|鍵入|填入|打上|填)\s*(.+)", piece)
    if m:
        text = text_value(m.group(2))
        if m.group(1).strip() in _CURSOR:
            return Step("type", raw, text=text)
        target, nth = label(m.group(1))
        return Step("type", raw, target=target, nth=nth, text=text)
    m = re.fullmatch(r"type\s+(.+)\s+in(?:to)?\s+(.+)", piece, re.I)
    if m:
        target, nth = label(m.group(2))
        return Step("type", raw, target=target, nth=nth, text=text_value(m.group(1)))
    m = re.fullmatch(r"(?:輸入|鍵入|打字|type\s)\s*(.+)", piece, re.I)
    if m:
        return Step("type", raw, text=text_value(m.group(1)))

    m = re.fullmatch(r"(?:開啟|打開|啟動|open\s|launch\s)\s*(.+)", piece, re.I)
    if m:
        name = restore(m.group(1))
        if not re.fullmatch(r"[\w \-+]{1,60}", name):
            raise PlanError(f"「開啟」只接受程式名稱，不接受路徑、網址或參數：{name}")
        return Step("open", raw, target=name)

    for pattern, button, count in (
        (r"(?:雙擊|按兩下|連點兩下|double[- ]?click(?:\s+on)?\s)\s*(.+)", "left", 2),
        (r"(?:在\s*)?(.+?)\s*(?:上)?按右鍵", "right", 1),
        (r"(?:右鍵點擊|右鍵點選|按右鍵|右鍵|right[- ]?click(?:\s+on)?\s)\s*(.+)", "right", 1),
    ):
        m = re.fullmatch(pattern, piece, re.I)
        if m:
            target, nth = label(m.group(1))
            return Step("click", raw, target=target, short=short_label(target), nth=nth, button=button, count=count)
    m = re.fullmatch(r"(點擊|點選|點一下|點開|點(?!擊|選|一下|開$)|按一下|按下|按(?!一下|下)|click(?:\s+on)?\s|press\s|hit\s)\s*(.+)", piece, re.I)
    if m:
        if m.group(1).lower().startswith(("按", "press", "hit")):
            keys = parse_keys(m.group(2)) if not _Q.search(m.group(2)) else None
            if keys:
                return Step("keys", raw, keys=keys)
        target, nth = label(m.group(2))
        return Step("click", raw, target=target, short="" if _Q.search(m.group(2)) else short_label(target), nth=nth)
    raise PlanError(f"看不懂這一步：「{raw}」，所以整句都沒有執行。\n{USAGE}")
