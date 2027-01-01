"""Live data lookups for sinco — weather + stock + web search (+ single-page
fetch) + calculus + math word problems + logic reasoning + image + video.

The weather/stock/search lookups call plain data APIs (wttr.in for weather,
TWSE's public MIS quote API for the TAIEX index, DuckDuckGo's Instant Answer
API for search) — not another AI model — so they stay inside Rule 06: sinco's
own routing logic in route_reply() decides *when* to call them and formats
the final reply itself; no external service does the "thinking". None of
these APIs need a key.

The calculus routing (quiz / reveal-last / free-form solve) is the same
idea applied to calculus_generator.py/calculus_solver.py instead of a web
API — real sympy computation, not a model, decided and formatted by
route_reply() itself. See those two modules' docstrings for why that's
inside Rule 06's boundary and how the actual math works.

Math word problems (word_problem_generator.py) and logic reasoning
(logic_reasoning_generator.py) reuse the exact same "出題 -> 解題" quiz
shape and the same _last_quiz_problem reveal state as calculus, just with
plain Python arithmetic / rule evaluation instead of sympy as the "always
correct" backend — see those two modules' docstrings for why sinco's chat
models were deliberately NOT trained on these as Q&A pairs (CLAUDE.md
to-do #10 already found that approach only teaches memorization, not
generalization). There is no free-form solver for these two the way
calculus_solver.py parses arbitrary typed expressions — natural-language
word problems don't have calculus's rigid, unambiguous syntax, so a regex
extractor here would risk silently mis-parsing a problem and stating a
wrong answer with false confidence; only the "出題" quiz flow is offered.

English writing practice (english_writing.py) is a fourth "出題 -> 解題"
domain sharing the same _last_quiz_problem state (grammar/vocabulary/essay
CEFR B2-C2 practice), plus one extra step the other three don't have:
"批改"/"check my answer" grades the user's OWN submitted answer against the
posed question with a rule-based (non-model) checker — see
english_writing.py's docstring for why it's an item bank rather than
free-generated English, and why essay grading is scoped to objective
checklist items (word count, required structural marker) rather than
judging argument quality.

The image routing (recognize_image()) reuses web/backend/detector.py's
local, self-trained-or-transfer-learned YOLO model (the same one
app/components/camera.py already points at live camera frames) — this file
just gives it a second input path: a local file or a plain http(s) image
URL, decided and formatted by route_reply() itself, same Rule 06 boundary
as everything else here (the "thinking" is a local model call, not a cloud
vision API).

The terminal-command routing hands off to terminal_exec.py — a fixed
whitelist of read-only, non-destructive shell commands (git status/log,
python --version, pip list, ...). No model, local or otherwise, is involved
in deciding what actually runs: route_reply() matches the message against
terminal_exec.detect_command()'s alias table and, on a hit, executes that
whitelist entry's hardcoded argv. User text only ever selects a dict key; it
never becomes part of what gets executed, which is what makes "whitelist
only, no per-call confirmation" a defensible safety story. See
terminal_exec.py's own docstring for the full reasoning.

route_reply() is a small keyword/regex router, not real language
understanding — it only catches messages that look like an explicit
weather/search request (e.g. "台北天氣", "搜尋 X", "你認識 X 嗎"), an
explicit calculus quiz/solve request (e.g. "出一題微積分", "解題",
"3x^2 的微分"), or an explicit image-recognition request (e.g. "辨識圖片
<路徑或網址>"). As a last resort before giving up, it also catches a few
implicit "do you know about X" phrasings (e.g. "你會微積分嗎", "什麼是
微積分") that don't already have a trained reply in data/dialogue/pairs.json — same
DuckDuckGo lookup, and the result gets stashed as an auto_learn.py candidate
for you to review with `/learn` rather than silently retraining anything.
Natural questions that match none of these ("輝達執行長是誰啊") are handled by
web_fallback(): a classifier trained from scratch (search_intent.py) decides
whether to look the question up, and web_answer.py reads the pages.
Anything else still returns None so the caller (see chats.py smart_reply())
falls back to the trained seq2seq model.

fetch_page_text() is deliberately NOT a crawler (it never follows links,
never fetches more than the one page it was given) — it exists only to back
web_search() up when DuckDuckGo's Instant Answer API has nothing (it often
doesn't; it's an instant-answer box, not a real search index). Kept
memory-bounded on purpose, since a runaway fetch is the easy way to make a
32GB machine feel laggy:
  - streamed with requests(stream=True) + a hard byte cap (MAX_PAGE_BYTES),
    reading stops the moment the cap is hit instead of buffering the whole
    response first
  - Content-Length is checked before reading any body, Content-Type before
    trying to parse it, so a large non-HTML response (video, zip, ...) is
    rejected before its bytes ever land in memory
  - no headless browser (Selenium/Playwright) — those keep a whole Chromium
    process resident just to render one page, which is a much bigger and
    longer-lived memory footprint than an HTTP GET + BeautifulSoup parse
  - the parsed text is truncated to max_chars before it's returned, so
    nothing large lingers past this function call
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import auto_learn
import calculus_generator
import calculus_solver
import english_writing
import logic_reasoning_generator
import search_intent
import terminal_exec
import web_answer
import word_problem_generator
from image_search import image_query, search_images
from url_display import source_link

if getattr(sys, "frozen", False):
    # PyInstaller onefile (nova.exe, built to live at the project root): see
    # lib/components/cli.py for why __file__ can't be used here when frozen.
    _PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PAIRS_PATH = _PROJECT_ROOT / "data" / "dialogue" / "pairs.json"
_WEB_BACKEND_DIR = _PROJECT_ROOT / "web" / "backend"
_LIB_DIR = _PROJECT_ROOT / "lib"

WEATHER_TIMEOUT = 6
SEARCH_TIMEOUT = 6
PAGE_FETCH_TIMEOUT = 8
MAX_PAGE_BYTES = 2 * 1024 * 1024  # stop reading a page past 2MB
PAGE_FETCH_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; sinco-bot/1.0)"}

# --- reply language: 依提問語言（繁體中文／美式英文）輸出 -------------------
# route_reply() 這裡組出來的固定字串（天氣/圖片/影片/搜尋查無結果等）過去
# 一律寫死繁體中文，使用者用英文提問（_SEARCH_PATTERNS／_IMAGE_PREFIXES／
# _YOUTUBE_REQUEST_HINTS 本來就有收英文句型，只是回覆內容沒有跟著切換）時
# 答非所問。這裡只是粗略啟發式（含中文字就當中文、否則含英文字母就當英文，
# 兩者都沒有預設中文），不是真正的語言偵測模型——但夠用來決定下面這些
# 「sinco 自己組的句子」要用哪個語言版本；外部資料源本身回傳的內容（例如
# 台股行情、微積分出題內容）不在這次調整範圍內，見各自呼叫處的說明。
_CJK_RE = re.compile(r"[一-鿿㐀-䶿]")


def _detect_lang(message: str) -> str:
    if _CJK_RE.search(message):
        return "zh"
    if re.search(r"[A-Za-z]", message):
        return "en"
    return "zh"


def _bilingual(lang: str, zh: str, en: str) -> str:
    return en if lang == "en" else zh


# 「下雨／氣溫／幾度」要帶今明後天才算天氣，避免「下雨的時候好想睡」「水幾度會滾」誤觸發
_WEATHER_KEYWORD = re.compile(r"天氣|(?:今天|今晚|明天|後天|現在).{0,8}(?:會下雨|會不會下雨|氣溫|幾度|帶傘)")

_SEARCH_PATTERNS = [
    re.compile(r"^(?:幫我上網搜尋|上網搜尋|上網查詢|搜尋|search)\s*[:：]?\s*(.+)$", re.IGNORECASE),
    re.compile(r"^(?:查詢|查一下|幫我查)\s*(.+)$"),
    re.compile(r"^你(?:認識|知道)\s*(.+?)\s*(?:嗎)?[!?？]*$"),
    re.compile(r"^(?:do you know|who is|what is)\s+(.+?)[!?？]*$", re.IGNORECASE),
    re.compile(r"^(.+?)是誰[!?？]*$"),
]
# "那你知道 X 嗎"／"欸你認識 X 嗎" 這類前面加了口語連接詞的問法，本來會因為
# 上面每一條 pattern 都用 ^ 錨定開頭而直接比對失敗（"那" 卡在 "你" 前面），
# 整句掉回死記式聊天模型硬答一句文不對題的內容——實測抓到："你知道token嗎"
# 能正確觸發搜尋，但只多了開頭一個「那」字的「那你知道張凌赫嗎」就比對不到。
# 在真正丟進 _SEARCH_PATTERNS/_KNOWLEDGE_QUESTION_PATTERNS 之前，先去掉這些
# 純語氣連接詞前綴，不影響 auto_learn 存檔用的原始 message。
_LEADING_FILLERS = re.compile(r"^(?:那麼|那|想請問|請問|所以|欸|誒|嗯|話說|對了|順便問一下|順便問)+\s*")


def _strip_leading_filler(message: str) -> str:
    return _LEADING_FILLERS.sub("", message, count=1)
# subjects that mean "sinco itself" — let the trained identity pairs answer
# those instead of firing a pointless web search for "你"/"you".
_SELF_REFERENCE = {"你", "妳", "你們", "sinco", "the", "you"}

# --- implicit "do you know about X" fallback --------------------------------
# CLAUDE.md to-do: 使用者問「你會微積分嗎」時，這句沒有比對到上面任何句型，
# 掉進死記式聊天模型（只有 ~29 筆訓練資料）給出文不對題的亂碼回覆。這裡補上
# 幾種常見的「問 sinco 知不知道/懂不懂 X」問法，一樣呼叫上面 web_search()
# 同一個 DuckDuckGo 資料源（不是新的資料來源，只是多幾種句型觸發它），並把
# 查到的結果存成候選訓練資料（auto_learn.py），之後由你在 /learn 指令審核、
# 確認後才會真的進到 data/dialogue/pairs.json、由你手動重訓——不會自動學習。
#
# 獨立於 _SEARCH_PATTERNS 之外（不合併進同一個清單），因為這裡多了一個
# _SEARCH_PATTERNS 沒有的守門機制：_is_known_trained_prompt()。理由是這批
# 句型「你會 X 嗎」跟訓練資料裡已經有的 "你會說英文嗎"（sinco 自己能力的
# 固定回覆）長得一模一樣，若不排除掉，"你會說英文嗎" 會被誤導去搜尋
# 「說英文」而不是用原本就答得很好的訓練回覆。
_KNOWLEDGE_QUESTION_PATTERNS = [
    re.compile(r"^你(?:會|懂|了解)\s*(.+?)\s*嗎[!?？]*$"),
    re.compile(r"^什麼是\s*(.+?)[!?？]*$"),
    re.compile(r"^(.+?)(?:是什麼|的意思是什麼)[!?？]*$"),
]


def _is_definition_request(message: str) -> bool:
    """共用定義意圖，優先於天氣／股價等即時資料工具。"""
    text = _strip_leading_filler(message).strip()
    return bool(re.search(r"什麼是|是什麼|意思|定義|原理|解釋|為什麼", text)
                or re.match(r"^(?:(?:please|can you|could you)\s+)?(?:what (?:is|are)|explain|define)\b", text, re.I))


def _normalize_search_request(message: str) -> str:
    """禮貌式執行搜尋仍是搜尋，不當成單純能力詢問。"""
    return re.sub(r"^(?:can|could|would) you\s+(?:please\s+)?(?:search(?: for)?|look up|find)\s+",
                  "search ", message, flags=re.I)


def _is_known_trained_prompt(message: str) -> bool:
    """True if `message`（trim/lower 後）跟 data/dialogue/pairs.json 裡某一筆訓練
    資料的 prompt 完全一致——代表 sinco 已經有專門訓練過的回覆，不該被下面
    的知識詢問句型搶走去查網路。不快取，每次重新讀檔：`/learn approve` 可能
    在同一次執行過程中把新的 prompt 加進 pairs.json，快取住的話當次執行
    session 抓不到剛核准的新資料。
    """
    try:
        pairs = json.loads(_PAIRS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    normalized = message.strip().lower()
    return any(p.get("prompt", "").strip().lower() == normalized for p in pairs)

# --- quiz: "出一題..." request verbs shared by calculus / math word problem
# / logic reasoning topic detectors below — needs BOTH one of these verbs
# AND a subject-matter keyword, same two-part shape as the weather/search
# patterns above (a bare mention of "微積分"/"數學"/"邏輯" with no request
# verb, e.g. "我要交微積分作業", should NOT fire).
_QUIZ_REQUEST_HINTS = (
    "出一題", "出題", "來一題", "考我", "給我一題", "出个题",
    "quiz me", "give me a problem", "practice",
)
# checked in this order: specific subtopic keywords first, generic "微積分"
# last — "積分" is a literal substring of "微積分" (微/積/分), so if the
# generic phrase were stripped out of the message *after* checking "積分"
# instead of before, "出一題微積分" (no explicit subtopic) would always be
# misread as an integral-only request instead of "pick any of the three".
_CALCULUS_TOPIC_KEYWORDS = (
    ("導數", "derivative"), ("求導", "derivative"), ("differentiate", "derivative"),
    ("極限", "limit"), ("limit", "limit"),
    ("微分", "derivative"), ("derivative", "derivative"),
    ("積分", "integral"), ("integral", "integral"), ("integrate", "integral"),
)

# 數學應用題：同 calculus 的「先查子主題關鍵字，再查通用詞」順序與理由
_MATH_WORD_PROBLEM_TOPIC_KEYWORDS = (
    ("單位換算", "unit_conversion"), ("換算", "unit_conversion"), ("unit conversion", "unit_conversion"),
    ("比例", "ratio"), ("百分比", "ratio"), ("折扣", "ratio"), ("打折", "ratio"), ("單價", "ratio"),
    ("percentage", "ratio"), ("ratio", "ratio"), ("discount", "ratio"),
    ("加減乘除", "arithmetic"), ("四則運算", "arithmetic"), ("加減法", "arithmetic"), ("乘除法", "arithmetic"),
    ("arithmetic", "arithmetic"),
)
_MATH_WORD_PROBLEM_GENERIC_HINTS = ("應用題", "數學題", "數學", "math problem", "math")

# 邏輯推理：同上，子主題優先於通用詞
_LOGIC_TOPIC_KEYWORDS = (
    ("空間", "spatial"), ("方位", "spatial"), ("spatial", "spatial"),
    ("演繹", "deduction"), ("三段論", "deduction"), ("deduction", "deduction"),
    ("比較", "comparison"), ("排序", "comparison"), ("comparison", "comparison"),
)
_LOGIC_GENERIC_HINTS = ("邏輯", "推理", "logic", "reasoning")

# 英文寫作：同上，子主題優先於通用詞。通用詞刻意只放「英文寫作」/「英文」
# （不是「文法」/「作文」這些具體子主題關鍵字本身），否則先把「英文」從
# 「英文文法」裡挖掉會連子主題關鍵字一起清空，永遠比對不到 grammar/vocabulary
# ——跟 calculus 先處理「微積分」整體再比對「積分」子字串是同一種順序考量。
_ENGLISH_WRITING_TOPIC_KEYWORDS = (
    ("倒裝", "grammar"), ("假設語氣", "grammar"), ("分詞構句", "grammar"), ("關係子句", "grammar"),
    ("分裂句", "grammar"), ("強調句", "grammar"), ("文法", "grammar"),
    ("inversion", "grammar"), ("subjunctive", "grammar"), ("participle", "grammar"),
    ("relative clause", "grammar"), ("cleft", "grammar"), ("grammar", "grammar"),
    ("學術詞彙", "vocabulary"), ("搭配詞", "vocabulary"), ("慣用語", "vocabulary"), ("詞彙", "vocabulary"),
    ("collocation", "vocabulary"), ("idiom", "vocabulary"), ("vocabulary", "vocabulary"),
    ("作文", "essay"), ("寫作", "essay"), ("essay", "essay"), ("writing", "essay"),
)
_ENGLISH_WRITING_GENERIC_HINTS = ("英文寫作", "英文", "english writing", "english")

# --- calculus / math / logic / english_writing: reveal the previously posed
# quiz ("解題") ---------------------------------------------------------
_SOLVE_LAST_HINTS = {
    "解題", "解答案", "公佈答案", "看答案", "揭曉答案", "解答",
    "show answer", "reveal answer", "solve it",
}

# --- english_writing only: grade the user's OWN submitted answer ("批改") --
# 跟 "解題"（公佈 sinco 自己的參考答案）不同，這裡是使用者自己打出答案，
# 交給 english_writing.check_answer() 做規則式（非模型）批改。最長的前綴
# 排最前面比對，避免「批改」這個最短前綴搶先吃掉「批改我的答案」這種更長
# 的句子（跟 _video_query_if_requested() 處理 hint 詞的長度排序是同一個
# 理由）。
_WRITING_CHECK_PREFIXES = (
    "批改我的答案", "批改我的作文", "批改：", "批改:", "批改",
    "check my writing", "check my answer", "grade my answer",
)


def _writing_submission_if_requested(message: str) -> str | None:
    """None unless `message` starts with a "批改"/"check my answer" prefix —
    returns the submitted answer text after the prefix (colon/space
    stripped), or "" if the prefix matched with nothing after it (caller
    asks the user to include their answer rather than silently treating an
    empty submission as wrong).
    """
    text = message.strip()
    lower = text.lower()
    for prefix in sorted(_WRITING_CHECK_PREFIXES, key=len, reverse=True):
        if lower.startswith(prefix.lower()):
            return text[len(prefix):].strip(" :：\n")
    return None


# module-level "last quiz question" cache — shared by all four quiz domains
# (calculus / math word problem / logic reasoning / english_writing) so a
# single "解題" reply always reveals whichever one was posed most recently,
# regardless of which generator produced it (all four return the same
# {"topic_zh","question","steps","answer"} shape, see calculus_generator's
# format_problem()). This is a single-user desktop app (one Tk process, no
# concurrent sessions), so a plain module global is enough state to support
# "出題 -> 解題" as two separate chat turns without threading a session
# object through chats.py's otherwise-stateless
# smart_reply_traced()/route_reply() call chain.
_last_quiz_problem: dict | None = None


def _calculus_topic_if_requested(message: str) -> str | None:
    """None unless the message both (a) reads as a "quiz me" request and
    (b) names a calculus topic — returns "derivative"/"integral"/"limit"
    for an explicit subtopic, or "random" for a generic "微積分"/"calculus"
    mention with no subtopic (calculus_generator.generate_problem() then
    picks one at call time).
    """
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text.replace("微積分", "").replace("calculus", "")
    mentioned_generic = remaining != text
    for keyword, topic in _CALCULUS_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _math_word_problem_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    word_problem_generator.py's topics ("arithmetic"/"unit_conversion"/
    "ratio"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _MATH_WORD_PROBLEM_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _MATH_WORD_PROBLEM_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _quiz_domain_label(topic: str) -> str:
    """Map a generated problem's "topic" key back to which of the four
    generator modules produced it, for building a heading that actually
    names the right subject (format_question()/format_problem() default to
    calculus-flavoured wording — see calculus_generator.py's docstring on
    those two functions — which is wrong for the other three domains)."""
    if topic in calculus_generator.GENERATORS:
        return "微積分"
    if topic in word_problem_generator.GENERATORS:
        return "數學應用題"
    if topic in logic_reasoning_generator.GENERATORS:
        return "邏輯推理"
    if topic in english_writing.GENERATORS:
        return "英文寫作"
    return "題目"  # should be unreachable — every generator's topic is one of the above


def _english_writing_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    english_writing.py's topics ("grammar"/"vocabulary"/"essay"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _ENGLISH_WRITING_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _ENGLISH_WRITING_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _logic_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    logic_reasoning_generator.py's topics ("spatial"/"deduction"/
    "comparison"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _LOGIC_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _LOGIC_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _is_solve_last_request(message: str) -> bool:
    normalized = message.strip().strip("。！？!?").lower()
    return normalized in {h.lower() for h in _SOLVE_LAST_HINTS}


def get_weather(location: str, lang: str = "zh") -> str:
    resp = requests.get(
        f"https://wttr.in/{urllib.parse.quote(location)}",
        params={"format": "3", "m": "", "lang": "en" if lang == "en" else "zh"},
        timeout=WEATHER_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.text.strip()


# --- stock: 台股加權指數（TAIEX）------------------------------------------
# 同 get_weather() 的單關鍵字判斷方式（"台股"/"大盤"/"加權指數" 幾乎不會出現
# 在非查詢語境，不需要像影片搜尋那樣的「動詞+關鍵字」兩段式判斷）。資料源是
# 台灣證券交易所（TWSE）自己公開的即時行情 API（mis.twse.com.tw），不需要
# 金鑰、純資料查詢，符合 Rule 06。ex_ch=tse_t00.tw 是「發行量加權股價指數」
# 這個特定代碼（不是個股），實測直接 GET 就有回應，不需要先取得 session
# cookie；帶上 `_`（毫秒時間戳）避免中間層快取回傳過期報價。
STOCK_TIMEOUT = 6
_STOCK_KEYWORD = re.compile(r"台股|大盤|加權指數|加权指数")


def _stock_outlook(message: str) -> str | None:
    """「台積電可能走向」這類問題交給 lib/stocks_news.py；沒裝 pandas 時當作不會，走原本的路。"""
    if web_answer.refuses_search(message):
        return None
    if str(_LIB_DIR) not in sys.path:
        sys.path.append(str(_LIB_DIR))
    try:
        import stocks_news
    except ImportError:
        return None
    return stocks_news.answer(message, show_link=lambda url: source_link(url, "開啟新聞"))


def get_taiex() -> str:
    """查詢台股加權指數（TAIEX）最新報價，回傳格式化好的中文字串。查詢成功
    但沒有資料（例如非交易日、TWSE 那端回傳格式有變動）丟 ValueError，由
    route_reply() 接住並回覆查詢失敗訊息——跟 get_weather() 只靠
    requests.RequestException 判斷失敗不同，這裡多了「請求成功但沒有可用
    資料」這種失敗型態，所以額外用 ValueError 涵蓋。
    """
    resp = requests.get(
        "https://mis.twse.com.tw/stock/api/getStockInfo.jsp",
        params={"ex_ch": "tse_t00.tw", "_": str(int(time.time() * 1000))},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=STOCK_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    rows = data.get("msgArray") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("台股加權指數資料格式異常")
    if not rows:
        raise ValueError("查無台股加權指數資料")

    row = rows[0]
    try:
        price, prev_close = float(row["z"]), float(row["y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("台股加權指數資料格式異常") from exc

    change = price - prev_close
    pct = change / prev_close * 100 if prev_close else 0.0
    sign = "+" if change >= 0 else ""
    date = str(row.get("d", ""))
    if len(date) == 8:
        date = f"{date[:4]}/{date[4:6]}/{date[6:]}"

    return (
        f"{row.get('n', '台股加權指數')}（{date}）：{price:.2f} 點，"
        f"較前一交易日 {sign}{change:.2f} 點（{sign}{pct:.2f}%）"
    )


def fetch_page_text(url: str, max_chars: int = 3000) -> str | None:
    """Fetch a single page and return its visible text, or None on any
    failure (bad status, non-HTML content, too large, network error).

    Memory-bounded: streamed with a hard byte cap (see module docstring),
    never fetches a second page, never keeps the raw HTML around past this
    call.
    """
    try:
        with requests.get(url, timeout=PAGE_FETCH_TIMEOUT, stream=True,
                           headers=PAGE_FETCH_HEADERS) as resp:
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            if "html" not in content_type.lower():
                return None

            declared_length = resp.headers.get("Content-Length")
            if declared_length and int(declared_length) > MAX_PAGE_BYTES:
                return None

            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=8192):
                total += len(chunk)
                if total > MAX_PAGE_BYTES:
                    break
                chunks.append(chunk)
            raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="ignore")
    except (requests.RequestException, ValueError):
        return None

    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:max_chars] if text else None


def _fetch_abstract(query: str) -> dict:
    resp = requests.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        timeout=SEARCH_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else {}


def _expand_truncated_related_topic(first_url: str) -> str | None:
    """DuckDuckGo 對模糊/有歧義的詞（例如查 "Tokenization"，同時撞到
    "Tokenization (data security)" 跟 "Tokenism" 兩個條目）會回傳空的
    AbstractText，改把每個候選塞進 RelatedTopics，而且每一則自己就先截斷成
    一句「...」結尾的預覽（不是我們的程式碼截斷的——這是 DuckDuckGo API
    本身回傳的資料就長這樣，實測過 AbstractText 是空字串）。RelatedTopics
    的 FirstURL 帶著消歧義後的完整詞條名（例如
    ".../Tokenization_(data_security)"），拿這個更精確的詞重新查一次，通常
    就能拿到完整的 AbstractText，而不是這句話說到一半的預覽。查失敗（網路
    錯誤或這次還是沒有 AbstractText）就回傳 None，呼叫端會改用原本那句
    截斷預覽，不會讓使用者什麼都沒看到。
    """
    slug = first_url.rstrip("/").rsplit("/", 1)[-1]
    title = urllib.parse.unquote(slug).replace("_", " ")
    try:
        data = _fetch_abstract(title)
    except (requests.RequestException, ValueError):
        return None
    text = data.get("AbstractText")
    return text if isinstance(text, str) and text else None


def web_search(query: str) -> str | None:
    data = _fetch_abstract(query)
    if isinstance(data.get("AbstractText"), str) and data["AbstractText"]:
        return _with_source(data["AbstractText"], data.get("AbstractURL"))
    for topic in data.get("RelatedTopics") or []:
        if not (isinstance(topic, dict) and topic.get("Text")):
            continue
        text = topic["Text"]
        if not isinstance(text, str):
            continue
        if text.endswith("...") and topic.get("FirstURL"):
            expanded = _expand_truncated_related_topic(topic["FirstURL"])
            if expanded:
                return _with_source(expanded, topic.get("FirstURL"))
        return _with_source(text, topic.get("FirstURL"))

    # DuckDuckGo's Instant Answer API is an instant-answer box, not a real
    # search index — it comes up empty a lot (this is exactly what happened
    # earlier querying "周柯宇"). When it points at a source page but has no
    # text of its own, fall back to reading that one page directly instead
    # of giving up.
    source_url = data.get("AbstractURL") or next(
        (t.get("FirstURL") for t in (data.get("RelatedTopics") or []) if isinstance(t, dict) and t.get("FirstURL")),
        None,
    )
    if source_url:
        text = fetch_page_text(source_url)
        return _with_source(text, source_url) if text else None
    return None


def _search_relevant(query: str, text: str) -> bool:
    """保守詞面過濾，不代表語意理解或事實正確性。"""
    if re.search(r"\brag\b|retrieval augmented generation|檢索增強生成", query, re.I):
        return bool(re.search(r"\brag\b|retrieval[ -]augmented generation|檢索增強生成", text, re.I))
    stopwords = {"what", "who", "how", "the", "and", "for", "are", "latest", "today", "news", "documentation", "please", "search"}
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", query) if w.lower() not in stopwords]
    chinese = re.sub(r"最新|今日|今天|新聞|查詢|搜尋|什麼是|意思|解釋", " ", query)
    words += re.findall(r"[一-鿿]{2,}", chinese)
    words = list(dict.fromkeys(words))
    return bool(words) and sum(word in text.lower() for word in words) >= min(2, len(words))


def _technical_definition(message: str, lang: str) -> tuple[str, str] | None:
    """人工核對的精確詞條；不是模型推理，也不是本輪即時搜尋。"""
    match = re.fullmatch(r"(?:什麼是|what is)\s*(RAG|交叉熵損失|cross[ -]entropy(?: loss)?)[?？!！.。]*", message, re.I)
    if not match:
        return None
    if match.group(1).lower() == "rag":
        text = _bilingual(lang,
            "以下採 AI 領域的 RAG（檢索增強生成）語境；若你指其他縮寫，請補充領域。RAG 先從文件或資料庫找出與問題相關的內容，再把找到的內容交給語言模型產生回答。例如先查產品手冊，再依手冊回答操作問題。回答品質仍取決於檢索內容與生成模型，不能保證正確。",
            "Here RAG means retrieval augmented generation in AI. Tell me if you mean another field. RAG first finds related text in documents or a database. It then gives that text to a language model to help answer the question. For example, it can find a product manual before answering a question. The answer can still be wrong.")
        url = "https://arxiv.org/abs/2005.11401"
    else:
        text = _bilingual(lang,
            "交叉熵損失（cross-entropy loss）衡量分類模型給正確類別的機率是否足夠高。單一正確類別時，損失可寫成 −log(p)，p 是模型給正確類別的機率。p 越接近 1，損失越小；自信地猜錯會有較大損失。訓練時通常取一批資料的平均，並依損失更新權重。",
            "Cross entropy loss measures a classifier's prediction. For one correct class, the loss is -log(p). Here p is the model's probability for the correct class. A value close to 1 gives a small loss. A confident wrong answer gives a large loss. Training uses this loss to update the model's weights.")
        url = "https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html"
    label = _bilingual(lang, "（本機已審核詞條；來源核對 2026-10-18，非本輪即時搜尋）", "(Local reviewed definition; source checked 2026-10-18, not a live search.)")
    return "本機已審核詞條（來源核對 2026-10-18），非本輪即時搜尋", _with_source(text + "\n" + label, url)


def _with_source(text: str, url) -> str:
    link = source_link(url)
    return f"{text}\n{link}" if link else text


def _bing_rss_search(query: str, max_results: int = 3) -> str | None:
    """公開 RSS 索引備援，僅顯示原始搜尋片段與來源。"""
    try:
        resp = requests.get("https://www.bing.com/search", params={"q": query, "format": "rss"},
                            headers=PAGE_FETCH_HEADERS, timeout=SEARCH_TIMEOUT)
        resp.raise_for_status()
        root = ET.fromstring(resp.content[:MAX_PAGE_BYTES])
    except (requests.RequestException, ET.ParseError):
        return None
    entries = []
    for item in root.findall("./channel/item")[:max_results]:
        url = (item.findtext("link") or "").strip()
        if not url.startswith(("https://", "http://")):
            continue
        title = item.findtext("title") or ""
        snippet = BeautifulSoup(item.findtext("description") or "", "html.parser").get_text(" ", strip=True)
        if _search_relevant(query, f"{title} {snippet}"):
            entries.append(_with_source(f"{title}：{snippet}", url))
    return "\n\n".join(entries) or None


def public_web_search(query: str, max_results: int = 3, lang: str = "zh") -> str | None:
    """免金鑰公開搜尋；驗證結果連結，不把驗證碼／空頁冒充答案。"""
    try:
        resp = requests.get("https://html.duckduckgo.com/html/", params={"q": query},
                            headers=PAGE_FETCH_HEADERS, timeout=SEARCH_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException:
        return _bing_rss_search(query, max_results)
    soup = BeautifulSoup(resp.text[:MAX_PAGE_BYTES], "html.parser")
    if soup.select_one("#challenge-form, #anomaly-modal, .anomaly-modal"):
        return _bing_rss_search(query, max_results)
    entries = []
    for result in soup.select(".result"):
        anchor = result.select_one("a.result__a")
        if not anchor:
            continue
        url = anchor.get("href", "")
        if not isinstance(url, str):
            continue
        if url.startswith("//"):
            url = "https:" + url
        redirect = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("uddg")
        url = redirect[0] if redirect else url
        if not url.startswith(("https://", "http://")):
            continue
        snippet = result.select_one(".result__snippet")
        text = anchor.get_text(" ", strip=True)
        if snippet:
            text += "：" + snippet.get_text(" ", strip=True)
        if not _search_relevant(query, text):
            continue
        entries.append(_with_source(text, url))
        if len(entries) >= max_results:
            break
    return "\n\n".join(entries) or _bing_rss_search(query, max_results)


def general_web_search(query: str, max_results: int = 3, lang: str = "zh") -> str | None:
    """一般搜尋：process 環境有 SERPER_API_KEY 時使用 Serper，否則使用公開搜尋。
    只取得搜尋索引與摘要，不呼叫 AI；不讀取或修改使用者的 .env。
    網路、驗證與格式異常回傳 None，由呼叫端誠實呈現查詢失敗。
    """
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        return public_web_search(query, max_results=max_results, lang=lang)

    # hl/gl（介面語言／地區）依偵測到的提問語言切換，讓查詢命中對應語言的
    # 結果，不是只換 sinco 自己組的文字——查詢語言不對，結果內容也會答非所問。
    hl, gl = ("en", "us") if lang == "en" else ("zh-tw", "tw")
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results, "hl": hl, "gl": gl},
            timeout=SEARCH_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return public_web_search(query, max_results=max_results, lang=lang)

    results = data.get("organic") if isinstance(data, dict) else None
    results = results[:max_results] if isinstance(results, list) else []
    if not results:
        return None
    entries = []
    for r in results:
        if not isinstance(r, dict):
            continue
        r = {k: v if isinstance(v, str) else "" for k, v in r.items()}
        title = (r.get("title") or "").strip()
        snippet = (r.get("snippet") or "").strip()
        link = (r.get("link") or "").strip()
        text = "：".join(part for part in (title, snippet) if part)
        # 連結單獨佔一行、不跟其他文字（含全形括號）擠在同一行——括號夾住
        # URL 時，部分終端機/GUI 的自動辨識連結功能會把括號一併算進網址或在
        # 括號處提前截斷，點開就只拿到部分網址。獨立成行且該行只有網址本身
        # 才能保證點開時取得完整 URL。
        # 中文百分比編碼另由 _with_source() 以可讀標籤顯示，點擊目標保留原 URL。
        entry = text
        if link:
            entry = _with_source(entry, link)
        if entry and _search_relevant(query, text):
            entries.append(entry)
    return "\n\n".join(entries) or None


def wikipedia_search(query: str, lang: str = "zh") -> str | None:
    """中文/英文維基百科摘要 API——備援資料源。DuckDuckGo Instant Answer 主要是
    英文/維基百科導向的資料，中文詞條常常查無結果（實測「微積分」「台北101」
    這類常見中文詞 web_search() 都查不到，但英文 "Calculus" 查得到），這裡
    補上查無結果時的第二個嘗試。`lang` 依提問語言（_detect_lang()）決定查
    zh.wikipedia.org 還是 en.wikipedia.org，避免英文提問卻查到中文條目摘要、
    答非所問。一樣是純資料 API，不是 AI 模型，不需要金鑰，符合 Rule 06。
    必須帶 User-Agent：Wikimedia 的 API 政策會直接擋掉沒有標頭的請求
    （回 403），不是查無此詞條。
    """
    host = "en.wikipedia.org" if lang == "en" else "zh.wikipedia.org"
    resp = requests.get(
        f"https://{host}/api/rest_v1/page/summary/{query}",
        headers={"User-Agent": "sinco-AI-module/1.0 (local desktop app; no contact URL)"},
        timeout=SEARCH_TIMEOUT,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    extract = data.get("extract") if isinstance(data, dict) else None
    url = f"https://{host}/wiki/{urllib.parse.quote(query)}"
    return _with_source(extract.strip(), url) if isinstance(extract, str) and extract.strip() else None


def _read_the_web(question: str, lang: str) -> str | None:
    """讀網頁挑答案（web_answer.py）；沒有結果才退回只列搜尋摘要的舊作法。"""
    try:
        text, _ = web_answer.answer(question, lang=lang)
    except Exception as exc:  # 外部網頁格式不可預期，不能讓聊天中斷
        print(f"[web_answer] {type(exc).__name__}: {exc}", file=sys.stderr)
        text = None
    return text or general_web_search(question, lang=lang)


def _with_more_sources(result: str, source: str, question: str, lang: str) -> str:
    """百科摘要只有一個來源，回覆前補上其他相關網頁；不寫進候選訓練資料。"""
    if source == "general_search":
        return result
    try:
        return web_answer.add_sources(result, question, lang)
    except Exception as exc:  # 補來源失敗不影響已經查到的答案
        print(f"[web_answer] {type(exc).__name__}: {exc}", file=sys.stderr)
        return result


def _lookup(subject: str, lang: str = "zh", fresh: bool = False, question: str | None = None) -> tuple[str | None, str]:
    """知識題依序查摘要、百科與一般索引；明確搜尋／最新資料僅查一般索引。
    網頁摘要是外部資料，不是模型生成的事實判斷；無結果時回傳 None。
    question 是使用者原句，讓最後一步知道問的是「誰」還是「多少」。
    """
    if fresh:
        try:
            return _read_the_web(subject, lang), "general_search"
        except (requests.RequestException, ValueError, TypeError):
            return None, "general_search"
    for source, lookup in (("duckduckgo", lambda: web_search(subject)),
                           ("wikipedia", lambda: wikipedia_search(subject, lang=lang)),
                           ("general_search", lambda: _read_the_web(question or subject, lang))):
        try:
            result = lookup()
        except (requests.RequestException, ValueError, TypeError, AttributeError):
            result = None
        if isinstance(result, str) and result.strip() and _search_relevant(subject, result):
            return result, source
    return None, "general_search"


_SOURCE_LABELS = {
    "duckduckgo": "DuckDuckGo",
    "wikipedia": "中文維基百科",
    "general_search": "網路搜尋（DuckDuckGo／Bing／維基百科／Google 新聞，並讀取網頁內文）",
}

# --- image recognition: "辨識圖片 <本機路徑或網址>" ---------------------------
IMAGE_TIMEOUT = 10
_IMAGE_PREFIXES = (
    "辨識圖片", "辨識圖像", "識別圖片", "識別圖像", "看看這張圖片", "看看這張圖",
    "recognize image", "recognise image", "what's in this image", "whats in this image",
)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}


def _image_source_if_requested(message: str) -> str | None:
    """None unless `message` starts with one of _IMAGE_PREFIXES followed by a
    local path or http(s) URL — returns that path/URL, else None. A bare
    mention of "圖片"/"image" with no prefix should NOT fire (same two-part
    shape as the weather/calculus request checks above).
    """
    text = message.strip()
    lower = text.lower()
    for prefix in _IMAGE_PREFIXES:
        if lower.startswith(prefix.lower()):
            source = text[len(prefix):].strip(" :：")
            return source or None
    return None


def _load_image_bgr(source: str, lang: str = "zh"):
    """回傳 (image, error)：image 是 cv2 讀進來的 BGR ndarray，成功時
    error 是 None；失敗時 image 是 None、error 是給使用者看的訊息（依 `lang`
    輸出繁體中文或英文）。本機路徑跟 http(s) 網址都支援——網址的部分只下載
    圖片本身的 bytes 交給本機的 YOLO 模型判讀，不是把圖片丟給任何雲端視覺
    API，一樣符合 Rule 06。
    """
    if str(_WEB_BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(_WEB_BACKEND_DIR))
    from detector import load_image

    if source.lower().startswith(("http://", "https://")):
        try:
            resp = requests.get(source, timeout=IMAGE_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as exc:
            return None, _bilingual(lang, f"圖片下載失敗：{exc}", f"Failed to download the image: {exc}")
        image = load_image(resp.content)
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            return None, _bilingual(lang, f"找不到圖片檔案：{source}", f"Image file not found: {source}")
        image = load_image(path)

    if image is None:
        return None, _bilingual(
            lang,
            "無法解析這個檔案，確認它是有效的圖片格式（jpg/png/bmp/webp/gif）。",
            "Couldn't parse this file — make sure it's a valid image format (jpg/png/bmp/webp/gif).",
        )
    return image, None


def recognize_image(source: str, lang: str = "zh") -> str:
    """對 `source`（本機路徑或 http(s) 網址）跑本機 YOLO 偵測，回傳格式化
    結果（依 `lang` 輸出繁體中文或英文）。沿用 web/backend/detector.py 同一個
    detect()——跟 app/components/camera.py 即時攝影機用的是同一個模型，只是
    這裡的輸入是單張靜態圖片而非連續影格。sys.path 手動補 web/backend 的
    路徑，因為 tools.py 可能在沒有先跑過 home_screen.py/cli.py（它們自己的
    進入點才會加這個路徑）的情況下被單獨測試或呼叫。
    """
    if str(_WEB_BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(_WEB_BACKEND_DIR))
    from detector import detect_photo

    image, error = _load_image_bgr(source, lang=lang)
    if error is not None:
        return error
    assert image is not None  # _load_image_bgr 的合約：error 是 None 時 image 一定不是 None

    try:
        detections = detect_photo(image, conf=0.25)
    except Exception as exc:  # ultralytics/模型端任何未預期錯誤都要看得到原因
        return _bilingual(lang, f"圖片辨識失敗：{exc}", f"Image recognition failed: {exc}")

    if not detections:
        return _bilingual(lang, "沒有在這張圖片裡偵測到任何已知物件。", "No known objects were detected in this image.")

    if lang == "en":
        items = ", ".join(f'{d["label"]} (confidence {d["confidence"]:.0%})' for d in detections[:10])
        return f"Detected {len(detections)} object(s): {items}"
    items = "、".join(f'{d.get("name", d["label"])}（信心度 {d["confidence"]:.0%}）' for d in detections[:10])
    return f"偵測到 {len(detections)} 個物件：{items}"


# --- video search: "找...的影片" / "搜尋影片 X" / "YouTube 搜尋 X" ------------
# 直接發送請求到 YouTube 搜尋結果頁——實測過會擋自動化請求的是百度百科
# （403＋JS 驗證碼，見上方 wikipedia_search() 旁的教訓），YouTube 搜尋結果頁
# 沒有這層阻擋，一般 requests.get() 就能拿到 200＋內嵌的 ytInitialData JSON，
# 一樣是純資料擷取，不是呼叫任何 AI 摘要服務，符合 Rule 06。
YOUTUBE_TIMEOUT = 10
_YOUTUBE_KEYWORD = re.compile(r"影片|視頻|video|youtube", re.IGNORECASE)
_YOUTUBE_REQUEST_HINTS = ("找", "搜尋", "查一下", "查詢", "search", "find")
_YOUTUBE_INITIAL_DATA = re.compile(r"var ytInitialData = (\{.*?\});</script>")


def _video_query_if_requested(message: str) -> str | None:
    """None unless the message both (a) reads as a "find/search" request and
    (b) mentions 影片/視頻/video/youtube——同一種「兩件事都要有」的兩段式判斷
    （同上方天氣/微積分/圖片的設計），避免「我剛看了一部很好看的電影」這種
    沒有搜尋意圖的句子被誤判。找到就把 hint 詞跟關鍵字都剝掉，剩下的當查詢字。
    """
    text = message.strip()
    lower = text.lower()
    if not _YOUTUBE_KEYWORD.search(text):
        return None
    if not any(hint in lower for hint in _YOUTUBE_REQUEST_HINTS):
        return None

    query = text
    for hint in sorted(_YOUTUBE_REQUEST_HINTS, key=len, reverse=True):
        query = re.sub(re.escape(hint), "", query, flags=re.IGNORECASE)
    query = _YOUTUBE_KEYWORD.sub("", query)
    query = query.strip(" 的:：")
    return query or None


def _youtube_result_text(video: dict, lang: str = "zh") -> str:
    title = "".join(r.get("text", "") for r in video.get("title", {}).get("runs", []))
    channel = "".join(
        r.get("text", "")
        for r in video.get("ownerText", {}).get("runs", []) or video.get("longBylineText", {}).get("runs", [])
    )
    duration = video.get("lengthText", {}).get("simpleText", _bilingual(lang, "直播/未知長度", "live/unknown length"))
    views = (video.get("viewCountText") or video.get("shortViewCountText") or {}).get("simpleText", "")
    snippets = video.get("detailedMetadataSnippets") or []
    summary = "".join(r.get("text", "") for r in snippets[0].get("snippetText", {}).get("runs", [])) if snippets else ""
    url = f"https://www.youtube.com/watch?v={video.get('videoId')}"

    line = f"《{title}》（{channel}，{duration}"
    if views:
        line += f"，{views}"
    line += "）"
    if summary:
        line += f"\n{_bilingual(lang, '重點', 'Summary')}：{summary}"
    # 連結單獨佔一行、不跟標籤黏在同一行文字裡混排其他內容——跟
    # general_web_search() 同一個理由：那一行只有純網址，點開時才會取得
    # 完整 URL，不會被前後文字截斷。
    line += f"\n{url}"
    return line


def youtube_search(query: str, max_results: int = 3, lang: str = "zh") -> str | None:
    """搜尋 YouTube，回傳前 `max_results` 部影片的整理結果（標題／頻道／長度／
    觀看次數／連結，有簡介片段的話也一併附上；`lang` 決定標籤文字用繁體中文
    還是英文）。找不到結果或請求失敗回傳 None，交由呼叫端（route_reply()）
    決定要顯示什麼訊息。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept-Language": "zh-TW,zh;q=0.9",
    }
    try:
        resp = requests.get(
            "https://www.youtube.com/results",
            params={"search_query": query},
            headers=headers,
            timeout=YOUTUBE_TIMEOUT,
        )
        resp.raise_for_status()
    except requests.RequestException:
        return None

    match = _YOUTUBE_INITIAL_DATA.search(resp.text)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None

    videos: list[dict] = []

    def walk(node):
        if len(videos) >= max_results:
            return
        if isinstance(node, dict):
            if "videoRenderer" in node:
                videos.append(node["videoRenderer"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    if not videos:
        return None
    return "\n\n".join(_youtube_result_text(v, lang=lang) for v in videos[:max_results])


_WEATHER_NOISE = re.compile(
    r"天氣|會不會下雨|會下雨|下雨|氣溫|溫度|預報|要不要帶傘|要帶傘|帶傘|如何|怎麼樣|怎樣|好不好|好嗎|幾度|今天|今日|今晚|明天|明日|後天|現在|目前|等一下|"
    r"請問|幫我|查詢|查一下|查|看一下|看看|看|告訴我|我想知道|想知道|我?(?:今天|明天|後天)?要去|那邊|那裡|那|這裡|的|會|是|嗎|呢|啊|呀|[\s,，。.?？!！、]")
# 剩下的字含這些就不是地名：「天氣讓我心情很差」「天氣之子好看嗎」「寫一篇關於天氣的作文」
_NOT_A_PLACE = re.compile(r"[我你妳他她它很好了讓寫說之文變太真想愛這冷熱壞差要去不穿喜討影歌]|關於|散步|出門|心情")
_FAR_DAY = re.compile(r"(?:這個?|下個?|本)?(?:週末|周末)|(?:這|下|本)?(?:週|周|星期|禮拜)[一二三四五六日天]?|未來|這幾天|[一二三四五六七八九十\d]+天|大後天|下個?月")
_WEATHER_EN = re.compile(
    r"\b(?:weather|forecast|temperature)\b(?:.*?\b(?:in|at|for)\s+(?P<a>[A-Za-z][A-Za-z .'-]*?))?(?:\s+(?:right now|now|today|tonight|tomorrow))?$"
    r"|\brain(?:ing)?\b(?:\s+in\s+(?P<b>[A-Za-z][A-Za-z .'-]*?))?\s+(?:now|today|tonight|tomorrow)$", re.I)


def _extract_location(message: str) -> str | None:
    """去掉時間詞、語氣詞後剩下的就是地點；「台北今天天氣如何」→「台北」。

    沒寫地點回傳 Taipei；剩下的字不像地名（是在聊天氣，不是查天氣）回傳 None。
    """
    if not _CJK_RE.search(message):
        match = _WEATHER_EN.search(message.strip(" ?!."))
        if not match or not re.match(r"(?:what|how|is|will|weather|forecast|temperature|tell|check|show|[a-z]+ weather$)", message.strip(), re.I):
            return None
        return (match.group("a") or match.group("b") or "Taipei").strip()
    place = _WEATHER_NOISE.sub("", message)
    if not place:
        return "Taipei"
    return place if re.fullmatch(r"[一-鿿]{2,7}|[A-Za-z][A-Za-z .'-]{1,30}", place) and not _NOT_A_PLACE.search(place) else None


def _forecast_day(message: str) -> int:
    return 2 if "後天" in message else 1 if re.search(r"明天|明日|tomorrow", message, re.I) else 0


def get_forecast(location: str, day: int, lang: str = "zh") -> str:
    """明天／後天的預報（wttr.in 的 JSON 格式只有三天）。"""
    resp = requests.get(f"https://wttr.in/{urllib.parse.quote(location)}", params={"format": "j1"}, timeout=WEATHER_TIMEOUT)
    resp.raise_for_status()
    try:
        data = resp.json()["weather"][day]
        rain = max(int(h["chanceofrain"]) for h in data["hourly"])
        return _bilingual(lang, f"{data['date']} 氣溫 {data['mintempC']}～{data['maxtempC']}°C，最高降雨機率 {rain}%",
                          f"{data['date']}: {data['mintempC']} to {data['maxtempC']}°C, chance of rain up to {rain}%")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise requests.RequestException("天氣預報格式異常") from exc


def _weather_reply(message: str, lang: str) -> tuple[str, str] | None:
    """真的在查天氣才回傳結果；只是聊到天氣回傳 None。"""
    if not (_WEATHER_KEYWORD.search(message) or _WEATHER_EN.search(message.strip(" ?!."))) or web_answer.refuses_search(message):
        return None
    if _FAR_DAY.search(message) and _extract_location(_FAR_DAY.sub("", message)):
        # wttr.in 只有三天，週末、下週改查網路，不拿「目前天氣」充數
        result, _ = _lookup(message, lang=lang, fresh=True)
        return "查詢的日期超過三天預報範圍，改為上網搜尋", result or _bilingual(
            lang, "抱歉，目前只能直接查今天、明天、後天的天氣，這個日期也沒有搜尋到可靠資料。", "Sorry, I can only look up the next three days directly.")
    location = _extract_location(message)
    if location is None:
        return None
    day = _forecast_day(message)
    reason = f'偵測到關鍵字「天氣」，判斷地點為「{location}」，查詢 wttr.in'
    try:
        if day:
            return reason, f"{location} {get_forecast(location, day, lang=lang)}"
        weather = get_weather(location, lang=lang)
        return reason, _bilingual(lang, f"{location} 目前天氣：{weather}", f"Current weather in {location}: {weather}")
    except requests.RequestException:
        return reason, _bilingual(
            lang, "抱歉，天氣查詢暫時失敗，請稍後再試。", "Sorry, the weather lookup failed. Please try again later.")


_CLOCK_ASK = r"(?:幾月幾[號日]|幾[號日]|(?:星期|禮拜|週)幾|幾點(?:幾分|鐘)?|日期|時間)"
_CLOCK = re.compile(
    rf"(?:請問|你知道)*(?:那?(?P<day>現在|目前|今天|今日|昨天|明天|後天)的?是?{_CLOCK_ASK}+|幾點了|(?:今天)?(?:星期|禮拜)幾)(?:是什麼|是多少|[呢啊呀了嗎])*"
    r"|(?:what(?:'s| is) (?:the time|the date|today'?s date|the date today)|what time is it(?: now)?|what day is (?:it|today)(?: today)?)", re.I)


def _clock_reply(message: str, lang: str, now: datetime | None = None) -> str | None:
    """問時間日期直接看這台機器的時鐘，不必上網，也不能讓聊天模型猜。"""
    match = _CLOCK.fullmatch(re.split(r"[?？]", message.strip(), maxsplit=1)[0].strip(" !！。."))
    if not match:
        return None
    now = now or datetime.now().astimezone()
    offset = now.strftime("%z")
    zone = f"UTC{offset[:3]}:{offset[3:]}" if offset else ""
    if lang == "en":
        return f"It is {now:%A, %B} {now.day}, {now.year}, {now:%H:%M} (this computer's time zone, {zone})."
    shift = {"昨天": -1, "明天": 1, "後天": 2}.get(match.group("day"), 0)
    when = now + timedelta(days=shift)
    date = f"{when.year} 年 {when.month} 月 {when.day} 日星期{'一二三四五六日'[when.weekday()]}"
    if shift:
        return f"{match.group('day')}是 {date}。"
    return f"現在是 {date}，{now:%H:%M}（這台電腦的時區 {zone}）。"


# 指著這段對話、或要自己算的問題，上網一定查不到
_ABOUT_THIS_CHAT = re.compile(
    r"^(?:剛才|剛剛|上面|前面|上一[句題個])|^你(?:剛才|剛剛)|這(?:段|句|篇)(?!時間)|稱呼我|叫我|\bsinco\b|幫我算|算一下|^[\d\s.,%+\-*/x×÷()=]+$"
    r"|^what(?:'s| is)\s+[\d\s.,%+\-*/x×÷()]+(?:of\s+[\d.,]+)?\s*[?=]*$", re.I)
_HAZARD = re.compile(r"有沒有(?:颱風|地震|停班|停課)|(?:颱風|地震|停班|停課|海嘯|豪雨)(?!假).{0,12}(?:嗎|[?？]|幾級|警報|消息|路徑)")
_MOOD = re.compile(r"我|怕|夢|開心|爽|心情|無聊|討厭")
MAX_QUESTION = 300  # 更長的多半是貼上來要處理的內容，不是要查的問題


def web_fallback(message: str, history: list[tuple[str, str]] | None = None) -> tuple[str, str] | None:
    """固定句型都沒命中時，由自訓練分類器（search_intent.py）決定要不要上網查。

    回傳 None 表示這句話該交給聊天模型。判斷要查但查不到時明說，不讓模型亂編。
    """
    text = message.strip()
    if len(text) > MAX_QUESTION or web_answer.refuses_search(text) or _ABOUT_THIS_CHAT.search(text) or _is_known_trained_prompt(text):
        return None
    lang = _detect_lang(text)
    if not any(len(term) > 1 or term.isdigit() for term in web_answer.terms(web_answer.build_query(text, history), is_query=True)):
        return None  # 「誰的？」「吃了多少？」沒有可查的主題
    wanted, score = search_intent.predict(text)
    if not wanted and history and web_answer.is_followup(text) and not re.search(r"[你妳我]|\b(?:you|i|me|my)\b", text, re.I):
        # 「那他幾歲」單獨看不出來，接在上一個有查網路的問題後面才算
        previous = web_answer.previous_question(history)
        full = web_answer.resolve_followup(text, history)
        if full != text:
            if _WEATHER_KEYWORD.search(previous) or _WEATHER_EN.search(previous.strip(" ?!.")):
                return _weather_reply(full, lang)
            # 連續追問時，看這串話題最初那一題要不要上網
            start = next((str(t[0]) for t in reversed(history) if not web_answer.is_followup(str(t[0]))), previous)
            if search_intent.predict(previous)[0] or search_intent.predict(start)[0]:
                wanted, score = search_intent.predict(full)
    if not wanted and _HAZARD.search(text) and not _MOOD.search(text):
        wanted, score = True, 1.0  # 災害資訊寧可多查
    if not wanted:
        return None
    try:
        reply, trace = web_answer.answer(text, history=history, lang=lang)
    except Exception as exc:  # 外部網頁格式不可預期，不能讓聊天中斷
        reply, trace = None, f"上網查詢發生錯誤（{type(exc).__name__}）"
    reason = f"自訓練判斷模型認為需要上網查（分數 {score:.0%}）；{trace}"
    return reason, reply or _bilingual(
        lang, "這個問題需要上網查，但目前查不到可靠的資料（可能是連線失敗或沒有相關結果）。可以換個說法，或用「搜尋＋關鍵字」再試一次。",
        "This needs an online lookup, but I could not find reliable results. The connection may be down. Try other words, or type 'search' and a topic.")


def route_reply(message: str, public: bool = False) -> tuple[str, str] | None:
    """Return (reason, reply) for weather/search/calculus-shaped messages,
    else None.

    `reason` names the actual rule that fired (e.g. which keyword/pattern
    matched) so callers can show a real trace of the decision instead of a
    generic label — still just reporting what really happened, not a
    fabricated reasoning chain.

    public=True 是給外人用的版本：訊息裡的路徑與網址都不讀（別人能指定這台電腦或內部網路的位置），
    不執行白名單指令，查到的內容也不存成候選訓練資料。
    """
    global _last_quiz_problem

    message = message.strip()
    if not message:
        return None

    # 依提問語言（繁體中文／美式英文）決定下面這些 sinco 自己組的固定字串要
    # 用哪個語言版本——見上方 _detect_lang()/_bilingual() 的說明。
    lang = _detect_lang(message)

    from electrical_solver import electrical_reply
    electrical = electrical_reply(message)
    if electrical is not None:
        return electrical

    image_subject = image_query(message)
    if image_subject is not None:
        reason = _bilingual(lang,
            f'偵測到網路圖片搜尋請求「{image_subject}」，取得圖片後以本機人物 YOLO 篩選；未支援的姓名明示為未確認候選',
            f'Image search for "{image_subject}": get web images and check them with the local person YOLO model. Images that cannot be checked are clearly marked.')
        return reason, search_images(image_subject, lang=lang)

    capability = re.match(r"^(?:那)?你(?:會|懂得?|了解|能|可以).*嗎[?？!！]*$", message) or re.match(r"^(?:can|could) you\b|^do you (?:understand|know how to)\b", message, re.I)
    search_message = _normalize_search_request(message)
    if capability and search_message == message:
        return None
    if "交叉商損失" in message:
        _, definition = _technical_definition("什麼是交叉熵損失", lang="zh")
        return "偵測到可能的名詞錯字，明示假設並提供條件式解釋", (
            "你可能指的是「交叉熵損失（cross-entropy loss）」，但我還不能確定你的原意。若是，以下是這個名詞的解釋；若不是，請提供完整名詞或使用情境。\n" + definition
        )

    definition_request = _is_definition_request(message)
    clock = _clock_reply(message, lang)
    if clock is not None:
        return "詢問目前時間或日期，讀取這台電腦的時鐘", clock

    if not definition_request or re.match(r"what(?:'s| is) the (?:weather|temperature|forecast)\b", message, re.I):
        weather_reply = _weather_reply(message, lang)
        if weather_reply is not None:
            return weather_reply

    if lang == "zh" and not definition_request:
        outlook = _stock_outlook(message)
        if outlook is not None:
            return "詢問股市的可能走向：整理 Google News 的新聞標題，個股再加上自己訓練的價量模型", outlook

    stock_match = _STOCK_KEYWORD.search(message)
    if stock_match and not definition_request and not re.search(r"投資|你懂|你會|搜尋|新聞", message):
        reason = f'偵測到關鍵字「{stock_match.group()}」，查詢台灣證交所（TWSE）即時行情 API'
        try:
            return reason, get_taiex()
        except (requests.RequestException, ValueError, TypeError):
            return reason, "抱歉，台股行情查詢暫時失敗，請稍後再試。"

    image_source = _image_source_if_requested(message)
    if image_source is not None and public:
        return "公開版不讀訊息裡的圖片路徑或網址", _bilingual(
            lang, "請到「影像辨識」頁面放上照片，我就能幫你看。", "Please add the photo on the image page and I will take a look.")
    if image_source is not None:
        reason = f'偵測到圖片辨識請求，來源「{image_source}」，呼叫本機 YOLO 模型（web/backend/detector.py）'
        return reason, recognize_image(image_source, lang=lang)

    video_query = _video_query_if_requested(message)
    if video_query is not None:
        reason = f'偵測到影片搜尋請求，查詢主題「{video_query}」，查詢 YouTube 搜尋結果'
        result = youtube_search(video_query, lang=lang)
        not_found = _bilingual(
            lang, f"抱歉，沒有找到「{video_query}」的相關影片。", f'Sorry, no videos found for "{video_query}".'
        )
        return reason, (result or not_found)

    command_key = None if public else terminal_exec.detect_command(message)
    if command_key is not None:
        argv, _timeout = terminal_exec.WHITELISTED_COMMANDS[command_key]
        cmd_display = " ".join(argv)
        reason = (f'偵測到指令執行請求，比對到白名單指令「{command_key}」'
                   f'（固定內建指令，非使用者輸入直接執行），實際執行 `{cmd_display}`')
        returncode, stdout, stderr = terminal_exec.run_command(command_key)
        if returncode is None:
            return reason, _bilingual(lang, f"指令執行失敗：{stderr}", f"Command execution failed: {stderr}")
        body = stdout.strip() or _bilingual(lang, "（沒有任何輸出）", "(no output)")
        reply = f"```\n{body}\n```"
        if returncode != 0:
            reply += "\n" + _bilingual(lang, f"（結束碼 {returncode}，指令可能執行失敗）",
                                        f"(exit code {returncode}, the command may have failed)")
        if stderr.strip():
            reply += f"\n{_bilingual(lang, '錯誤輸出', 'stderr')}：\n```\n{stderr.strip()}\n```"
        return reason, reply

    if not public and terminal_exec.looks_like_execution_request(message):
        reason = "偵測到指令執行請求，但沒有比對到白名單裡的任何指令"
        available = "、".join(sorted(terminal_exec.WHITELISTED_COMMANDS))
        reply = _bilingual(
            lang,
            f"這個指令不在白名單內，基於安全考量已拒絕執行。目前可用的白名單指令：{available}。",
            f"That command isn't whitelisted, so it was refused for safety. Available commands: {available}.",
        )
        return reason, reply

    if _is_solve_last_request(message):
        if _last_quiz_problem is None:
            reason = "偵測到「解題」請求，但目前沒有已出的題目"
            return reason, "目前還沒有出過題目，請先輸入「出一題微積分／數學／邏輯／英文」之類的指令。"
        reason = f'偵測到「解題」請求，公佈上一題答案，主題「{_last_quiz_problem["topic_zh"]}」'
        heading = f'sinco {_quiz_domain_label(_last_quiz_problem["topic"])}出題：{_last_quiz_problem["topic_zh"]}'
        return reason, calculus_generator.format_problem(_last_quiz_problem, heading=heading)

    writing_submission = _writing_submission_if_requested(message)
    if writing_submission is not None:
        if _last_quiz_problem is None or _last_quiz_problem.get("topic") not in english_writing.GENERATORS:
            reason = "偵測到批改請求，但目前沒有正在進行的英文寫作題目"
            return reason, _bilingual(
                lang,
                "目前沒有正在進行的英文寫作題目，請先輸入「出一題英文文法／詞彙／作文」。",
                'There is no English-writing question in progress. Try "quiz me on grammar/vocabulary/essay" first.',
            )
        if not writing_submission:
            reason = "偵測到批改請求，但沒有附上要批改的答案內容"
            return reason, _bilingual(
                lang, "請在「批改：」後面附上你的答案內容。",
                'Please include your answer text after "check my answer:".',
            )
        result = english_writing.check_answer(_last_quiz_problem, writing_submission)
        reason = (
            f'偵測到批改請求，主題「{_last_quiz_problem["topic_zh"]}」，'
            f'呼叫 english_writing 規則式檢查使用者提交的答案（非模型評分）'
        )
        return reason, english_writing.format_feedback(result)

    calculus_topic = _calculus_topic_if_requested(message)
    if calculus_topic is not None:
        problem = calculus_generator.generate_problem(topic=calculus_topic)
        _last_quiz_problem = problem
        reason = (
            f'偵測到出題請求，主題「{problem["topic_zh"]}」，'
            f'呼叫 calculus_generator 即時運算產生新題目（sympy，非模型記憶）'
        )
        heading = f'sinco 微積分出題：{problem["topic_zh"]}'
        return reason, calculus_generator.format_question(problem, heading=heading)

    math_topic = _math_word_problem_topic_if_requested(message)
    if math_topic is not None:
        problem = word_problem_generator.generate_problem(topic=math_topic)
        _last_quiz_problem = problem
        reason = (
            f'偵測到數學應用題出題請求，主題「{problem["topic_zh"]}」，'
            f'呼叫 word_problem_generator 即時運算產生新題目（純 Python 算術，非模型記憶）'
        )
        heading = f'sinco 數學應用題出題：{problem["topic_zh"]}'
        return reason, calculus_generator.format_question(problem, heading=heading)

    logic_topic = _logic_topic_if_requested(message)
    if logic_topic is not None:
        problem = logic_reasoning_generator.generate_problem(topic=logic_topic)
        _last_quiz_problem = problem
        reason = (
            f'偵測到邏輯推理出題請求，主題「{problem["topic_zh"]}」，'
            f'呼叫 logic_reasoning_generator 即時規則推理產生新題目（決定性規則評估，非模型記憶）'
        )
        heading = f'sinco 邏輯推理出題：{problem["topic_zh"]}'
        return reason, calculus_generator.format_question(problem, heading=heading)

    english_writing_topic = _english_writing_topic_if_requested(message)
    if english_writing_topic is not None:
        problem = english_writing.generate_problem(topic=english_writing_topic)
        _last_quiz_problem = problem
        reason = (
            f'偵測到英文寫作出題請求，主題「{problem["topic_zh"]}」，'
            f'呼叫 english_writing 產生題目（規則式題庫，非模型記憶）'
        )
        heading = f'sinco 英文寫作出題：{problem["topic_zh"]}'
        return reason, calculus_generator.format_question(problem, heading=heading)

    try:
        solved = calculus_solver.parse_and_solve(message)
    except calculus_solver.SolveError as exc:
        reason = "偵測到解題請求，但 sympy 無法求出封閉形式的解"
        return reason, _bilingual(
            lang,
            f"看得懂這題，但 sinco（sympy）目前算不出封閉形式的解：{exc}。可以換一題試試。",
            f"I understood the problem, but sinco (sympy) couldn't find a closed-form solution: {exc}. Try a different one.",
        )
    if solved is not None:
        _last_quiz_problem = solved
        reason = f'偵測到自由輸入的解題請求，主題「{solved["topic_zh"]}」，呼叫 calculus_solver 解析並用 sympy 計算'
        return reason, calculus_generator.format_problem(solved, heading=f"sinco 解題：{solved['topic_zh']}")

    if _ABOUT_THIS_CHAT.search(message):
        return None
    stripped_message = _strip_leading_filler(search_message)
    stripped_message = re.sub(r"^(?:please\s+)?explain\s+", "what is ", stripped_message, flags=re.I)
    stripped_message = re.sub(r"^(?:名詞解釋|請解釋|解釋一下|解釋)\s*[:：]?\s*", "什麼是", stripped_message)
    stripped_message = stripped_message.replace("什麼是什麼是", "什麼是")
    technical = _technical_definition(stripped_message, lang)
    if technical:
        return technical
    for pattern in _SEARCH_PATTERNS:
        m = pattern.match(stripped_message)
        if not m:
            continue
        subject = m.group(1).strip().strip("的?？!！")
        if not subject or subject.lower() in _SELF_REFERENCE:
            return None
        fresh = bool(re.search(r"搜尋|search|查詢|上網|最新|新聞|today|latest|news", message, re.I))
        result, source = _lookup(subject, lang=lang, fresh=True) if fresh else _lookup(subject, lang=lang, question=message)
        reason = f'比對到搜尋句型，查詢主題「{subject}」，查詢 {_SOURCE_LABELS[source]}'
        # 會過期的內容（新聞、價格）與多網頁摘錄不能拿去當訓練資料背起來
        if result is not None and not fresh and not public and source != "general_search":
            auto_learn.save_candidate(prompt=message, reply=result, topic=subject, source=source)
        not_found = _bilingual(
            lang, f"目前無法取得「{subject}」的可靠網路資料（可能是連線失敗、網站驗證或查無結果）。", f'I could not get reliable web results for "{subject}". The site may be unavailable or have no results.'
        )
        return reason, (_with_more_sources(result, source, message, lang) if result else not_found)

    # 上面都沒比對到、也還不是死心的時候：試著把這句話當成「問 sinco 知不知道
    # X」的隱含查詢句型，而不是直接讓死記式聊天模型硬答一句文不對題的內容。
    # 找不到可靠資料時直接回報失敗，避免落回一般模型生成不相關答案。
    if not _is_known_trained_prompt(message):
        for pattern in _KNOWLEDGE_QUESTION_PATTERNS:
            m = pattern.match(stripped_message)
            if not m:
                continue
            subject = m.group(1).strip().strip("的?？!！")
            if not subject or subject.lower() in _SELF_REFERENCE:
                continue
            result, source = _lookup(subject, lang=lang, question=message)
            if result is None:
                return "知識查詢沒有取得可靠資料", _bilingual(lang, f"目前無法取得「{subject}」的可靠網路資料（可能是連線失敗、網站驗證或查無結果）。請補充背景或稍後重試。", f'I could not get reliable web results for "{subject}". The site may be unavailable or have no results. Please add context or try later.')
            reason = f'沒有比對到現成訓練回覆，判斷為知識詢問句型，主題「{subject}」，自動查詢 {_SOURCE_LABELS[source]}'
            if not public and source != "general_search":
                auto_learn.save_candidate(prompt=message, reply=result, topic=subject, source=source)
                reason += " 並存為候選訓練資料（/learn 審核）"
            return reason, _with_more_sources(result, source, message, lang)

    return None
