"""判斷提問語言，讓固定字串用同一種語言回覆（繁體中文／美式英文）。"""
import re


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
