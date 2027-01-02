"""影片搜尋：判斷「找…的影片」，並從 YouTube 搜尋結果頁取出標題與連結。"""
import json
import re
import requests
from reply_language import _bilingual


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

    def walk(node: object) -> None:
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
