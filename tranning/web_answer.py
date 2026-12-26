"""web_answer.py — 上網查資料並整理成附來源的回答（不使用任何 AI 模型或 API 金鑰）。

流程：build_query() 整理查詢字 → search() 同時問多個公開來源 → 讀前幾名網頁
→ 切句、用 BM25＋問題類型挑出最能回答問題的句子 → answer() 附上來源網址。

答案是「從網頁原文摘出來的句子」，不是模型生成，所以不會編造內容；但網頁本身
可能是錯的，也可能挑錯句子，因此一律附來源。查不到就回傳 None，由呼叫端明說。

安全：搜尋結果的網址是外部資料，fetch_page() 只連公開 IP（含每一次轉址），避免
網頁版後端被引導去讀內部網路；大小、時間、頁數都有上限。
"""
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import lru_cache

import requests
from bs4 import BeautifulSoup
from urllib3.exceptions import HTTPError

from fine_segmenter import canonical, canonical_char
from url_display import source_link

# 誠實標示自己是誰：維基百科對假冒瀏覽器的通用標頭限流更嚴
HEADERS = {"User-Agent": "sinco-AI-module/1.0 (local desktop app; no contact URL)", "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}
TIMEOUT = (4, 6)
PAGE_SECONDS = 8          # 單頁讀取總時間上限，避免對方一次只吐幾個 byte 拖住回覆
MAX_BYTES = 2 * 1024 * 1024
MAX_PAGES = 3
MAX_REDIRECTS = 4
CACHE_SECONDS = 600
MIN_COVERAGE = 0.34       # 搜尋結果至少要含這麼多比例的查詢詞，否則視為無關
_CJK = r"㐀-鿿"

# --- 查詢字整理 -------------------------------------------------------------
_LEAD = re.compile(
    r"^(?:(?:那麼|那(?!不勒斯|霸|斯達克|英|威)|想?請問(?:一下)?|所以|欸|誒|嗯|話說|對了|順便問(?:一下)?|聽說|有誰知道|有沒有人知道|你知道|你曉得|"
    r"(?:我)?想(?:要)?(?:知道|了解|問)(?:一下)?|(?:可以|能不能|能|麻煩|請)?幫我(?:上網)?(?:找找看|找找|找一下|找|查一下|查詢|查|看一下|看看|看|搜尋)|"
    r"請(?![假教客求款願帖柬])|麻煩(?!的|製造)|上網(?:搜尋|查詢|查一下|查)|搜尋|查詢|查一下|介紹一下|介紹|說說|"
    r"(?:please|can you|could you|do you know|tell me about|tell me|i want to know|search for|look up|find out)\b|search (?!engine|party|warrant)|find (?!my\b))[\s,，:：]*)+",
    re.I)
_TAIL = re.compile(r"(?:[,，]?\s*(?:是真的嗎|對不對|對吧|你知道嗎|可以告訴我嗎|謝謝|please|thanks|thank you)|[啊呢呀喔哦耶嗎啦]|(?<![酒網貼球])吧)+$", re.I)
_FRESH = re.compile(r"最新|最近|現在|目前|今天|今日|昨天|昨晚|明天|今年|去年|明年|本週|這週|本月|這個月|新聞|消息|剛剛|股價|匯率|價格|多少錢|這期|這屆|"
                    r"\b(?:latest|recent|recently|today|tonight|yesterday|tomorrow|now|current|currently|news|this (?:week|month|year)|price)\b", re.I)
_NEWS = re.compile(r"新聞|消息|最近|昨天|昨晚|今天|誰贏|比數|(?:有沒有|又|剛剛|這次).*(?:地震|颱風)|颱風.*來|\b(?:news|latest|yesterday|today|this week|happened)\b", re.I)
_PRONOUN = re.compile(r"他們|她們|它們|牠們|(?<![其吉利])他(?![人國鄉])|她|它|牠|這個人|那個人|這家|那家|這部|那部|\b(?:he|she|(?-i:(?!IT\b))it|they|him|his|her|their|its)\b", re.I)


def refuses_search(message: str) -> bool:
    return bool(re.search(r"(?:不要|(?<![分特性識差個])別|不用|不必|先別|不需要)(?:再|幫我|去|給我)*(?:上網|搜尋|查)|(?:don'?t|do not|no need to|without) (?:search|look|google|brows)", message, re.I))


_QUESTION = re.compile(r"[?？]|呢|嗎|誰|什麼|多少|幾|哪|怎|為何|何時|有沒有|是不是|\b(?:who|what|when|where|why|how|which|is|are|did|does|do)\b", re.I)
_ELLIPSIS = re.compile(r"^(?:那(?!不勒斯|霸|斯達克|英|威)麼?|(?:and |so )?(?:what|how) about\b|and\b)", re.I)


def is_followup(message: str) -> bool:
    """要有「承接上一題」的樣子，而且本身是在問問題（「那很可惜」不算）。"""
    text = message.strip()
    return bool((_PRONOUN.search(text) or _ELLIPSIS.match(text)) and _QUESTION.search(text))


def is_fresh(message: str) -> bool:
    return bool(_FRESH.search(message))


def _strip(message: str) -> str:
    text = unicodedata.normalize("NFKC", message[:400]).strip(" ?!。.,、~\n\t")
    core = _LEAD.sub("", text).strip(" ,，")
    core = _TAIL.sub("", core).strip(" ,，?")
    return core or text


_TIME_WORD = re.compile(r"今天|明天|後天|昨天|今年|去年|明年|前年|這週|下週|上週|這個月|下個月|上個月|現在")
_ASKED = re.compile(r"(?<=.)(?:現在|目前)?的?(?:是誰|是什麼|在哪|有多|多少|幾|什麼時候|何時|怎麼|為什麼|"
                    r"匯率|股價|價格|票價|天氣|人口|首都|面積|海拔|的).*$")


def _split_question(text: str) -> tuple[str, str]:
    """「玉山有多高」→（玉山, 有多高）；找不到問法時第二項是空字串。"""
    match = _ASKED.search(text)
    return (text[:match.start()], match.group()) if match else (text, "")


def previous_question(history) -> str:
    """上一句使用者的話；它自己也是追問時先補完整，連問三題才不會掉了主題。"""
    question = ""
    for i, turn in enumerate(history[-6:]):
        question = resolve_followup(str(turn[0]), [(question, "")] if i else None)
    return question


def resolve_followup(message: str, history) -> str:
    """把追問補成完整問題；只看上一句使用者的話，不從回答裡猜人名。"""
    if not history or not is_followup(message):
        return message
    previous = _strip(_PRONOUN.sub("", previous_question(history)))
    if not 2 <= len(previous) <= 60:
        return message
    rest = _strip(re.sub(r"^(?:and |so )?(?:what|how) about\s+|^and\s+", "", message.strip(), flags=re.I))
    if not re.search(f"[{_CJK}]", previous):  # how tall is Mount Fuji → what about Everest
        english = re.match(r"(.*\b(?:is|are|was|were|of|in|for)(?: the)?\s+)(.+)", previous, re.I)
        if _PRONOUN.search(rest):
            return f"{_PRONOUN.sub('', rest).strip()} {english.group(2) if english else previous}"
        return f"{english.group(1)}{rest}" if english else f"{previous} {rest}"
    subject, asked = _split_question(previous)
    if _PRONOUN.search(rest):  # 輝達執行長是誰 → 那他幾歲
        return f"{subject.strip()} {_PRONOUN.sub('', rest).strip()}"
    if _TIME_WORD.fullmatch(rest):  # 台北天氣如何 → 那明天呢；今年冠軍是誰 → 那去年呢
        if _TIME_WORD.search(previous):
            return _TIME_WORD.sub(rest, previous, count=1)
        return f"{subject}{rest}{asked}"
    if re.match(r"什麼|誰|哪|多少|幾|怎|為|何時|有多", rest):  # iPhone 17 多少錢 → 那什麼時候上市
        return f"{subject.strip()} {rest}"
    kept = _TIME_WORD.search(subject)  # 高雄明天天氣 → 那台南呢，要留住「明天」
    return rest + (kept.group() if kept and kept.group() not in rest else "") + asked if asked and len(rest) <= 12 else message


def _zh_date(day: datetime) -> str:
    return f"{day.year}年{day.month}月{day.day}日"  # 沒寫年份會查到去年同一天


def build_query(message: str, history=None, now: datetime | None = None) -> str:
    """去掉口語贅字、把相對日期換成實際日期，代名詞追問時補上前一題的主題。"""
    now = now or datetime.now()
    query = _strip(resolve_followup(message, history))
    yesterday, tomorrow = now - timedelta(days=1), now + timedelta(days=1)
    if re.search(f"[{_CJK}]", query):
        for word, value in (("今年", f"{now.year}年"), ("去年", f"{now.year - 1}年"), ("明年", f"{now.year + 1}年"),
                            ("昨天", _zh_date(yesterday)), ("昨晚", _zh_date(yesterday)),
                            ("明天", _zh_date(tomorrow))):
            query = query.replace(word, value)
    else:
        query = re.sub(r"\bthis year\b", str(now.year), query, flags=re.I)
        query = re.sub(r"\blast year\b", str(now.year - 1), query, flags=re.I)
        query = re.sub(r"\byesterday\b", yesterday.strftime("%B %d %Y"), query, flags=re.I)
    return " ".join(query.split())[:160]


# --- 詞面比對：中文用雙字組，英文用單字 ---------------------------------------
_STOP = set("a an the of in on at to for and or is are was were be been do does did what who whom whose when where which why how "
            "many much long far old tall can could would should i you my your me it its this that with by from there have has had "
            "about tell please latest news".split())
_ZH_FUNCTION = re.compile(r"是不是|為什麼|為何|什麼時候|什麼|甚麼|怎麼樣|怎麼|如何|哪一年|哪一|哪裡|哪位|哪個|哪家|哪些|哪|誰|多少|幾|請問|是否|有沒有|"
                          r"要來|來了|現在|目前|今天|最近|最新|新聞|消息|的|了|嗎|呢|是|在|有|會|要|被|和|與|跟")
# 常見簡繁差異字：只供比對，不改動顯示的原文


def _fold(text: str) -> str:
    """比對用：全半形、大小寫、繁簡視為相同（沒裝 opencc 時繁簡不互通）。"""
    return canonical(unicodedata.normalize("NFKC", text)).casefold()


_ZH_FUNCTION_FOLDED = re.compile(_fold(_ZH_FUNCTION.pattern))


def _fold_pattern(pattern: str) -> str:
    """正規表示式也轉成比對字形；跳脫碼（\\d、\\b）的大小寫不能動，所以只轉漢字與英文單字。"""
    return re.sub(r"(?<!\\)[A-Z]", lambda m: m.group().lower(), canonical(pattern))


_SAME_WORD = {"won": "win", "winner": "win", "winning": "win", "wrote": "write", "written": "write", "author": "write",
              "invented": "invent", "inventor": "invent", "born": "birth", "costs": "cost"}


def terms(text: str, is_query: bool = False) -> list[str]:
    text = _fold(text)
    if is_query:
        text = _ZH_FUNCTION_FOLDED.sub(" ", text)
    words = [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text) if w not in _STOP]
    words = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    for run in re.findall(f"[{_CJK}]+", text):
        words += [run[i:i + 2] for i in range(len(run) - 1)] or ([run] if is_query else [])
    return [_SAME_WORD.get(w, w) for w in words]


def coverage(query: str, text: str) -> float:
    """查詢詞有多少比例出現在 text（0~1）。"""
    wanted = set(terms(query, is_query=True))
    # 日期幾乎每則新聞都有，不能靠它算相關（曾把港足當成 NBA 結果）
    wanted = {w for w in wanted if not w.isdigit() and w not in "年月日"} or wanted
    if not wanted:
        return 0.0
    folded = _fold(text)
    found = set(terms(text))
    score = sum(w in found or w in folded for w in wanted) / len(wanted)
    # 中文問句夾的英文（NBA、iPhone）通常就是主題，沒出現就不算相關
    names = [w for w in wanted if w.isascii() and not w.isdigit()]
    if re.search(f"[{_CJK}]", query) and names and not any(w in folded for w in names):
        return score * 0.4
    return score


# --- 安全抓取 -----------------------------------------------------------------
# NAT64 與 6to4 位址裡面可以包著 127.0.0.1 之類的內部位址
_TUNNELS = tuple(ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16"))


def _public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast and not any(ip.version == n.version and ip in n for n in _TUNNELS)


def _public_url(url: str) -> bool:
    """只允許連到公開 IP 的 http(s) 網址。無法防 DNS 在檢查後才改指向的情況。"""
    try:
        parsed = urllib.parse.urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not host or parsed.username or port not in (None, 80, 443):
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        # 走代理伺服器時本機可能沒有 DNS，由代理解析；裸主機名與 IP 仍然拒絕
        return bool(requests.utils.get_environ_proxies(url)) and bool(re.search(r"\.[a-z]{2,}$", host, re.I)) \
            and not host.lower().endswith((".local", ".internal", ".localhost", ".lan", ".corp", ".home", ".intranet", ".private", ".arpa"))
    return bool(addresses) and all(_public_ip(a.split("%")[0]) for a in addresses)


def _get(url: str, params=None, limit: int = MAX_BYTES, types: tuple = ()) -> requests.Response | None:
    """串流讀取並限制大小與總時間；回傳的 Response 內容放在 _content。"""
    deadline = time.monotonic() + PAGE_SECONDS
    with requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT, stream=True, allow_redirects=False) as resp:
        if resp.is_redirect:
            return resp
        resp.raise_for_status()
        if types and not any(t in resp.headers.get("Content-Type", "").lower() for t in types):
            return None
        body = bytearray()
        # read1 有多少拿多少；iter_content 會等湊滿一塊，慢速伺服器能讓總時限失效
        while len(body) < limit and time.monotonic() < deadline:
            chunk = resp.raw.read1(16384, decode_content=True)
            if not chunk:
                break
            body += chunk
        resp._content = bytes(body[:limit])
        return resp


def _fetch_provider(url: str, params: dict) -> bytes:
    """搜尋來源是寫死的網域；轉址最多跟一次。"""
    resp = _get(url, params)
    if resp is not None and resp.is_redirect:
        target = urllib.parse.urljoin(resp.url, resp.headers["Location"])
        resp = _get(target) if _public_url(target) else None
    return resp.content if resp is not None and not resp.is_redirect else b""


def fetch_page(url: str) -> str | None:
    """回傳網頁的段落文字（一段一行）；任何失敗都回傳 None。"""
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if not _public_url(url):
                return None
            resp = _get(url, types=("html",))
            if resp is None:
                return None
            if not resp.is_redirect:
                break
            url = urllib.parse.urljoin(url, resp.headers.get("Location", ""))
        else:
            return None
    except (requests.RequestException, HTTPError, OSError, ValueError):
        return None
    # 交給 BeautifulSoup 依 HTTP 標頭／meta 判斷編碼，Big5、GBK 網頁才不會變亂碼
    header = re.search(r"charset=([\w-]+)", resp.headers.get("Content-Type", ""), re.I)
    return page_text(resp.content, header.group(1) if header else None)


def page_text(html: bytes, encoding: str | None = None) -> str | None:
    try:
        soup = BeautifulSoup(html, "html.parser", from_encoding=encoding)
    except (LookupError, RecursionError):
        return None
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form", "aside", "svg", "button", "select", "template"]):
        tag.decompose()
    for tag in soup.select("[hidden], [aria-hidden=true], .mw-editsection, sup.reference"):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    if len(root.get_text()) < 200:
        root = soup.body or soup
    for tag in root.find_all(["p", "li", "br", "div", "tr", "h1", "h2", "h3", "h4", "section", "dd", "dt"]):
        tag.insert_after("\n")
    for tag in root.find_all(["td", "th"]):
        tag.insert_after(" ")
    lines = (" ".join(line.split()) for line in root.get_text().split("\n"))
    text = "\n".join(line for line in lines if len(line) >= 6)
    return text[:60000] or None


# --- 搜尋來源：各自回傳 [{title, snippet, url, date?}] ---------------------------
def _plain(html: str) -> str:
    return " ".join(BeautifulSoup(html or "", "html.parser").get_text(" ").split())


class SourceRefused(RuntimeError):
    pass


def _duckduckgo(query: str, lang: str) -> list[dict]:
    soup = BeautifulSoup(_fetch_provider("https://html.duckduckgo.com/html/", {
        "q": query, "kl": "us-en" if lang == "en" else "tw-tzh"}), "html.parser")
    if soup.select_one("#challenge-form, #anomaly-modal, .anomaly-modal"):
        raise SourceRefused("要求真人驗證")  # 不繞過，改用其他來源
    found = []
    for item in soup.select(".result:not(.result--ad)"):
        anchor, snippet = item.select_one("a.result__a"), item.select_one(".result__snippet")
        if not anchor:
            continue
        url = urllib.parse.urljoin("https://duckduckgo.com", anchor.get("href", ""))
        url = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("uddg", [url])[0]
        found.append({"title": anchor.get_text(" ", strip=True), "url": url,
                      "snippet": snippet.get_text(" ", strip=True) if snippet else ""})
    return found


def _rss(content: bytes) -> list[dict]:
    if b"<!DOCTYPE" in content[:2000] or b"<!ENTITY" in content:
        return []
    found = []
    for item in ET.fromstring(content).findall("./channel/item"):
        entry = {"title": _plain(item.findtext("title")), "url": (item.findtext("link") or "").strip(),
                 "snippet": _plain(item.findtext("description"))}
        try:
            entry["date"] = parsedate_to_datetime(item.findtext("pubDate") or "").strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        found.append(entry)
    return found


def _bing(query: str, lang: str) -> list[dict]:
    # 不要帶 mkt／setlang：實測 2026-12-26 加了之後會回傳跟查詢無關的內容
    results = _rss(_fetch_provider("https://www.bing.com/search", {"q": query, "format": "rss"}))
    for r in results:  # Bing 的 pubDate 是收錄時間，不是文章日期，顯示出來會誤導
        r.pop("date", None)
    return results


def _serper(query: str, lang: str) -> list[dict]:
    """使用者自己設了 SERPER_API_KEY 才會用；只取 Google 索引，不是 AI。"""
    resp = requests.post("https://google.serper.dev/search", timeout=TIMEOUT,
                         headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
                         json={"q": query, "num": 6, **({"hl": "en", "gl": "us"} if lang == "en" else {"hl": "zh-tw", "gl": "tw"})})
    resp.raise_for_status()
    return [{"title": str(r.get("title", "")), "snippet": str(r.get("snippet", "")), "url": str(r.get("link", ""))}
            for r in resp.json().get("organic") or [] if isinstance(r, dict)]


def _google_news(query: str, lang: str) -> list[dict]:
    locale = {"hl": "en-US", "gl": "US", "ceid": "US:en"} if lang == "en" else {"hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"}
    # 先找一週內，再找三個月內，最後才不限時間；否則「今天金價」會查到半年前的標題
    results: list[dict] = []
    for window in (" when:7d", " when:90d", ""):
        results = [r for r in _rss(_fetch_provider("https://news.google.com/rss/search", {"q": query + window, **locale}))
                   if coverage(query, r["title"]) >= MIN_COVERAGE][:8]
        if results:
            break
    return [{**r, "snippet": "", "news": True} for r in results]  # description 只是標題的重複


def _wikipedia(query: str, lang: str) -> list[dict]:
    host = "en.wikipedia.org" if lang == "en" else "zh.wikipedia.org"
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 3,
              "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": 3, "inprop": "url", "redirects": 1}
    if lang != "en":
        params["variant"] = "zh-tw"
    data = json.loads(_fetch_provider(f"https://{host}/w/api.php", params) or b"{}")
    pages = sorted(((data.get("query") or {}).get("pages") or {}).values(), key=lambda p: p.get("index", 9))
    return [{"title": p.get("title", ""), "snippet": (p.get("extract") or "")[:1500], "url": p.get("fullurl", "")} for p in pages]


PROVIDERS = {"DuckDuckGo": _duckduckgo, "Bing": _bing, "Wikipedia": _wikipedia, "Google News": _google_news}
if os.environ.get("SERPER_API_KEY"):
    PROVIDERS = {"Google（Serper）": _serper, **PROVIDERS}


def _gather(jobs: dict, seconds: float) -> dict:
    """同時執行，逾時的直接放棄；單一來源壞掉不影響其他來源。"""
    pool = ThreadPoolExecutor(max_workers=max(1, len(jobs)))
    futures = {pool.submit(job): name for name, job in jobs.items()}
    done, _ = wait(futures, timeout=seconds)
    pool.shutdown(wait=False, cancel_futures=True)
    results = {}
    for future in done:
        try:
            results[futures[future]] = future.result()
        except Exception as exc:  # 外部資料格式不可預期；失敗＝這個來源沒有結果
            results[futures[future]] = exc
    return results


def _why(result) -> str | None:
    """來源為什麼沒資料，寫進處理經過，方便在自己的電腦上查問題。"""
    if isinstance(result, SourceRefused):
        return str(result)
    code = getattr(getattr(result, "response", None), "status_code", None)
    if code is not None:
        return "請求太頻繁，暫時被限制" if code == 429 else f"HTTP {code}"
    return "連線失敗" if isinstance(result, (requests.RequestException, OSError)) else type(result).__name__


def _page_key(url: str) -> tuple[str, str, str]:
    """同一個網頁的不同網址得到同一個值。

    中文維基的 /zh-tw/條目、/wiki/條目、手機版網域是同一篇文章，只差繁簡轉換。
    """
    parts = urllib.parse.urlsplit(url)
    host, path, query = parts.netloc.lower().removeprefix("www."), parts.path.rstrip("/"), parts.query
    if host.endswith(".wikipedia.org"):
        host = host.replace(".m.wikipedia.org", ".wikipedia.org")
        article = re.fullmatch(r"/(?:wiki|zh(?:-[a-z]+)?)/(.+)", path, re.I)
        if article:
            query = "&".join(q for q in query.split("&") if not q.startswith("variant="))
            path = "/wiki/" + _fold(urllib.parse.unquote(article[1]).replace("_", " "))
    return host, path, query


def search(query: str, lang: str = "zh", news: bool = False, limit: int = 6, problems: dict | None = None) -> list[dict]:
    """問所有來源、去重、依查詢詞覆蓋率排序；明顯無關的結果直接丟掉。

    新聞標題平常只給新聞類問題用；其他來源全部落空時才拿來當備援。
    """
    names = [n for n in PROVIDERS if not (news and n == "Wikipedia")]  # 百科回答不了「最近」「昨天」
    gathered = _gather({n: (lambda n=n: PROVIDERS[n](query, lang)) for n in names}, seconds=10)
    ranked, seen, hosts = [], set(), Counter()
    for name in names:
        result = gathered.get(name, TimeoutError())
        if isinstance(result, Exception):
            if problems is not None:
                problems[name] = "逾時" if isinstance(result, TimeoutError) else _why(result)
            gathered[name] = []
    for name in names:
        for rank, item in enumerate(gathered.get(name) or []):
            url = item.get("url", "")
            if not url.startswith(("http://", "https://")) or not source_link(url):
                continue
            cover = coverage(query, f"{item['title']} {item['snippet']}")
            if cover >= MIN_COVERAGE:
                ranked.append({**item, "provider": name, "score": cover + 0.25 / (rank + 1)
                               + (0.15 if item.get("news") else 0)})
    if not news and any(not r.get("news") for r in ranked):
        ranked = [r for r in ranked if not r.get("news")]
    results = []
    for item in sorted(ranked, key=lambda r: -r["score"]):
        key, title = _page_key(item["url"]), _fold(item["title"])
        if key in seen or title in seen or hosts[key[0]] >= (4 if item.get("news") else 2):
            continue
        seen.update((key, title))
        hosts[key[0]] += 1
        results.append(item)
    return results[:limit]


# --- 從網頁挑出能回答問題的句子 -------------------------------------------------
_JUNK = re.compile(r"cookie|javascript|版權所有|all rights reserved|隱私權|登入|註冊|訂閱|點擊|追蹤我們|廣告|sign in|log in|subscribe|privacy policy|oldid=\d", re.I)
# 維基百科的參考文獻列，例如「^ Passmore, Jonathan; ...」，不是內文
_FOOTNOTE = re.compile(r"(?m)(?:^|(?<=[。！？]))[ \t]*[\^↑][ \t].*$")
_NUMBER = r"[\d０-９一二三四五六七八九十百千萬億兩]"
# (問題長相, 答案句子通常會有的東西, 表格／短句裡的欄位名, 加分)
_TYPES = (
    (r"多少錢|價格|售價|票價|how much|price|cost", r"(?:NT\$|US\$|\$|€|¥)\s*\d|\d[\d,.]*\s*萬?(?:元|塊|美元|美金|日圓|dollars|usd)",
     r"售價|定價|價格|票價|price", 0.45),
    (r"多高|海拔|how (?:tall|high)", r"\d[\d,.]*\s*(?:公尺|米|公分|英尺|m\b|cm\b|met(?:er|re)s?|feet|ft)", r"高度|海拔|身高|height|elevation", 0.45),
    (r"多遠|多長|距離|how (?:far|long is)", r"\d[\d,.]*\s*萬?(?:公里|公尺|km\b|miles?|kilomet)", r"距離|長度|全長|distance|length", 0.45),
    (r"什麼時候|何時|哪一年|哪年|幾年|幾月|幾號|幾點|日期|生日|\bwhen\b|what (?:time|year|date)",
     rf"{_NUMBER}+\s*(?:年|月|日|號|點|世紀|時)|\b\d{{4}}\b|\d+:\d+|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b", None, 0.2),
    (r"多少|幾|多大|多久|多重|股價|匯率|人口|熱量|how (?:many|long|old|big|much)|population",
     rf"\d|{_NUMBER}{{2,}}|{_NUMBER}(?:個|人|元|公尺|公里|歲|年|次|種)", None, 0.2),
    (r"誰|作者|執行長|總統|創辦人|冠軍|得主|\bwho\b|\bceo\b|author|president",
     r"執行長|總統|作者|創辦|發明|冠軍|獲得|擔任|\b(?:defeated|beat|won|champions?)\b|由.{2,12}(?:創|寫|發明|執導)|·|\b[A-Z][a-z]+ [A-Z][a-z]+", None, 0.2),
    (r"哪裡|在哪|何處|哪個(?:國家|城市|縣|地)|\bwhere\b", r"位於|位在|在.{1,12}(?:市|縣|省|州|國|區|島|鎮|村)|\b(?:located|in [A-Z])", None, 0.2),
    (r"為什麼|為何|原因|\bwhy\b|causes?", r"因為|由於|導致|造成|所以|因此|原因|\b(?:because|due to|caused? by)\b", None, 0.2),
    (r"什麼是|是什麼|介紹|意思|\bwhat (?:is|are)\b", r"是(?:一|指|由|位|個|種)|指的是|又稱|\b(?:is|are) (?:a|an|the)\b", None, 0.2),
)


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；])|(?<=[a-z0-9)\]]\.)\s+(?=[A-Z])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def best_passages(question: str, documents: list[str], titles: list[str] | None = None, top: int = 3) -> list[tuple[float, int, str]]:
    """回傳 [(分數, 文件編號, 句子)]。BM25 看查詢詞，前後句與標題給部分分數，再加問題類型。"""
    titles = titles or [""] * len(documents)
    wanted = list(dict.fromkeys(terms(question, is_query=True)))
    if not wanted:
        return []
    split = [[s for s in sentences(_FOOTNOTE.sub("", d)) if len(s) >= 6 and not (len(s) < 80 and _JUNK.search(s))
              and len(re.findall(r"[|｜›»]", s)) < 3] for d in documents]
    bags = [[Counter(terms(s)) for s in doc] for doc in split]
    # 單一漢字的查詢詞不在雙字組裡，直接數出現次數
    for doc, doc_bags in zip(split, bags):
        for w in (w for w in wanted if len(w) == 1):
            for s, bag in zip(doc, doc_bags):
                bag[w] = _fold(s).count(w)
    count = sum(map(len, bags)) or 1
    average = sum(sum(b.values()) for doc in bags for b in doc) / count or 1
    df = Counter(w for doc in bags for b in doc for w in wanted if b[w])
    idf = {w: math.log(1 + (count - df[w] + 0.5) / (df[w] + 0.5)) for w in wanted}
    total = sum(idf.values()) or 1
    # 句子可能是簡體，兩邊都轉成同一種字形再比
    expected = [(re.compile(_fold_pattern(answer) if "[A-Z]" not in answer else canonical(answer)),
                 field and re.compile(_fold_pattern(field)), bonus)
                for ask, answer, field, bonus in _TYPES if re.search(ask, question, re.I)][:2]
    # 問 iPhone 17 時，只提到 iPhone 16 的句子不是答案
    models = re.findall(r"([a-z]{2,})\s*(\d+)", _fold(question))
    ranked = []
    for d, (doc, doc_bags) in enumerate(zip(split, bags)):
        title = _fold(titles[d])
        whole = Counter()
        for b in doc_bags:
            whole.update(b)
        support = sum(idf[w] for w in wanted if whole[w] or w in title) / total
        base = []
        for b in doc_bags:
            size = sum(b.values())
            base.append(sum(idf[w] * b[w] * 2.2 / (b[w] + 1.2 * (0.6 + 0.4 * size / average)) for w in wanted) / total)
        for i, sentence in enumerate(doc):
            if len(sentence) < 40 and set(doc_bags[i]) <= set(wanted):
                continue  # 只是把題目重複一次的小標題
            near = max(base[i - 1] if i else 0, base[i + 1] if i + 1 < len(doc) else 0)
            folded = _fold(sentence)
            cased = canonical(sentence)
            matched = sum(bonus for e, _, bonus in expected if e.search(folded) or e.search(cased))
            specific = matched >= 0.45
            is_field = specific and len(sentence) < 40 and any(f and f.search(folded) for _, f, _ in expected)
            value = base[i] + (0.6 if specific else 0.25) * near + 0.5 * support + matched + 0.4 * is_field
            for word, number in models:
                numbers = re.findall(rf"{word}\s*(\d+)", folded)
                if numbers and number not in numbers:
                    value -= 0.8
            if sentence.endswith(("?", "？")):
                value -= 0.4  # 頁面上的「相關問題」不是答案
            if base[i] > 0 or near > (0.3 if specific else 0.5) or (is_field and support > 0.6):
                ranked.append((value, d, sentence))
    return sorted(ranked, key=lambda r: -r[0])[:top]


# --- 對外介面 -----------------------------------------------------------------
_cache: dict = {}
_cache_lock = threading.Lock()


def _display(text: str, traditional: bool, limit: int = 260) -> str:
    text = " ".join(text.split())
    if traditional:
        text = _to_traditional(text)
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _has_traditional(text: str) -> bool:
    return any(canonical_char(ch) != ch for ch in text if "一" <= ch <= "鿿")


@lru_cache(maxsize=1)
def _converter():
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    return OpenCC("s2tw")


def _to_traditional(text: str) -> str:
    # 已經有繁體字的句子不動，逐字再轉反而會改錯（例如「后」「里」）
    if _converter() is None or _has_traditional(text):
        return text
    return _converter().convert(text)


def _plain_markdown(text: str) -> str:
    """網頁文字裡的 Markdown／HTML 符號換成全形字，不會變成連結或標籤。

    不用反斜線或 &lt; 跳脫：桌面、終端機、網頁三個畫面的還原規則不同，會直接露出來。
    """
    return re.sub(r"^[#>\-+\s]+", "", text.translate(str.maketrans("<>[]*`|", "＜＞［］＊＇｜")))


def answer(message: str, history=None, lang: str = "zh", now: datetime | None = None) -> tuple[str | None, str]:
    """回傳 (附來源的回答或 None, 處理經過)。"""
    query = build_query(message, history, now)
    news = bool(_NEWS.search(message))
    # 只有明顯用簡體發問才保留簡體；「玉山有多高」這種繁簡同形的句子預設繁體
    traditional = lang == "zh" and _to_traditional(message) == message
    key = (query, lang, news, traditional)
    with _cache_lock:
        hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1], hit[2] + "（10 分鐘內查過，沿用結果）"
    problems: dict = {}
    results = search(query, lang, news, problems=problems)
    note = "；無法使用：" + "、".join(f"{name}（{why}）" for name, why in problems.items()) if problems else ""
    if not results:
        return None, f"查詢「{query}」，各來源都沒有相關結果{note}"
    # Google News 的連結是轉址頁，沒有內文可讀，只用標題
    readable = [r for r in results if not r.get("news")][:MAX_PAGES]
    pages = _gather({i: (lambda u=r["url"]: fetch_page(u)) for i, r in enumerate(readable)}, seconds=PAGE_SECONDS + 2)
    texts = [((pages.get(i) if isinstance(pages.get(i), str) else "") + "\n" + r["snippet"]).strip() for i, r in enumerate(readable)]
    question = query if len(query) >= len(_strip(message)) else message
    picked: dict[int, list[str]] = {}
    ranked = best_passages(f"{question} {message}" if history else question, texts, [r["title"] for r in readable], top=12)
    best = ranked[0][0] if ranked else 0
    for value, doc, sentence in ranked:
        chosen = picked.setdefault(doc, [])
        if value >= 0.6 * best and len(chosen) < 2 and not any(
                _fold(sentence) in _fold(c) or _fold(c) in _fold(sentence) for others in picked.values() for c in others):
            chosen.append(sentence)
    blocks = []
    for doc, chosen in picked.items():
        if chosen:
            r = readable[doc]
            chosen.sort(key=texts[doc].find)
            body = " ".join(_display(s, traditional) for s in chosen)
            # 標題放前面：網頁常常只在標題寫出人名，內文用「他」
            blocks.append(f"【{_plain_markdown(_display(r['title'], traditional, 80))}】\n{_plain_markdown(body)}\n{source_link(r['url'])}")
    headlines = []
    for r in sorted((r for r in results if r.get("news")), key=lambda r: r.get("date", ""), reverse=True):
        date = f"（{r['date']}）" if r.get("date") else ""
        # Google 新聞的網址有好幾百字，顯示成短標籤
        link = source_link(r["url"], "Open the news story" if lang == "en" else "開啟新聞")
        headlines.append(f"{_plain_markdown(_display(r['title'], traditional))}{date}\n{link}")
    quoted = bool(blocks)
    blocks = headlines[:3] + blocks if news else blocks + headlines
    if not blocks:
        return None, f"查詢「{query}」，找到 {len(results)} 筆結果，但沒有能回答問題的內容{note}"
    if quoted:
        head = "I looked this up online. These lines are quoted from the pages below:" if lang == "en" else "我上網查到以下內容（摘自各網頁原文，請以來源為準）："
    else:
        head = ("I only found these news headlines. I have not read the full stories:" if lang == "en"
                else "目前只查到這些新聞標題（沒有讀到內文，請點開確認）：")
    text = head + "\n\n" + "\n\n".join(blocks[:4])
    used = "、".join(dict.fromkeys(r["provider"] for r in results))
    trace = f"查詢「{query}」，來源 {used}，讀取 {sum(isinstance(v, str) for v in pages.values())} 個網頁{note}"
    with _cache_lock:
        if len(_cache) > 200:
            _cache.clear()
        _cache[key] = (time.monotonic(), text, trace)
    return text, trace
