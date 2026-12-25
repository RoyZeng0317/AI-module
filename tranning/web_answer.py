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

import requests
from bs4 import BeautifulSoup

from fine_segmenter import canonical, canonical_char
from url_display import markdown_label, source_link

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; sinco-bot/1.0)", "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}
TIMEOUT = (4, 6)
PAGE_SECONDS = 8          # 單頁讀取總時間上限，避免對方一次只吐幾個 byte 拖住回覆
MAX_BYTES = 2 * 1024 * 1024
MAX_PAGES = 3
MAX_REDIRECTS = 4
CACHE_SECONDS = 600
_CJK = r"㐀-鿿"

# --- 查詢字整理 -------------------------------------------------------------
_LEAD = re.compile(
    r"^(?:(?:那麼|那|想?請問(?:一下)?|所以|欸|誒|嗯|話說|對了|順便問(?:一下)?|聽說|有誰知道|有沒有人知道|你知道|你曉得|"
    r"(?:我)?想(?:要)?(?:知道|了解|問)(?:一下)?|(?:可以|能不能|能|麻煩|請)?幫我(?:上網)?(?:找找看|找找|找一下|找|查一下|查詢|查|看一下|看看|看|搜尋)|"
    r"請|麻煩|上網(?:搜尋|查詢|查一下|查)|搜尋|查詢|查一下|介紹一下|介紹|說說|"
    r"(?:please|hey|so|can you|could you|do you know|tell me about|tell me|i want to know|search for|search|look up|find out|find)\b)[\s,，:：]*)+",
    re.I)
_TAIL = re.compile(r"(?:[,，]?\s*(?:是真的嗎|對不對|對吧|你知道嗎|可以告訴我嗎|謝謝|please|thanks|thank you)|[啊呢呀喔哦耶嗎吧啦])+$", re.I)
_FRESH = re.compile(r"最新|最近|現在|目前|今天|今日|昨天|昨晚|明天|今年|去年|明年|本週|這週|本月|這個月|新聞|消息|剛剛|股價|匯率|價格|多少錢|這期|這屆|"
                    r"\b(?:latest|recent|recently|today|tonight|yesterday|tomorrow|now|current|currently|news|this (?:week|month|year)|price)\b", re.I)
_NEWS = re.compile(r"新聞|消息|最近|昨天|昨晚|今天|誰贏|比數|(?:有沒有|又|剛剛|這次).*(?:地震|颱風)|颱風.*來|\b(?:news|latest|yesterday|today|this week|happened)\b", re.I)
_PRONOUN = re.compile(r"他們|她們|它們|牠們|他|她|它|牠|這個人|那個人|這家|那家|這部|那部|\b(?:he|she|it|they|him|his|her|their|its)\b", re.I)


def refuses_search(message: str) -> bool:
    return bool(re.search(r"(?:不要|別|不用|不必|先別|不需要)(?:再|幫我|去|給我)*(?:上網|搜尋|查)|(?:don'?t|do not|no need to|without) (?:search|look|google|brows)", message, re.I))


def is_followup(message: str) -> bool:
    return bool(_PRONOUN.search(message) or re.match(r"^那", message.strip()))


def is_fresh(message: str) -> bool:
    return bool(_FRESH.search(message))


def _strip(message: str) -> str:
    text = unicodedata.normalize("NFKC", message).strip(" ?!。.,、~\n\t")
    core = _LEAD.sub("", text).strip(" ,，")
    core = _TAIL.sub("", core).strip(" ,，?")
    return core or text


def _split_question(text: str) -> tuple[str, str]:
    """「玉山有多高」→（玉山, 有多高）；找不到問法時第二項是空字串。"""
    match = re.search(r"(?<=.)(?:現在)?(?:是誰|是什麼|在哪|有多|多少|幾|什麼時候|何時|怎麼|為什麼|的)", text)
    if match:
        return text[:match.start()], text[match.start():]
    english = re.match(r"(?:who|what|where|when) (?:is|are|was|were)(?: the)? (.+)", text, re.I)
    return (english.group(1), "") if english else (text, "")


def build_query(message: str, history=None, now: datetime | None = None) -> str:
    """去掉口語贅字、把相對日期換成實際日期，代名詞追問時補上前一題的主題。"""
    now = now or datetime.now()
    query = _strip(message)
    if history and is_followup(message):
        previous = _strip(_PRONOUN.sub("", str(history[-1][0])))
        subject, asked = _split_question(previous)
        if 2 <= len(previous) <= 60:
            if _PRONOUN.search(query):  # 輝達執行長是誰 → 那他幾歲
                query = f"{subject} {_PRONOUN.sub('', query).strip()}"
            elif asked and len(query) <= 12 and not _split_question(query)[1]:  # 玉山有多高 → 那富士山呢
                query = query + asked
    yesterday, tomorrow = now - timedelta(days=1), now + timedelta(days=1)
    if re.search(f"[{_CJK}]", query):
        for word, value in (("今年", f"{now.year}年"), ("去年", f"{now.year - 1}年"), ("明年", f"{now.year + 1}年"),
                            ("昨天", f"{yesterday.month}月{yesterday.day}日"), ("昨晚", f"{yesterday.month}月{yesterday.day}日"),
                            ("明天", f"{tomorrow.month}月{tomorrow.day}日")):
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
                          r"現在|目前|今天|最近|最新|新聞|消息|的|了|嗎|呢|是|在|有|會|要|被|和|與|跟")
# 常見簡繁差異字：只供比對，不改動顯示的原文


def _fold(text: str) -> str:
    """比對用：全半形、大小寫、繁簡視為相同（沒裝 opencc 時繁簡不互通）。"""
    return canonical(unicodedata.normalize("NFKC", text)).casefold()


_ZH_FUNCTION_FOLDED = re.compile(_fold(_ZH_FUNCTION.pattern))


def terms(text: str, is_query: bool = False) -> list[str]:
    text = _fold(text)
    if is_query:
        text = _ZH_FUNCTION_FOLDED.sub(" ", text)
    words = [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text) if w not in _STOP]
    words = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    for run in re.findall(f"[{_CJK}]+", text):
        words += [run[i:i + 2] for i in range(len(run) - 1)] or ([run] if is_query else [])
    return words


def coverage(query: str, text: str) -> float:
    """查詢詞有多少比例出現在 text（0~1）。"""
    wanted = set(terms(query, is_query=True))
    if not wanted:
        return 0.0
    folded = _fold(text)
    return sum(w in folded for w in wanted) / len(wanted)


# --- 安全抓取 -----------------------------------------------------------------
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
            and not host.endswith((".local", ".internal", ".localhost"))
    return bool(addresses) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses)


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
        for chunk in resp.iter_content(16384):
            body += chunk
            if len(body) >= limit or time.monotonic() > deadline:
                break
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
    except (requests.RequestException, ValueError, UnicodeError):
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
    lines = (" ".join(line.split()) for line in root.get_text().split("\n"))
    text = "\n".join(line for line in lines if len(line) >= 6)
    return text[:60000] or None


# --- 搜尋來源：各自回傳 [{title, snippet, url, date?}] ---------------------------
def _plain(html: str) -> str:
    return " ".join(BeautifulSoup(html or "", "html.parser").get_text(" ").split())


def _duckduckgo(query: str, lang: str) -> list[dict]:
    soup = BeautifulSoup(_fetch_provider("https://html.duckduckgo.com/html/", {
        "q": query, "kl": "us-en" if lang == "en" else "tw-tzh"}), "html.parser")
    if soup.select_one("#challenge-form, #anomaly-modal, .anomaly-modal"):
        return []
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
    market = "en-US" if lang == "en" else "zh-TW"
    results = _rss(_fetch_provider("https://www.bing.com/search", {"q": query, "format": "rss", "mkt": market}))
    for r in results:  # Bing 的 pubDate 是收錄時間，不是文章日期，顯示出來會誤導
        r.pop("date", None)
    return results


def _google_news(query: str, lang: str) -> list[dict]:
    locale = {"hl": "en-US", "gl": "US", "ceid": "US:en"} if lang == "en" else {"hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"}
    results = _rss(_fetch_provider("https://news.google.com/rss/search", {"q": query, **locale}))[:8]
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
MIN_COVERAGE = 0.34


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
        except Exception:  # 外部資料格式不可預期；失敗＝這個來源沒有結果
            results[futures[future]] = None
    return results


def search(query: str, lang: str = "zh", news: bool = False, limit: int = 6) -> list[dict]:
    """問所有來源、去重、依查詢詞覆蓋率排序；明顯無關的結果直接丟掉。"""
    names = [n for n in PROVIDERS if news or n != "Google News"]
    gathered = _gather({n: (lambda n=n: PROVIDERS[n](query, lang)) for n in names}, seconds=10)
    ranked, seen, hosts = [], set(), Counter()
    for name in names:
        for rank, item in enumerate(gathered.get(name) or []):
            url = item.get("url", "")
            if not url.startswith(("http://", "https://")) or not source_link(url):
                continue
            cover = coverage(query, f"{item['title']} {item['snippet']}")
            if cover >= MIN_COVERAGE:
                ranked.append({**item, "provider": name, "score": cover + 0.25 / (rank + 1)
                               + (0.15 if item.get("news") else 0)})
    results = []
    for item in sorted(ranked, key=lambda r: -r["score"]):
        parts = urllib.parse.urlsplit(item["url"])
        key, title = (parts.netloc.removeprefix("www."), parts.path.rstrip("/"), parts.query), _fold(item["title"])
        if key in seen or title in seen or hosts[parts.netloc] >= (4 if item.get("news") else 2):
            continue
        seen.update((key, title))
        hosts[parts.netloc] += 1
        results.append(item)
    return results[:limit]


# --- 從網頁挑出能回答問題的句子 -------------------------------------------------
_JUNK = re.compile(r"cookie|javascript|版權所有|all rights reserved|隱私權|登入|註冊|訂閱|點擊|追蹤我們|廣告|sign in|log in|subscribe|privacy policy", re.I)
_NUMBER = r"[\d０-９一二三四五六七八九十百千萬億兩]"
_TYPES = (  # (問題長相, 答案句子通常會有的東西)
    (r"什麼時候|何時|哪一年|哪年|幾年|幾月|幾號|幾點|日期|生日|\bwhen\b|what (?:time|year|date)",
     rf"{_NUMBER}+\s*(?:年|月|日|號|點|世紀|時)|\b\d{{4}}\b|\d+:\d+|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"),
    (r"多少|幾|多高|多大|多遠|多長|多久|多重|價格|股價|匯率|人口|海拔|熱量|how (?:many|much|tall|far|long|old|big)|price|population",
     rf"\d|{_NUMBER}{{2,}}|{_NUMBER}(?:個|人|元|公尺|公里|歲|年|次|種)"),
    (r"誰|作者|執行長|總統|創辦人|冠軍|得主|\bwho\b|\bceo\b|author|president",
     r"執行長|總統|作者|創辦|發明|冠軍|獲得|擔任|由.{2,12}(?:創|寫|發明|執導)|·|\b[A-Z][a-z]+ [A-Z][a-z]+"),
    (r"哪裡|在哪|何處|哪個(?:國家|城市|縣|地)|\bwhere\b", r"位於|位在|在.{1,12}(?:市|縣|省|州|國|區|島|鎮|村)|\b(?:located|in [A-Z])"),
    (r"為什麼|為何|原因|\bwhy\b|causes?", r"因為|由於|導致|造成|所以|因此|原因|\b(?:because|due to|caused? by)\b"),
    (r"什麼是|是什麼|介紹|意思|\bwhat (?:is|are)\b", r"是(?:一|指|由|位|個|種)|指的是|又稱|\b(?:is|are) (?:a|an|the)\b"),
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
    split = [[s for s in sentences(d) if len(s) >= 6 and not (len(s) < 80 and _JUNK.search(s))] for d in documents]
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
    expected = [re.compile(answer, re.I if "january" in answer else 0) for ask, answer in _TYPES if re.search(ask, question, re.I)][:2]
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
            near = max(base[i - 1] if i else 0, base[i + 1] if i + 1 < len(doc) else 0)
            value = base[i] + 0.25 * near + 0.5 * support
            if base[i] > 0 or near > 0.5:
                value += 0.2 * sum(bool(e.search(sentence)) for e in expected)
            if sentence.endswith(("?", "？")):
                value -= 0.4  # 頁面上的「相關問題」不是答案
            if base[i] > 0 or near > 0.5:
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


def _to_traditional(text: str) -> str:
    try:
        from opencc import OpenCC
    except ImportError:
        return text
    if _has_traditional(text):  # 已經有繁體字，逐字再轉反而會改錯（例如「后」「里」）
        return text
    return OpenCC("s2tw").convert(text)


def answer(message: str, history=None, lang: str = "zh", now: datetime | None = None) -> tuple[str | None, str]:
    """回傳 (附來源的回答或 None, 處理經過)。"""
    query = build_query(message, history, now)
    news = bool(_NEWS.search(message))
    key = (query, lang, news)
    with _cache_lock:
        hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1], hit[2] + "（10 分鐘內查過，沿用結果）"
    results = search(query, lang, news)
    if not results:
        return None, f"查詢「{query}」，各來源都沒有相關結果"
    # Google News 的連結是轉址頁，沒有內文可讀，只用標題
    readable = [r for r in results if not r.get("news")][:MAX_PAGES]
    pages = _gather({i: (lambda u=r["url"]: fetch_page(u)) for i, r in enumerate(readable)}, seconds=PAGE_SECONDS + 2)
    texts = [((pages.get(i) or "") + "\n" + r["snippet"]).strip() for i, r in enumerate(readable)]
    question = query if len(query) >= len(_strip(message)) else message
    picked: dict[int, list[str]] = {}
    ranked = best_passages(f"{question} {message}" if history else question, texts, [r["title"] for r in readable], top=12)
    best = ranked[0][0] if ranked else 0
    for value, doc, sentence in ranked:
        chosen = picked.setdefault(doc, [])
        if value >= 0.6 * best and len(chosen) < 2 and not any(_fold(sentence) in _fold(c) or _fold(c) in _fold(sentence) for c in chosen):
            chosen.append(sentence)
    traditional = lang == "zh" and _has_traditional(message)
    blocks = []
    for doc, chosen in picked.items():
        if chosen:
            r = readable[doc]
            chosen.sort(key=texts[doc].find)
            body = " ".join(_display(s, traditional) for s in chosen)
            blocks.append(f"{markdown_label(body)}\n{markdown_label(_display(r['title'], traditional, 80))}\n{source_link(r['url'])}")
    for r in (r for r in results if r.get("news")):
        date = f"（{r['date']}）" if r.get("date") else ""
        blocks.append(f"{markdown_label(_display(r['title'], traditional))}{date}\n{source_link(r['url'])}")
    if not blocks:
        return None, f"查詢「{query}」，找到 {len(results)} 筆結果，但沒有能回答問題的內容"
    head = "I looked this up online. These lines are quoted from the pages below:" if lang == "en" else "我上網查到以下內容（摘自各網頁原文，請以來源為準）："
    text = head + "\n\n" + "\n\n".join(blocks[:4])
    used = "、".join(dict.fromkeys(r["provider"] for r in results))
    trace = f"查詢「{query}」，來源 {used}，讀取 {sum(bool(v) for v in pages.values())} 個網頁"
    with _cache_lock:
        if len(_cache) > 200:
            _cache.clear()
        _cache[key] = (time.monotonic(), text, trace)
    return text, trace
