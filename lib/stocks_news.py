"""蒐集最近的網路新聞，整理一檔股票偏多、偏空的理由和來源連結。僅供參考，不是投資建議。

    python lib/stocks_news.py --stock 2330            # 最近 7 天的新聞
    python lib/stocks_news.py --stock 6116 --days 14

新聞來自 Google News 的 RSS，只看標題，沒有讀內文。偏多、偏空由下面的規則判斷，沒有用任何 AI 模型。
股價漲跌的報導（漲停、重挫）說的是已經發生的事，會列出來，但不算進可能走向。
"""
import argparse
import http.client
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stocks_predict

FEED = "https://news.google.com/rss/search"
TAIPEI = timezone(timedelta(hours=8))
DAYS = 7
LINKS = 5             # 至少附這麼多個連結（新聞夠的話）
MIN_REASONS = 3       # 少於這個數量就不判斷走向
SAME_STORY = 0.45     # 兩則標題的相似度超過這個值，當成同一件事
SAME_REASON = 0.2     # 方向和理由的類別都相同時，相似度只要這麼高

# 名稱剛好也是常用詞的股票：前後接到這些字就不是在講這家公司
NOT_THIS = {"友達": (r"[朋好]", r"[到成]|以上"), "中工": (r"[學工美台臺集空其途高國心華郊手期]", r"[作業程人廠資時具讀地管]|會(?!計)")}
# 標題常拿來一起講的公司：緊接在後面的句子說的是它們，不是要查的這一檔
COMPANIES = ("台積電", "聯電", "聯發科", "鴻海", "廣達", "日月光", "矽品", "力積電", "世界先進", "南亞科", "旺宏", "華邦電", "群聯",
             "友達", "群創", "彩晶", "凌巨", "元太", "大立光", "台玻", "輝達", "超微", "英特爾", "美光", "三星", "海力士", "蘋果",
             "特斯拉", "博通", "中芯", "寶佳", "中石化", "中工")
# 論壇貼文、報價頁、排行榜不是新聞
_NOT_NEWS = re.compile(r"股市爆料同學會|個股概覽|即時報價|股價、新聞|股價走勢|折溢價|成交量TOP|排行榜|持股 - ETF|Facebook|PTT|Dcard|方格子|觀盤重點|紀念品", re.I)

_WHO = r"(?:外資|投信|法人|自營商|大戶|主力|國家隊|八大官股|官股|內資)"
_BROKER = r"(?:外資|大摩|小摩|高盛|美銀|花旗|瑞銀|里昂|野村|摩根|麥格理|法人|投顧|分析師|券商|專家|集邦|業界)"
RULES = [   # (類別, 方向, 規則)；同一類別先比對偏空，避免「營收創高後衰退」這類句子看反
    ("營運", -1, r"(?:營收|獲利|業績|盈餘|淨利|毛利率|EPS|出貨|訂單|稼動率)[^，。！？!?]{0,12}?(?:月減|年減|季減|下滑|衰退|減少|大減|腰斬|探底|新低|不如預期|低於預期|創低|縮水)|^[年月季]減"),
    ("營運", 1, r"(?:營收|獲利|業績|盈餘|淨利|毛利率|EPS|訂單|稼動率)[^，。！？!?]{0,14}?(?:月增|年增|季增|成長|新高|創高|大增|躍進|倍增|優於預期|高於預期|看旺|報喜|翻倍|滿載|衝上|衝\d|登峰|刷紀錄|締造新猷)|^[年月季]增|連虧[^，。！？!?]{0,4}?止步|(?:損益|毛利率|獲利|營運)[^，。！？!?]{0,4}?改善"),
    ("營運", -1, r"(?<!本業)轉虧(?!為盈)|由盈轉虧|虧損(?!撥補|收斂|縮小|減少|大減)|本業虧|砍單|抽單|掉單|裁員|停工|減產|財測下修|下修財測|下修展望"),
    ("營運", 1, r"(?:配息|股利)[^，。！？!?]{0,4}?(?:調高|創高|新高|加碼)|轉虧為盈|轉盈|虧轉盈|虧損(?:收斂|縮小|減少|大減)|上修財測|財測上修|上修展望|大單|(?:奪|搶|拿|獲|接)[^，。！？!?]{0,6}?(?:訂單|標案)|得標|營運[^，。！？!?]{0,4}?(?:成長|看旺|升溫)"),
    ("供需", -1, r"供過於求|產能過剩|(?:需求|景氣|市況|拉貨)[^，。！？!?]{0,6}?(?:轉弱|疲弱|疲軟|保守|下滑|降溫|放緩|趨緩|不振|急凍)|(?:報價|價格|合約價|現貨價)[^，。！？!?]{0,5}?(?:下跌|走跌|續跌|鬆動|下滑)|庫存過高"),
    ("供需", 1, r"供不應求|缺貨|缺不停|緊俏|搶產能|產能[^，。！？!?]{0,8}?(?:搶光|滿載|售罄|全滿|銷售預定)|供給吃緊|供應吃緊|(?:需求|景氣)[^，。！？!?]{0,6}?(?:強勁|暢旺|爆發|超預期|超出預期|遠超預期|熱絡|回溫|復甦|非常好|大增)|(?<!股價)(?:要漲價|再漲價|喊漲|漲價|調漲|報價上漲|報價續漲)"),
    ("分析師", -1, r"目標價[^，。！？!?]{0,10}?(?:砍|腰斬|下修|調降|下調|慘淪|降至)|(?:砍|下修|調降|下調|重砍)[^，。！？!?]{0,8}?(?:目標價|評等)|降評|評等[^，。！？!?]{0,4}?(?:遭降|調降|下調)|看淡|看空|看衰|" + _BROKER + r"[^，。！？!?]{0,6}?(?:示警|警告|喊賣)|暫不建議進場"),
    ("分析師", 1, r"目標價[^，。！？!?]{0,10}?(?:上調|調升|調高|上修|升至|上看|喊到|喊上)|(?:上調|調升|調高|上修)[^，。！？!?]{0,8}?(?:目標價|評等)|升評|重返多頭|翻多|列(?:投資)?首選|" + _BROKER + r"[^，。！？!?]{0,8}?(?:看好|看多|喊買|推薦|按讚|續抱)|目標價[^，。！？!?]{0,8}?新高|(?<!不)看好[^，。！？!?]{0,8}?(?:後市|長線|前景)|(?:後市|長線)看(?:好|俏|旺)"),
    ("法人買賣", -1, _WHO + r"[^，。！？!?買]{0,10}?(?:賣超|減碼|倒貨|狂倒|提款|狠砍|爆砍|砍|連[一二三四五六七八九十\d]*賣|大賣|出脫|調節|拋售|退款機|撤資|狙殺|出貨|狂倒)|賣超(?:股|前|第|\d)|前\s*\d+\s*大賣超|(?:淪|遭|被)[^，。！？!?]{0,4}?(?:提款機|退款機|倒貨|賣超|調節)"),
    ("法人買賣", 1, _WHO + r"[^，。！？!?賣砍]{0,10}?(?:買超|加碼|回補|掃貨|大買|狂買|連[一二三四五六七八九十\d]*買|狂掃|敲進|認錯|搶進|力挺|掃入|補貨|進場)"),
    ("風險事件", -1, r"內線交易|操縱股價|違約交割|遭(?:起訴|搜索|駭|罰|求償|告)|求償|勒索|駭客|駭入|火警|大火|爆炸|檢調|掏空(?!台灣)|(?:總座|總經理|董座|董事長|財務長)[^，。！？!?]{0,8}?(?:請辭|閃辭|辭職)|制裁|出口管制|財務危機|危機四伏|外洩|內鬼"),
    ("事業發展", 1, r"勝訴|打贏|獲勝|資產活化|處分利益|賣廠[^，。！？!?]{0,4}?賺|(?:打入|切入|搶進|卡位)[^，。！？!?]{0,12}?(?:供應鏈|商機|市場)|獲(?:輝達|蘋果|認證|採用)|結盟|策略合作|攜手[^，。！？!?]{0,12}?(?:承攬|開發|進軍|搶攻)|承攬|(?:進軍|搶攻)[^，。！？!?]{0,8}?(?:商機|市場)"),
    ("大環境", -1, r"關稅[^，。！？!?]{0,6}?(?:衝擊|擊殺|重擊|開徵|加徵)|(?:戰火|戰爭|衝突|地緣風險)[^，。！？!?]{0,5}?(?:升溫|升高|爆發|擴大)|(?:升息|通膨)[^，。！？!?]{0,4}?(?:疑慮|升溫|壓力)|利空(?!出盡|測試)"),
    ("大環境", 1, r"關稅[^，。！？!?]{0,6}?(?:豁免|暫緩|調降|談成)|(?:地緣風險|戰火)[^，。！？!?]{0,5}?(?:降溫|緩解)|停火|降息|利多(?!出盡|不漲)|利空出盡"),
    ("股價表現", -1, r"跌停|重挫|崩跌|崩盤|暴跌|大跌|下跌|慘跌|閃崩|急殺|殺盤|下挫|翻黑|失守|摜破|跌逾|連[一二三四五六七八九十\d]*[跌黑]|收跌|走跌|續跌|狂瀉|重摔|跌破|跌\d|盤中崩|急跌|下殺|血洗"),
    ("股價表現", 1, r"漲停|大漲|飆漲|狂飆|勁揚|強漲|漲逾|強彈|反彈|收漲|噴出|噴上|續漲|上漲|走高|翻紅|勁漲|暴漲|站上|站穩|收復|連[一二三四五六七八九十\d]*[漲紅]|亮燈|漲\d|(?:股價|市值|指數|收盤|台股|再|續)[^，。！？!?]{0,6}?(?:新高|創高|新猷)"),
]
RULES = [(kind, side, re.compile(pattern, re.I)) for kind, side, pattern in RULES]
_DENIED = re.compile(r"(?:不會|不是|不怕|不認為|沒有|並未|並非|未見|未(?=[^來])|別怕|免驚|無(?=[^線])|非|止|否認|不再|難以|澄清)[^，。！？!?]{0,4}$|不$")
_LOST = re.compile(r"失去|痛失|流失|抽走|不看好|未獲")          # 好消息的字眼前後有這些，其實是壞消息
_LOST_BEFORE = re.compile(r"(?:失去|痛失|流失|抽走|未獲)[^，。！？!?]{0,6}$")
_DENIED_INSIDE = re.compile(r"不會|並未|沒有|並非|未見|不再|難以|無法|未(?![來達如])")   # 「營收並未衰退」
_ENDED_BEFORE = re.compile(r"(?:終結|擺脫|告別|結束)[^，。！？!?]{0,5}$")
_ENDED_AFTER = re.compile(r"^[^，。！？!?]{0,5}?(?:無望|破局|落空|結束|緩解|收斂|縮小|趨緩)")   # 已經不成立，不算
_CLAUSE = re.compile(r"(?:[^，,。！!；;：:？?》|｜\s]|(?<=\d),(?=\d)|(?<=[\d%])\s+(?=[\d億萬元倍%])|(?<=[增減])\s+(?=\d))+(?:[？?]|(?=[，,。！!；;：:》|｜\s]|$))")
_UNSURE = re.compile(r"[嗎呢][？?]?$|[？?]$|會不會|是否|該不該")


def company_name(code, data_dir=stocks_predict.DATA_DIR):
    """Excel 左上角寫著「6116 彩晶--20010901-20261218」。"""
    from openpyxl import load_workbook
    book = load_workbook(stocks_predict.find_file(code, data_dir), read_only=True)
    try:
        title = str(next(book.worksheets[0].iter_rows(max_row=1, max_col=1, values_only=True))[0] or "")
    finally:
        book.close()
    match = re.match(rf"\s*{re.escape(code)}\s+(.+?)\s*--", title, re.I)
    return match.group(1) if match else code


def topic(code, name):
    """回傳要搜尋的詞，以及新聞偏多時這檔股票是漲（1）還是跌（-1）。追蹤大盤的 ETF 改看整體台股。"""
    if code.startswith("00") and re.search(r"台灣50|臺灣50|TOP50|加權|台灣加權", name, re.I):
        return "台股", -1 if code.upper().endswith("R") else 1
    return name, 1


def _mentions(name, text):
    before, after = NOT_THIS.get(name, ("", ""))
    pattern = (f"(?<!{before})" if before else "") + re.escape(name) + (f"(?!{after})" if after else "")
    return re.search(pattern, text, re.I) is not None


def fetch(word, days=DAYS, now=None):
    """回傳 [{title, source, url, date}]，新的在前；連不上會丟出例外。"""
    now = now or datetime.now(TAIPEI)
    query = urllib.parse.urlencode({"q": f"{word} when:{days}d", "hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"})
    request = urllib.request.Request(f"{FEED}?{query}", headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=20) as reply:
                content = reply.read()
            break
        except (OSError, http.client.HTTPException):   # Google News 偶爾會回 503，等一下再試一次
            if attempt:
                raise
            time.sleep(2)
    return parse(content, word, now - timedelta(days=days), now)


def parse(content, word, oldest, newest):
    text = content.decode("utf-8", "replace")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", text)   # 標題偶爾夾帶控制字元，會讓整份讀不出來
    if "<!DOCTYPE" in text[:2000] or "<!ENTITY" in text:
        raise ValueError("新聞來源回傳的不是 RSS")
    found = []
    for item in ET.fromstring(text).iter("item"):
        title, source = (item.findtext("title") or "").strip(), (item.findtext("source") or "").strip()
        url = (item.findtext("link") or "").strip()
        try:
            date = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(TAIPEI)
        except (TypeError, ValueError):
            continue
        if _NOT_NEWS.search(f"{title} {source}"):
            continue
        title = re.sub(rf"\s*-\s*{re.escape(source)}\s*$", "", title) if source else title
        if url.startswith("https://") and oldest <= date <= newest + timedelta(hours=1) and _mentions(word, title):
            title = " ".join(title.split()).replace("](", "] (")   # 標題不能自己變成可以點的連結
            found.append({"title": title, "source": source, "url": url, "date": date})
    return sorted(found, key=lambda n: n["date"], reverse=True)


def judge(title, word="", others=()):
    """回傳 [(類別, 方向)]。疑問句、被否定的說法、在講別家公司的句子都不算。"""
    signals, about_it = {}, True
    for clause in _CLAUSE.findall(title):
        if word and _mentions(word, clause):
            about_it = True
        elif any(o in clause for o in others):
            about_it = False
        if not about_it or _UNSURE.search(clause):
            continue
        taken = []
        for kind, side, pattern in RULES:
            for hit in pattern.finditer(clause):
                if _DENIED.search(clause[:hit.start()]) or any(a < hit.end() and hit.start() < b for a, b in taken):
                    continue
                taken.append(hit.span())
                if (_DENIED_INSIDE.search(hit.group()) and not _LOST.search(hit.group())) or _ENDED_BEFORE.search(clause[:hit.start()]) or _ENDED_AFTER.search(clause[hit.end():]):
                    continue
                lost = side > 0 and (_LOST.search(hit.group()) or _LOST_BEFORE.search(clause[:hit.start()]))
                signals[kind] = signals.get(kind, 0) + (-1 if lost else side)
        # 「外資狂掃面板雙虎、砍華邦電」：動詞後面直接接著這家公司
        if word and word != "台股" and re.search(rf"(?<!狠)(?<!爆)(?:砍|倒貨|拋售){re.escape(word)}", clause):
            signals["法人買賣"] = signals.get("法人買賣", 0) - 1
    return [(kind, 1 if total > 0 else -1) for kind, total in signals.items() if total]


def leaning(signals):
    """一則標題整體偏多（1）、偏空（-1）或看不出來（0），股價表現另外處理。"""
    total = sum(side for kind, side in signals if kind != "股價表現")
    return (total > 0) - (total < 0)


def _pairs(title):
    text = re.sub(r"\W", "", title)
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _overlap(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


# 同一件事會有十幾種寫法，標題相似度認不出來，所以這幾種事件改用關鍵字合併
_EVENTS = [re.compile(p) for p in ("遭駭|駭客|勒索|資安|外洩", "內線|操縱股價|檢調|搜索|起訴", "求償|違約", "火警|大火|爆炸",
                                   "漲價|傳[^，]{0,2}漲|製程[^，]{0,6}漲")]


def _same(a, b, name):
    if a["side"] != b["side"]:
        return False
    months = [set(re.findall(r"\d+月|Q\d|第.季", n["title"])) for n in (a, b)]
    if months[0] and months[1] and not months[0] & months[1]:
        return False   # 9 月營收和 10 月營收是兩件事
    if a["side"] and any(e.search(a["title"]) and e.search(b["title"]) for e in _EVENTS):
        return True
    limit = SAME_REASON if set(a["kinds"]) & set(b["kinds"]) else SAME_STORY
    return _overlap(a["pairs"] - name, b["pairs"] - name) >= limit


def merge(news, name=frozenset()):
    """同一件事常有好幾家媒體報導，合併成一則，免得被重複計算；方向相反的不合併。"""
    groups = []
    for item in news:
        story = {**item, "pairs": _pairs(item["title"]), "copies": []}
        old = next((g for g in groups if _same(g, story, name)), None)
        if old:
            old["copies"].append(item)
        else:
            groups.append(story)
    return groups


def analyse(news, word, others=(), direction=1):
    """direction 是 -1 時（反向 ETF），新聞偏多代表這檔股票偏空。"""
    judged = []
    for item in news:
        signals = judge(item["title"], word, others)
        side = leaning(signals)
        judged.append({**item, "side": side, "moved": not side and any(k == "股價表現" for k, _ in signals),
                       "kinds": [k for k, s in signals if side and s == side and k != "股價表現"]})
    stories = merge(judged, _pairs(word))
    result = {"count": len(news), "news": stories, "price": [n for n in stories if n["moved"]],
              "bull": [n for n in stories if n["side"] * direction > 0],
              "bear": [n for n in stories if n["side"] * direction < 0]}
    bull, bear = len(result["bull"]), len(result["bear"])
    if bull + bear < MIN_REASONS:
        result["view"] = "消息太少，看不出方向"
    elif bull >= 2 * bear:
        result["view"] = "偏多"
    elif bear >= 2 * bull:
        result["view"] = "偏空"
    else:
        result["view"] = "多空都有，沒有明顯方向"
    return result


def outlook(code, name, days=DAYS, others=(), now=None):
    word, direction = topic(code, name)
    # 大盤的新聞本來就會提到很多公司，不用排除
    others = () if word == "台股" else [o for o in {*others, *COMPANIES} if o not in word and word not in o]
    result = analyse(fetch(word, days, now), word, others, direction)
    return {**result, "code": code, "name": name, "word": word, "direction": direction, "days": days}


# 2025 年 1 月到 2026 年 12 月、六檔（0050、2330、2344、2409、2515、6116）的舊新聞回測，見 Agent/ErrorLog/2026-12-29-股票新聞分析.md
PROOF = "用 2025–2026 年的舊新聞回測，新聞的方向猜隔天漲跌只對了約一半，和丟銅板差不多。請當成整理好的閱讀清單，不要當成買賣訊號。"


def describe(result, brief=False, show_link=str):
    """整理成一行一行的文字。show_link 可以換成聊天畫面用的短連結。"""
    copies = result["count"]
    title = " ".join(dict.fromkeys(t for t in (result["code"], result["name"]) if t))
    if not copies:
        return [f"{title}：最近 {result['days']} 天沒有找到相關新聞"]
    bull, bear = len(result["bull"]), len(result["bear"])
    if brief:
        return [f"{title} 新聞：{result['view']}（偏多 {bull} 則、偏空 {bear} 則）"]
    lines = [f"{title} 最近 {result['days']} 天的網路新聞"
             + (f"（追蹤大盤，看的是「{result['word']}」的新聞）" if result["word"] != result["name"] else ""),
             f"可能走向（只看新聞，僅供參考）：{result['view']}",
             f"讀了 {copies} 則標題，合併重複後偏多 {bull} 則、偏空 {bear} 則。"]
    if result["direction"] < 0:
        lines.append("這是反向 ETF，大盤的好消息對它是壞消息，下面已經反過來算。")

    def show(stories, limit):
        for n in stories[:limit]:
            more = f"，另有 {len(n['copies'])} 則類似報導" if n["copies"] else ""
            kinds = f"【{'、'.join(n['kinds'])}】" if n.get("kinds") else ""
            lines.append(f"- {kinds}{n['title']}（{n['source'] or '來源不明'}，{n['date']:%m/%d}{more}）")
            lines.append(f"  {show_link(n['url'])}")
        return len(stories[:limit])

    shown = 0
    # 越多媒體報導的排越前面
    for label, key, other in (("偏多的理由", "bull", bear), ("偏空的理由", "bear", bull)):
        lines += ["", label]
        shown += show(sorted(result[key], key=lambda n: -len(n["copies"])), max(4, LINKS - other))
        if not result[key]:
            lines.append("- 沒有找到")
    used = {id(n) for n in result["bull"] + result["bear"]}
    rest = result["price"] + [n for n in result["news"] if id(n) not in used and n not in result["price"]]
    if shown < LINKS and rest:
        lines += ["", "其他新聞（股價報導，或看不出方向）"]
        shown += show(rest, LINKS - shown)
    if shown < LINKS:
        lines += ["", f"這次只找到 {shown} 則不重複的新聞，不足 {LINKS} 個連結。"]
    lines += ["", f"注意：{PROOF}", "只看標題，沒有讀內文。抽查時，很多標題算不算偏多、偏空本來就有爭議，也常漏掉；完整內容請點連結。"]
    return lines


def known_stocks(data_dir=stocks_predict.DATA_DIR):
    names = {}
    for code in stocks_predict.stock_codes(data_dir):
        try:
            names[code] = company_name(code, data_dir)
        except Exception:   # 檔案壞掉或正被 Excel 鎖住，不影響其他檔
            names[code] = code
    return names


def news_lines(code, names, days=DAYS, brief=False, show_link=str):
    """新聞是附加的參考，連不上時只說明原因，不影響其他功能。"""
    try:
        return describe(outlook(code, names.get(code, code), days, tuple(names.values())), brief, show_link)
    except (OSError, http.client.HTTPException, ValueError, ET.ParseError) as error:
        return [f"{code} 的新聞查不到（{type(error).__name__}），請檢查網路後再試一次。"]


# 問法：「台積電可能走向」「2330 會漲嗎」「預測友達股價」；問原因或過去的事不算
_ASKING = re.compile(r"走向|走勢|後市|(?:股票|股價|投資).{0,8}前景|前景.{0,8}(?:股票|股價|投資)|會不會再?[漲跌]|會(?:再|繼續|續)?[漲跌]|漲(?:還是|或|或是)跌|看[漲跌多空]|偏多|偏空|(?:分析|預測).{0,10}(?:股票|股價|漲跌|新聞)|(?:股票|股價|新聞).{0,6}(?:分析|預測)")
_ASKING_MARKET = re.compile(r"可能.{0,4}走[向勢]|後市|會不會再?[漲跌]|會(?:再|繼續|續)?[漲跌]|漲(?:還是|或|或是)跌|預測")
_PAST = re.compile(r"為什麼|為何|怎麼會|原因|是什麼意思|(?:昨天|上週|去年)(?!.*(?:明天|之後|接下來|未來|後市))")
# 講工作、心情，或別的市場、公司營運，不是在問股價
_NOT_STOCK = re.compile(r"上班|工作|職[涯缺場]|面試|應徵|實習|薪水|壓力|焦慮|難過|好累|痛苦|害怕|害我|美股|陸股|港股|日股|韓股|歐股|大盤雞|技術.{0,4}走[向勢]|房價")


def asked_stock(message, names):
    """使用者在問哪一檔股票的走向；大盤回傳空字串，沒有在問就回傳 None。"""
    if _PAST.search(message) or _NOT_STOCK.search(message):
        return None
    # 問的是資料夾裡沒有的 ETF（例如只有 0050，卻問反1），不能拿別檔來回答
    if any(c.upper() not in names for c in re.findall(r"(?<![\dA-Za-z])00\d{2,4}[A-Za-z]?(?![\dA-Za-z])", message)):
        return None
    if _ASKING.search(message):
        for code in names:
            if re.search(rf"(?<![\dA-Za-z]){code}(?![\dA-Za-z年月日元點塊])", message, re.I):
                return code
        # 名稱長的先比，「元大台灣50反1」才不會被當成「元大台灣50」
        for code, name in sorted(names.items(), key=lambda pair: -len(pair[1])):
            if name != code and _mentions(name, message):
                return None if re.search(re.escape(name) + r"\s*[正反]\s*\d", message) else code
        if any(_mentions(company, message) for company in COMPANIES):
            return None
    return "" if re.search(r"台股|大盤|加權指數", message) and _ASKING_MARKET.search(message) else None


def newer_lines(code, data_dir):
    """Excel 太舊，只能「預測」已經過去或休市的日子時，改用價格從 Yahoo 抓的全台股模型；不需要或做不到就回傳 None。"""
    folder = str(stocks_predict.BASE_DIR / "tranning")
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        import market_models
        last = stocks_predict.read_prices(stocks_predict.find_file(code, data_dir))["date"].iloc[-1]
        day = market_models.md.next_day(last)
        if day == stocks_predict.next_weekday(last) and not market_models.md.is_over(day, "台股"):
            return None
        done, _ = market_models.ask([market_models.md.resolve(code)])
    except (SystemExit, Exception):
        return None
    if not done or done[0]["last"] < last:
        return None
    lines = market_models.describe(done[0])
    if done[0]["last"] > last:
        lines.append(f"  你的 Excel 只到 {last:%Y-%m-%d}，所以改用全台股模型，價格從 Yahoo Finance 抓。更新 data/Stocks Info 的 Excel 後，會改回這檔股票專屬的模型。")
    return [*lines, market_models.NOTE]


def any_market(message, show_link=str):
    """不在 Excel 資料夾裡的股票、基金、期貨：交給 tranning/market_models.py。"""
    if not (_ASKING.search(message) or "預測" in message) or _PAST.search(message) or re.search(r"上班|工作|職[涯缺場]|面試|應徵|實習|薪水|壓力|焦慮|難過|好累|痛苦|害怕|害我", message):
        return None
    folder = str(stocks_predict.BASE_DIR / "tranning")
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        import market_models
    except ImportError:
        return None
    symbol = market_models.asked_symbol(message)
    if symbol is None:
        return None
    try:
        lines = market_models.lines_for(symbol)
    except (SystemExit, Exception) as error:   # 缺套件、連不上，仍然給新聞
        lines = [f"{symbol} 這次無法預測：{error}"]
    row = market_models.md.universe()[symbol]
    if row["市場"] == "台股" and row["種類"] == "股票":
        code = symbol.split(".")[0]
        lines += ["", *news_lines(code, {code: row["名稱"]}, show_link=show_link)]
    return "\n".join([*lines, market_models.NOTE]).strip()


def answer(message, data_dir=stocks_predict.DATA_DIR, show_link=str):
    """聊天時的回答：價量模型的預測，加上新聞整理。不是在問股票走向就回傳 None。"""
    if not (_ASKING.search(message) or _ASKING_MARKET.search(message)):
        return None
    names = known_stocks(data_dir)
    # 寫明是哪個市場的（2330.T 是日股、台積電ADR 在美國）不能拿 Excel 裡的台股來回答
    elsewhere = re.search(r"ADR|\d[A-Z]?\.T(?![A-Za-z])", message, re.I)
    code = None if elsewhere else asked_stock(message, names)
    if not code:                                   # 「台股長榮會漲嗎」：先找個股，找不到才當成在問大盤
        reply = any_market(message, show_link)
        if reply is not None or code is None:
            return reply
    if code == "":
        lines = []
        try:
            import market_models                       # 路徑在 any_market 已經加好
            lines = [*market_models.lines_for("^TWII"), market_models.NOTE, ""]
        except (SystemExit, Exception):                # 缺套件、連不上，仍然給新聞
            pass
        lines += news_lines("台股", {**names, "台股": "台股"}, show_link=show_link)
    else:
        lines = newer_lines(code, data_dir)
        if lines is None:
            try:
                lines = stocks_predict.report(code, data_dir)[0]
            except (SystemExit, Exception) as error:   # 缺套件、檔案太短、下載失敗，仍然給新聞
                lines = [f"{code} 的價量模型這次無法預測：{error}"]
            lines += ["", *stocks_predict.advanced_lines(code, data_dir)]
        lines = [*lines, "", *news_lines(code, names, show_link=show_link)]
    return "\n".join([*lines, "僅供參考，不是投資建議。"]).strip()


def main():
    sys.stdout.reconfigure(errors="replace")   # 標題裡的表情符號在 Windows 繁體中文主控台印不出來
    parser = argparse.ArgumentParser(description="整理一檔股票最近的新聞，列出偏多、偏空的理由（僅供參考，不是投資建議）")
    parser.add_argument("--stock", default="6116", help="股票代號，預設 6116；all 代表全部")
    parser.add_argument("--days", type=int, default=DAYS, choices=range(1, 31), metavar="1-30", help="看最近幾天，預設 7")
    args = parser.parse_args()
    names, code = known_stocks(), args.stock.upper()
    if code != "ALL" and code not in names:
        parser.error(f"沒有 {code} 的資料，目前有：{'、'.join(names)}")
    for one in names if code == "ALL" else [code]:
        print("\n".join(news_lines(one, names, args.days, brief=code == "ALL")))
    if code == "ALL":
        print(PROOF)
    print("僅供參考，不是投資建議。")


if __name__ == "__main__":
    main()
