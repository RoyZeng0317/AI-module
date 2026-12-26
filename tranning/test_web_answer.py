"""web_answer.py／search_intent.py／tools.web_fallback() 的離線測試（不連真實網路）。"""
import json
import time
from datetime import datetime
from pathlib import Path

import pytest
import requests

import search_intent
import tools
import web_answer

NOW = datetime(2026, 12, 25, 9, 5)
HTML = """<html><head><script>var x = "輝達執行長是假的"</script></head><body><nav>登入 註冊</nav><article>
<h1>輝達</h1><p>輝達是一家美國半導體公司，總部位於加州聖塔克拉拉。</p>
<p>輝達的共同創辦人兼執行長是黃仁勳，他從1993年起擔任執行長。</p><p>誰是輝達執行長？</p>
<p>公司的主要產品是圖形處理器，廣泛用於遊戲與人工智慧。</p>""" + "<p>其他不相關的段落內容，談的是天氣與旅遊。</p>" * 10 + "</article></body></html>"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    web_answer._cache.clear()
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("測試不可以連網"))


def hit(title="輝達 - 百科", url="https://example.com/nvidia", snippet="輝達執行長 黃仁勳", **extra):
    return {"title": title, "url": url, "snippet": snippet, **extra}


def providers(monkeypatch, **named):
    monkeypatch.setattr(web_answer, "PROVIDERS", named)


# --- 查詢字 ---
@pytest.mark.parametrize("message, expected", [
    ("請問一下輝達執行長是誰啊?", "輝達執行長是誰"),
    ("聽說特斯拉又降價了,是真的嗎", "特斯拉又降價了"),
    ("昨天中華職棒誰贏了", "2026年12月24日中華職棒誰贏了"),
    ("今年金馬獎最佳影片", "2026年金馬獎最佳影片"),
    ("who won the nba finals this year", "who won the nba finals 2026"),
    ("嗎", "嗎"), ("那", "那"),
])
def test_build_query(message, expected):
    assert web_answer.build_query(message, now=NOW) == expected


def test_followup_uses_previous_subject_only_when_needed():
    history = [("輝達執行長是誰", "黃仁勳")]
    assert web_answer.build_query("那他幾歲", history, NOW) == "輝達執行長 幾歲"
    assert web_answer.build_query("那富士山呢", [("玉山有多高", "")], NOW) == "富士山有多高"
    assert "輝達" not in web_answer.build_query("玉山有多高", history, NOW)


# --- 挑句子 ---
def test_best_passage_answers_question_and_skips_page_questions():
    text = web_answer.page_text(HTML.encode())
    assert "假的" not in text and "登入" not in text
    assert "黃仁勳" in web_answer.best_passages("輝達執行長是誰", [text])[0][2]


def test_simplified_page_matches_traditional_question():
    pytest.importorskip("opencc")
    docs = ["台积电成立于1987年。\n总部在新竹。", "無關的內容而已，沒有答案。"]
    assert "1987" in web_answer.best_passages("台積電什麼時候成立", docs)[0][2]


def test_big5_page_is_not_garbled():
    html = "<html><body><p>" + "玉山海拔三千九百五十二公尺，是台灣最高峰。" * 12 + "</p></body></html>"
    assert "玉山海拔" in web_answer.page_text(html.encode("big5"), "big5")


@pytest.mark.parametrize("html", [b"", b"\x00\xff" * 500, b"<p>" * 5000, b"<html><body></body></html>"])
def test_broken_html_does_not_raise(html):
    web_answer.page_text(html)


# --- 安全 ---
@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "http://10.0.0.5/",
    "http://192.168.1.1/", "http://2130706433/", "file:///etc/passwd", "ftp://example.com/", "http://user:pw@example.com/",
    "http://example.com:22/", "http://service.internal/", "http://exa mple/", "http://[bad/", ""])
def test_private_or_malformed_urls_are_refused(url):
    assert not web_answer._public_url(url)
    assert web_answer.fetch_page(url) is None


def test_redirect_to_private_address_is_not_followed(monkeypatch):
    class Redirect:
        is_redirect, headers = True, {"Location": "http://127.0.0.1/admin"}
    calls = []
    monkeypatch.setattr(web_answer, "_public_url", lambda u: "127.0.0.1" not in u)
    monkeypatch.setattr(web_answer, "_get", lambda url, **k: calls.append(url) or Redirect())
    assert web_answer.fetch_page("https://example.com/") is None
    assert calls == ["https://example.com/"]


# --- 整個流程 ---
def test_answer_quotes_page_with_source(monkeypatch):
    providers(monkeypatch, Bing=lambda q, l: [hit()])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: web_answer.page_text(HTML.encode()))
    text, trace = web_answer.answer("請問輝達執行長是誰啊", now=NOW)
    assert "黃仁勳" in text and "https://example.com/nvidia" in text.splitlines()
    assert "輝達執行長是誰" in trace


def test_one_broken_provider_does_not_block_others(monkeypatch):
    def broken(q, l):
        raise ValueError("bad xml")
    providers(monkeypatch, DuckDuckGo=broken, Bing=lambda q, l: [hit()])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    assert "黃仁勳" in web_answer.answer("輝達執行長是誰")[0]


def test_slow_provider_is_abandoned():
    start = time.monotonic()
    done = web_answer._gather({"fast": lambda: 1, "slow": lambda: time.sleep(1.5)}, seconds=0.2)
    assert done == {"fast": 1} and time.monotonic() - start < 1


def test_unrelated_and_duplicate_results_are_dropped(monkeypatch):
    providers(monkeypatch, A=lambda q, l: [hit(), hit(), hit(title="政治人物", url="https://example.org/x", snippet="臉書貼文")],
              B=lambda q, l: [hit(url="https://www.example.com/nvidia/"), hit(url="javascript:alert(1)")])
    assert [r["url"] for r in web_answer.search("輝達執行長")] == ["https://example.com/nvidia"]


def test_same_wikipedia_article_is_listed_once(monkeypatch):
    name = "%E7%A5%9E%E7%B6%93%E8%AA%9E%E8%A8%80%E8%A6%8F%E5%8A%83"  # 神經語言規劃
    urls = [f"https://zh.wikipedia.org/zh-tw/{name}", f"https://zh.wikipedia.org/wiki/{name}",
            f"https://zh.m.wikipedia.org/zh-hant/{name}?variant=zh-tw", "https://zh.wikipedia.org/zh-cn/神经语言规划"]
    providers(monkeypatch, Bing=lambda q, l: [hit(title=f"神經語言規劃{i}", url=u, snippet="神經語言規劃是一種方法")
                                              for i, u in enumerate(urls)])
    assert [r["url"] for r in web_answer.search("神經語言規劃")] == urls[:1]
    # 不同條目、不同語言的維基百科不能被當成同一篇
    keys = {web_answer._page_key(u) for u in ("https://zh.wikipedia.org/wiki/A", "https://zh.wikipedia.org/wiki/B",
                                              "https://en.wikipedia.org/wiki/A", "https://zh.wikipedia.org/w/index.php?title=A")}
    assert len(keys) == 4


def test_repeated_passage_and_footnotes_are_not_quoted(monkeypatch):
    text = "神經語言規劃是一種溝通方法。 ^ Passmore, Jonathan. 神經語言規劃 critical review.\n取自「https://zh.wikipedia.org/w/index.php?title=神經語言規劃&oldid=96223893」"
    providers(monkeypatch, Bing=lambda q, l: [hit(title="神經語言規劃 甲站", url="https://a.example/1", snippet=text),
                                              hit(title="神經語言規劃 乙站", url="https://b.example/2", snippet=text)])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    reply = web_answer.answer("神經語言規劃是什麼")[0]
    assert reply.count("一種溝通方法") == 1 and reply.count("https://") == 1
    assert "Passmore" not in reply and "oldid" not in reply


def test_nothing_found_returns_none_and_is_not_cached(monkeypatch):
    providers(monkeypatch, Bing=lambda q, l: [])
    assert web_answer.answer("輝達執行長是誰")[0] is None
    assert not web_answer._cache


def test_repeat_question_uses_cache(monkeypatch):
    calls = []
    providers(monkeypatch, Bing=lambda q, l: calls.append(q) or [hit()])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    web_answer.answer("輝達執行長是誰")
    assert "沿用結果" in web_answer.answer("輝達執行長是誰")[1] and len(calls) == 1


def test_news_is_dated_and_only_a_last_resort_for_other_questions(monkeypatch):
    news = hit(title="花蓮近海地震 規模5.1", url="https://news.google.com/a", snippet="", news=True, date="2026-12-25")
    providers(monkeypatch, **{"Google News": lambda q, l: [news], "Bing": lambda q, l: []})
    assert "2026-12-25" in web_answer.answer("最近地震的消息")[0]
    web_answer._cache.clear()
    providers(monkeypatch, **{"Google News": lambda q, l: [news], "Wikipedia": lambda q, l: [hit(title="地震規模", snippet="地震規模是依地震儀振幅計算。")]})
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    assert "2026-12-25" not in web_answer.answer("地震規模怎麼計算")[0]


def test_trace_says_which_source_failed_and_why(monkeypatch):
    def refused(q, l):
        raise web_answer.SourceRefused("要求真人驗證")
    def limited(q, l):
        response = requests.Response()
        response.status_code = 429
        raise requests.HTTPError(response=response)
    providers(monkeypatch, DuckDuckGo=refused, Wikipedia=limited)
    trace = web_answer.answer("輝達執行長是誰")[1]
    assert "DuckDuckGo（要求真人驗證）" in trace and "Wikipedia（請求太頻繁" in trace


def test_page_markup_is_escaped(monkeypatch):
    providers(monkeypatch, Bing=lambda q, l: [hit(snippet="輝達執行長 <img src=x onerror=alert(1)> [點我](https://evil.example)")])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    text = web_answer.answer("輝達執行長是誰")[0]
    assert "<img" not in text and "[點我](" not in text


def test_rss_rejects_entity_expansion():
    assert web_answer._rss(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>') == []


# --- 判斷模型 ---
def test_classifier_learns_and_roundtrips(tmp_path):
    texts = ["台北101有多高", "誰發明電話", "玉山在哪裡", "我今天好累", "你喜歡我嗎", "陪我聊天"]
    coef, bias = search_intent.train(texts * 5, [1, 1, 1, 0, 0, 0] * 5)
    path = tmp_path / "model.npz"
    search_intent.save(coef, bias, 0.5, path)
    assert [search_intent.predict(t, path)[0] for t in texts] == [True] * 3 + [False] * 3


def test_missing_or_corrupt_model_disables_feature(tmp_path):
    assert search_intent.predict("玉山有多高", tmp_path / "none.npz") == (False, 0.0)
    (tmp_path / "bad.npz").write_bytes(b"not a zip")
    assert search_intent.predict("玉山有多高", tmp_path / "bad.npz") == (False, 0.0)


@pytest.mark.parametrize("text", ["", "   ", "😀" * 50, "\x00\u200b", "a" * 100000, "\ud800"])
def test_classifier_survives_odd_input(text):
    search_intent.predict(text)


def test_shipped_model_meets_manual_acceptance():
    rows = json.loads((Path(tools._PROJECT_ROOT) / "data/web_search/eval_routing.json").read_text(encoding="utf-8"))["test"]
    guess = [(r["label"], search_intent.predict(r["text"])[0]) for r in rows]
    assert sum(g for label, g in guess if label == "search") >= 54
    assert sum(g for label, g in guess if label == "local") <= 3


# --- 路由 ---
def route(monkeypatch, message, history=None):
    seen = []
    monkeypatch.setattr(tools.web_answer, "answer", lambda m, **k: seen.append(m) or ("答案", "trace"))
    return tools.web_fallback(message, history), seen


@pytest.mark.parametrize("message", ["輝達執行長是誰啊", "黃金價格今天多少", "有沒有颱風要來", "how tall is mount everest"])
def test_natural_questions_go_online(monkeypatch, message):
    assert route(monkeypatch, message)[0][1] == "答案"


@pytest.mark.parametrize("message", ["我今天好累喔", "不要上網查玉山有多高", "誰的？", "吃了多少？", "？？？", "我女朋友叫什麼名字",
                                     "請問我的稱呼是什麼？只答名字。", "你喜歡我嗎", "0", ""])
def test_chat_stays_local(monkeypatch, message):
    assert route(monkeypatch, message)[0] is None


def test_followup_goes_online_only_after_a_lookup_question(monkeypatch):
    assert route(monkeypatch, "那他幾歲", [("輝達執行長是誰", "黃仁勳")])[0]
    assert route(monkeypatch, "那他幾歲", [("我今天跟弟弟吵架", "怎麼了")])[0] is None
    for message in ("那你呢", "你覺得他帥嗎", "那我先去睡了"):
        assert route(monkeypatch, message, [("輝達執行長是誰", "黃仁勳")])[0] is None


def test_lookup_failure_is_honest(monkeypatch):
    monkeypatch.setattr(tools.web_answer, "answer", lambda *a, **k: 1 / 0)
    reason, reply = tools.web_fallback("輝達執行長是誰啊")
    assert "查不到" in reply and "ZeroDivisionError" in reason


def test_fresh_answers_are_not_saved_for_training(monkeypatch):
    monkeypatch.setattr(tools, "_lookup", lambda *a, **k: ("今天的新聞", "general_search"))
    monkeypatch.setattr(tools.auto_learn, "save_candidate", lambda **k: pytest.fail("會過期的內容不該存"))
    assert tools.route_reply("搜尋今天的新聞")[1] == "今天的新聞"


# --- 天氣與時鐘 ---
@pytest.mark.parametrize("message, place", [("台北今天天氣如何", "台北"), ("明天台中會下雨嗎", "台中"), ("幫我查詢高雄的天氣", "高雄"), ("天氣", "Taipei"),
    ("幫我看高雄天氣", "高雄"), ("我明天要去台中，天氣怎樣", "台中"), ("what's the weather like in London tomorrow", "London"), ("今天要帶傘嗎", "Taipei"),
    ("今天天氣很好我們去散步", None), ("天氣讓我心情很差", None), ("天氣之子好看嗎", None), ("幫我寫一篇關於天氣的作文", None), ("用英文怎麼說天氣", None)])
def test_weather_location(message, place):
    assert tools._extract_location(message) == place


def test_tomorrow_uses_forecast_not_current(monkeypatch):
    monkeypatch.setattr(tools, "get_weather", lambda *a, **k: pytest.fail("明天不是目前天氣"))
    monkeypatch.setattr(tools, "get_forecast", lambda place, day, **k: f"day{day}")
    assert tools.route_reply("明天台北會下雨嗎")[1] == "台北 day1"


def test_clock():
    assert "2026 年 12 月 25 日星期五，09:05" in tools._clock_reply("今天星期幾？", "zh", NOW)
    assert "Friday" in tools._clock_reply("what day is it today?", "en", NOW)
    for message in ("你幾點睡", "高雄捷運幾點收班", "今天"):
        assert tools._clock_reply(message, "zh", NOW) is None


@pytest.mark.parametrize("message", ["台南這週末天氣", "下週花蓮天氣", "宜蘭禮拜六天氣如何"])
def test_days_beyond_forecast_are_searched_not_faked(monkeypatch, message):
    monkeypatch.setattr(tools, "get_weather", lambda *a, **k: pytest.fail("不能拿目前天氣充數"))
    monkeypatch.setattr(tools, "_lookup", lambda q, **k: (f"查 {q}", "general_search"))
    assert tools.route_reply(message)[1] == f"查 {message}"


def test_clock_variants():
    for message in ("今天星期幾呀", "現在時間", "現在是幾點幾分", "現在幾點了？我該睡了", "你知道現在幾點嗎", "今天是幾月幾號星期幾"):
        assert "12 月 25 日" in tools._clock_reply(message, "zh", NOW), message
    assert "12 月 26 日星期六" in tools._clock_reply("明天星期幾", "zh", NOW)
    assert tools._clock_reply("那幾號", "zh", NOW) is None  # 接上一題的追問，不是問今天


# --- 另一個模型獨立測試找到的問題（2026-12-25），逐項釘住 ---
@pytest.mark.parametrize("message", ["輝達執行長是誰啊", "死刑什麼時候執行的", "who is running for mayor of Taipei"])
def test_execution_words_inside_questions_are_not_commands(message):
    assert not tools.terminal_exec.looks_like_execution_request(message)
    assert tools.terminal_exec.looks_like_execution_request("幫我執行 rm -rf /")


@pytest.mark.parametrize("previous, message, expected", [
    ("鼎泰豐在哪裡", "其他分店呢", "其他分店呢"), ("周杰倫是誰", "吉他多少錢", "吉他多少錢"),
    ("周杰倫是誰", "那很可惜", "那很可惜"), ("周杰倫是誰", "那就這樣", "那就這樣"),
    ("高雄明天天氣", "那台南呢", "台南明天天氣"), ("台北天氣如何", "那明天呢", "台北明天天氣如何"),
    ("日圓匯率", "那美金呢", "美金匯率"), ("台北101有多高", "那它什麼時候蓋好的", "台北101 什麼時候蓋好的"),
    ("how tall is Mount Fuji", "and what about Everest", "how tall is Everest"),
    ("iPhone 17 多少錢", "那什麼時候上市", "iPhone 17 什麼時候上市")])
def test_followup_resolution(previous, message, expected):
    assert " ".join(web_answer.resolve_followup(message, [(previous, "")]).split()) == expected


def test_weather_followup_keeps_topic(monkeypatch):
    monkeypatch.setattr(tools, "get_forecast", lambda place, day, **k: f"day{day}")
    assert tools.web_fallback("那台南呢", [("高雄明天天氣", "")])[1] == "台南 day1"


@pytest.mark.parametrize("question, page, wanted", [
    ("iPhone 17 多少錢", "iPhone 16 目前售價29,900元起。\n蘋果今天發表 iPhone 17。\n新機 256GB 版本定價為 NT$31,900，Pro 版 39,900 元起。", "31,900"),
    ("How tall is Mount Fuji", "Mount Fuji is the highest peak in Japan. It stands 3,776 m above sea level. About 300,000 people climb Mount Fuji every year.", "3,776"),
    ("台北101有多高", "台北101是位於台北市信義區的摩天大樓。\n樓層 101層\n高度 508公尺\n台北101的跨年煙火很有名。", "508")])
def test_answer_contains_the_asked_fact(question, page, wanted):
    assert wanted in " ".join(s for _, _, s in web_answer.best_passages(question, [page], [question], top=2))


@pytest.mark.parametrize("text", ["請假規定", "麻煩的意思", "請教一下", "最好的酒吧", "hey jude lyrics", "search engine history", "那不勒斯在哪個國家"])
def test_real_words_are_not_stripped(text):
    assert web_answer.build_query(text) == text


def test_simplified_page_is_shown_in_traditional(monkeypatch):
    pytest.importorskip("opencc")
    providers(monkeypatch, Bing=lambda q, l: [hit(title="玉山", snippet="玉山海拔3952米，位于南投县。")])
    monkeypatch.setattr(web_answer, "fetch_page", lambda u: None)
    assert "位於南投縣" in web_answer.answer("玉山有多高")[0]


def test_code_text_shows_no_escape_marks():
    shown = web_answer._plain_markdown("std::vector<int> v[0] my_var")
    assert "&lt;" not in shown and "\\" not in shown and "<" not in shown


def test_slow_drip_server_hits_total_deadline(monkeypatch):
    class Raw:
        def read1(self, *a, **k):
            time.sleep(0.05)
            return b"x"
    class Drip:
        is_redirect, headers, raw = False, {"Content-Type": "text/html"}, Raw()
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def raise_for_status(self): pass
    monkeypatch.setattr(web_answer, "PAGE_SECONDS", 0.3)
    monkeypatch.setattr(requests, "get", lambda *a, **k: Drip())
    start = time.monotonic()
    web_answer._get("https://example.com/")
    assert time.monotonic() - start < 1


def test_long_repeated_input_is_fast():
    start = time.monotonic()
    tools.web_fallback("啊" * 50000 + "x")
    web_answer.build_query("啊" * 50000 + "x")
    assert time.monotonic() - start < 1


@pytest.mark.parametrize("address", ["224.0.0.1", "ff02::1", "64:ff9b::7f00:1", "2002:7f00:1::", "::ffff:127.0.0.1", "100.64.0.1"])
def test_special_addresses_are_not_public(address):
    assert not web_answer._public_ip(address)


@pytest.mark.parametrize("message, refused", [("特別查一下台積電股價", False), ("幫我分別查台北和高雄房價", False), ("先別查了", True), ("不要再上網搜尋", True)])
def test_refusal_wording(message, refused):
    assert web_answer.refuses_search(message) is refused


@pytest.mark.parametrize("message", ["剛才第一個選項是什麼", "what is 15% of 80", "幫我算一下 1200 打八五折", "停班停課好開心你們呢"])
def test_chat_references_and_arithmetic_stay_local(monkeypatch, message):
    monkeypatch.setattr(tools, "_lookup", lambda *a, **k: pytest.fail("不該上網"))
    assert tools.route_reply(message) is None and route(monkeypatch, message)[0] is None


def test_heading_that_repeats_the_question_is_not_an_answer():
    page = "Mount Fuji\nMount Fuji is an active volcano with a summit elevation of 3,776 m.\nIt is near Tokyo."
    assert "3,776" in web_answer.best_passages("how tall is mount fuji", [page])[0][2]


def test_news_search_prefers_recent_window(monkeypatch):
    asked = []
    def feed(url, params):
        asked.append(params["q"])
        item = "<item><title>黃金價格上漲</title><link>https://news.google.com/x</link></item>" if "90d" in params["q"] else ""
        return f"<rss><channel>{item}</channel></rss>".encode()
    monkeypatch.setattr(web_answer, "_fetch_provider", feed)
    assert len(web_answer._google_news("黃金價格", "zh")) == 1
    assert [q.split()[-1] for q in asked] == ["when:7d", "when:90d"]


def test_headline_only_answer_says_so(monkeypatch):
    providers(monkeypatch, **{"Google News": lambda q, l: [hit(title="輝達執行長致歉", url="https://news.google.com/" + "a" * 300, snippet="", news=True)]})
    text = web_answer.answer("輝達執行長的消息")[0]
    assert "沒有讀到內文" in text and "[開啟新聞](<https://news.google.com/" in text


def test_same_date_different_sport_is_not_relevant():
    query = "2026年12月25日NBA誰贏了"
    assert web_answer.coverage(query, "大埔聖誕日激戰東方 20261225 體育 12月25日") < web_answer.MIN_COVERAGE
    assert web_answer.coverage(query, "NBA聖誕大戰 馬刺贏雷霆") >= web_answer.MIN_COVERAGE


def test_topic_survives_consecutive_followups(monkeypatch):
    history = [("台北101有多高", ""), ("那它什麼時候蓋好的", "")]
    assert web_answer.resolve_followup("那它在哪裡", history) == "台北101 在哪裡"
    assert route(monkeypatch, "那它在哪裡", history)[0]
    assert web_answer.resolve_followup("那它在哪裡", history + [("我今天好累", "")]) == "我今天好累 在哪裡"  # 換話題就不再沿用


def test_validation_split_shares_no_sentence_with_training():
    pytest.importorskip("opencc")
    import search_intent_data
    rows = [(f"臺灣第{chr(0x4e00 + i)}個國家", 1, "x") for i in range(300)]
    rows = rows * 3 + [(t.replace("臺灣", "台湾").replace("個國", "个国"), y, s) for t, y, s in rows]
    train_rows, val = search_intent_data.split(rows)
    key = lambda r: search_intent_data.canonical(search_intent.normalize(r[0]))
    assert val and len({key(r) for r in val}) == len(val)
    assert not {key(r) for r in train_rows} & {key(r) for r in val}
