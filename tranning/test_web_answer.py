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
    ("昨天中華職棒誰贏了", "12月24日中華職棒誰贏了"),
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


def test_news_shows_date_and_only_queried_for_news(monkeypatch):
    news = hit(title="花蓮近海地震 規模5.1", url="https://news.google.com/a", snippet="", news=True, date="2026-12-25")
    providers(monkeypatch, **{"Google News": lambda q, l: [news], "Bing": lambda q, l: []})
    assert "2026-12-25" in web_answer.answer("最近地震的消息")[0]
    assert web_answer.answer("地震規模怎麼計算")[0] is None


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
@pytest.mark.parametrize("message, place", [("台北今天天氣如何", "台北"), ("明天台中會下雨嗎", "台中"), ("幫我查詢高雄的天氣", "高雄"), ("天氣", "Taipei")])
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
