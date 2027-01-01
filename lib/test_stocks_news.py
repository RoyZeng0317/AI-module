import http.client
import sys
from datetime import datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stocks_news as sn
from test_stocks_predict import fake_prices, write_excel

NOW = datetime(2026, 12, 29, 20, 0, tzinfo=sn.TAIPEI)


NEWER = sn.newer_lines


@pytest.fixture(autouse=True)
def no_market_model(monkeypatch):
    monkeypatch.setattr(sn, "newer_lines", lambda *_: None)      # 會上網抓股價，只在專門的測試裡用


def feed(*items):
    rows = "".join(f"<item><title>{escape(t)} - {s}</title><source>{s}</source><link>{u}</link>"
                   f"<pubDate>{format_datetime(d)}</pubDate></item>" for t, s, u, d in items)
    return f"<rss><channel>{rows}</channel></rss>".encode()


def story(title, day=1, source="某報", url="https://news.google.com/x"):
    return title, source, url, NOW - timedelta(days=day)


def read(*items, word="彩晶"):
    return sn.parse(feed(*items), word, NOW - timedelta(days=8), NOW)


@pytest.mark.parametrize("title, side", [
    ("彩晶11月營收創新高", 1), ("彩晶11月營收為6.61億元，年減30.09%", -1), ("彩晶第2季轉虧為盈", 1),
    ("彩晶Q3轉虧", -1), ("外資賣超前10名 調節彩晶", -1), ("外資連四買彩晶", 1), ("大摩砍彩晶目標價", -1),
    ("彩晶資訊系統遭駭", -1), ("分析師不看空彩晶", 0), ("彩晶會被砍單嗎？", 0), ("彩晶否認裁員", 0),
    ("彩晶股東會下周登場", 0), ("彩晶漲停", 0),
    ("彩晶失去蘋果大單", -1), ("外資不看好彩晶", -1), ("彩晶勝訴無望", 0), ("彩晶漲價破局", 0), ("彩晶虧損大減", 1),
    ("外資連4買！狂掃群創、砍彩晶", 0), ("彩晶終結三年虧損", 0),
    ("彩晶營收並未衰退", 0), ("彩晶營收不會成長", 0), ("彩晶獲利不如預期大減", -1),
])
def test_direction_of_a_headline(title, side):
    assert sn.leaning(sn.judge(title, "彩晶", ["群創"])) == side


def test_sentences_about_another_company_are_ignored():
    assert sn.judge("彩晶法說登場！群創目標價腰斬 外資賣超", "彩晶", ["群創"]) == []
    assert sn.leaning(sn.judge("群創、彩晶遭外資賣超", "彩晶", ["群創"])) == -1


def test_price_moves_are_listed_but_not_counted():
    result = sn.analyse(read(story("彩晶漲停"), story("彩晶重挫逾7%")), "彩晶")
    assert len(result["price"]) == 2 and not result["bull"] and not result["bear"]


def test_same_story_counts_once():
    result = sn.analyse(read(story("彩晶資訊系統遭駭 營運無重大影響", 1), story("勒索集團盯上面板廠 彩晶也中招", 2),
                             story("彩晶砸14.5億在新加坡設子公司", 1), story("彩晶砸14.5億 新加坡設子公司", 2)), "彩晶")
    assert len(result["bear"]) == 1 and len(result["bear"][0]["copies"]) == 1
    assert len(result["news"]) == 2


def test_opposite_or_different_months_are_not_merged():
    result = sn.analyse(read(story("彩晶9月營收年增三成"), story("彩晶9月營收年減三成"), story("彩晶10月營收年增三成")), "彩晶")
    assert len(result["bull"]) == 2 and len(result["bear"]) == 1


def test_too_few_reasons_gives_no_direction():
    assert "太少" in sn.analyse(read(story("彩晶營收創新高")), "彩晶")["view"]


def test_view_and_inverse_etf():
    news = read(story("外資賣超台股500億"), story("台股利空連環炸"), story("分析師看空台股後市"), word="台股")
    assert sn.analyse(news, "台股")["view"] == "偏空"
    assert sn.analyse(news, "台股", direction=-1)["view"] == "偏多"


def test_parse_drops_unrelated_old_and_unsafe_items():
    news = read(story("彩晶營收創新高"), story("群創營收創新高"), story("彩晶舊聞", 30), story("彩晶壞連結", url="javascript:alert(1)"),
                story("彩晶(6116) 個股概覽"), story("彩晶\x0b轉盈", 2))
    assert [n["title"] for n in news] == ["彩晶營收創新高", "彩晶轉盈"]


def test_name_inside_other_words():
    assert not sn._mentions("友達", "友達以上戀人未滿") and sn._mentions("友達", "友達漲停")
    assert not sn._mentions("中工", "美中工業競爭") and sn._mentions("中工", "寶佳入主中工")


def test_topic():
    assert sn.topic("2330", "台積電") == ("台積電", 1)
    assert sn.topic("00631L", "元大台灣50正2") == ("台股", 1)
    assert sn.topic("00632R", "元大台灣50反1") == ("台股", -1)


@pytest.fixture
def folder(tmp_path):
    from openpyxl import load_workbook
    for code, name in (("2330", "台積電"), ("0050", "元大台灣50"), ("00632R", "元大台灣50反1")):
        path = tmp_path / f"{code}-20200101-20260101.xlsx"
        write_excel(path, fake_prices())
        book = load_workbook(path)
        book.active["A1"] = f"{code} {name}--20010901-20261218"
        book.save(path)
    return tmp_path


def test_which_stock_is_asked(folder):
    names = sn.known_stocks(folder)
    assert names["2330"] == "台積電"
    asked = lambda text: sn.asked_stock(text, names)
    assert asked("台積電可能走向？") == "2330" and asked("2330 明天會漲嗎") == "2330"
    assert asked("元大台灣50反1會漲還是會跌") == "00632R" and asked("0050後市") == "0050"
    assert asked("大盤可能走向") == "" and asked("台積電昨天大跌，明天會漲嗎") == "2330"
    assert sn.asked_stock("元大台灣50反1會漲嗎", {"0050": "元大台灣50"}) is None
    assert sn.asked_stock("我跟朋友達成協議，會漲嗎", {"2409": "友達"}) is None
    for text in ("台積電為什麼會跌", "台積電在哪裡", "12330會漲嗎", "友達會漲嗎", "今天大盤", "你好",
                 "我在台積電上班壓力很大，看不到前景", "台積電技術發展走向", "美股大盤後市", "台股的聯發科會漲嗎",
                 "00631L會漲嗎", "元大台灣50正2後市"):
        assert asked(text) is None


def test_answer_has_five_links_and_a_warning(folder, monkeypatch):
    titles = ("台積電營收創新高", "台積電產能滿載", "大摩調升台積電目標價", "外資買超台積電", "台積電遭求償", "台積電漲停")
    monkeypatch.setattr(sn, "fetch", lambda *_: sn.parse(feed(*[story(t, url=f"https://news.google.com/{i}") for i, t in enumerate(titles)]),
                                                         "台積電", NOW - timedelta(days=8), NOW))
    monkeypatch.setattr(sn.stocks_predict, "report", lambda *_: (["預測 2026-12-30：上漲"], 0.6, {}))
    monkeypatch.setattr(sn.stocks_predict, "advanced_lines", lambda *_: ["四個進階模型：上漲"])
    text = sn.answer("台積電可能走向", folder)
    assert text.count("https://news.google.com/") >= 5
    assert "預測 2026-12-30" in text and "四個進階模型" in text and "偏多的理由" in text and "偏空的理由" in text
    assert "不要當成買賣訊號" in text and "不是投資建議" in text


@pytest.mark.parametrize("error", [OSError("offline"), http.client.IncompleteRead(b"")])
def test_offline_news_and_broken_model_do_not_crash(folder, monkeypatch, error):
    def fail(*_):
        raise error
    monkeypatch.setattr(sn, "fetch", fail)
    monkeypatch.setattr(sn.stocks_predict, "report", fail)
    monkeypatch.setattr(sn.stocks_predict, "advanced_lines", lambda *_: [])
    text = sn.answer("2330會漲嗎", folder)
    assert "查不到" in text and "無法預測" in text


def test_five_links_when_all_news_points_one_way(monkeypatch):
    titles = ("彩晶營收創新高", "面板缺貨 彩晶受惠", "大摩調升彩晶目標價", "外資買超彩晶", "彩晶專利官司勝訴")
    monkeypatch.setattr(sn, "fetch", lambda *_: read(*map(story, titles)))
    lines = sn.news_lines("6116", {"6116": "彩晶"})
    assert sum("https://" in line for line in lines) == 5 and not any("不足" in line for line in lines)


def test_no_news_at_all(monkeypatch):
    monkeypatch.setattr(sn, "fetch", lambda *_: [])
    assert "沒有找到" in sn.news_lines("2330", {"2330": "台積電"})[0]


def test_retries_once(monkeypatch):
    calls = []
    def fail(*_, **__):
        calls.append(1)
        raise OSError("503")
    monkeypatch.setattr(sn.urllib.request, "urlopen", fail)
    monkeypatch.setattr(sn.time, "sleep", lambda _: None)
    with pytest.raises(OSError):
        sn.fetch("台積電")
    assert len(calls) == 2


def test_old_excel_uses_the_market_model(monkeypatch):
    import pandas as pd
    sys.path.append(str(sn.stocks_predict.BASE_DIR / "tranning"))
    import market_models as mm
    monkeypatch.setattr(sn.stocks_predict, "find_file", lambda *_: None)
    monkeypatch.setattr(mm, "describe", lambda p: [f"預測到 {p['last']:%Y-%m-%d} 之後"])
    asked = []

    def lines(excel, yahoo, over):
        monkeypatch.setattr(sn.stocks_predict, "read_prices", lambda _: pd.DataFrame({"date": [pd.Timestamp(excel)]}))
        monkeypatch.setattr(mm.md, "is_over", lambda *_: over)
        monkeypatch.setattr(mm, "ask", lambda symbols: (asked.extend(symbols) or ([{"last": pd.Timestamp(yahoo)}] if yahoo else []), {}))
        return NEWER("2330", None)

    assert lines("2026-12-29", "2026-12-29", False) is None and not asked              # Excel 是新的，照舊
    old = "\n".join(lines("2026-12-18", "2026-12-31", True))
    assert asked == ["2330.TW"] and "Excel 只到 2026-12-18" in old and "2026-12-31 之後" in old
    holiday = "\n".join(lines("2026-12-31", "2026-12-31", False))                       # 隔天是元旦，不能預測 1/1
    assert "預測到" in holiday and "Excel 只到" not in holiday
    assert lines("2026-12-18", None, True) is None                                     # 連不上就照舊
