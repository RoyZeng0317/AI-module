"""用合成的假資料檢查：不會偷看未來、分割與停牌、訓練到預測整條流程、查代號與聊天問法。不連網路。"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import market_data as md
import market_models as mm


def prices(days, seed, drive=None, start=100.0):
    rng = np.random.default_rng(seed)
    move = rng.normal(0, 0.01, len(days)) + (0 if drive is None else drive)
    close = start * np.exp(np.cumsum(move))
    opened = close * np.exp(rng.normal(0, 0.003, len(days)))
    return pd.DataFrame({"open": opened, "high": np.maximum(opened, close) * 1.002, "low": np.minimum(opened, close) * 0.998,
                         "close": close, "volume": rng.integers(1000, 9000, len(days)).astype(float), "adjusted": close}, index=days)


@pytest.fixture(scope="module")
def world():
    """假的市場：台股隔天會跟著前一晚的 SPY 走。"""
    days = pd.bdate_range("2018-01-01", "2026-06-30")
    signals = {s: prices(days, i) for i, s in enumerate(md.signal_symbols("台股"))}
    spy = np.log(signals["SPY"]["close"]).diff().shift(1).fillna(0).to_numpy()
    stocks = {f"{9000 + i}.TW": prices(days, 100 + i, 1.5 * spy) for i in range(6)}
    return days, signals, stocks


def test_no_future_data(world):
    days, signals, stocks = world
    data = stocks["9000.TW"]
    full = md.make_table("9000.TW", data, signals)
    for i in (400, 1000, 1800):
        day = full["day"][i]
        cut = {}
        for name, table in signals.items():
            opened = name in md.MARKETS["台股"]["open"]
            table = table[table.index <= day if opened else table.index < day].copy()
            if opened:
                table.loc[table.index == day, ["high", "low", "close", "adjusted"]] = np.nan
            cut[name] = table
        again = md.make_table("9000.TW", data[data.index < day], cut, target=day)
        np.testing.assert_allclose(full["x"].iloc[i], again["x"].iloc[-1], rtol=1e-3, atol=1e-3)


def test_split_halt_and_late_data(world):
    days, signals, stocks = world
    data = stocks["9001.TW"].copy()
    data.iloc[1000:, data.columns.get_loc("adjusted")] /= 4        # 沒有還原的分割
    data.iloc[1200:1205, data.columns.get_loc("volume")] = 0       # 停牌
    table = md.make_table("9001.TW", data, signals)
    assert not table["usable"][999] and table["move"][999] == 0
    assert len(table["x"]) == len(data) - 5
    assert np.isfinite(table["x"]["20日波動"].iloc[1100])
    old = {k: v[v.index < days[-1]] if k == "SPY" else v for k, v in signals.items()}
    assert not md.make_table("9001.TW", stocks["9001.TW"], old)["ready"]     # 少了前一晚的美股
    with pytest.raises(md.NoData):
        md.make_table("9001.TW", stocks["9001.TW"], signals, target=days[-1])
    with pytest.raises(md.NoData):
        md.make_table("9001.TW", stocks["9001.TW"].iloc[:10], signals)


def reply(closes, now_open, day_count=3, **meta):
    start = int(pd.Timestamp("2026-06-01 09:00", tz="Asia/Tokyo").timestamp())
    stamps = [start + 86400 * i for i in range(day_count)]
    quote = {k: list(closes) for k in ("open", "high", "low", "close", "volume")}
    return json.dumps({"chart": {"result": [{"timestamp": stamps, "indicators": {"quote": [quote]}, "meta": {
        "exchangeTimezoneName": "Asia/Tokyo", "instrumentType": "INDEX",
        "currentTradingPeriod": {"regular": {"start": stamps[-1], "end": stamps[-1] + 6 * 3600}}, **meta}}]}}), stamps[-1] + now_open


def test_parse_unfinished_day():
    text, during = reply([100, 101, 102], 600)
    assert len(md.parse(text, during)[0]) == 2                      # 盤中價不能當收盤價
    kept = md.parse(text, during, keep_open=True)[0]
    assert kept["open"].iloc[-1] == 102 and np.isnan(kept["close"].iloc[-1])
    assert len(md.parse(text, during + 7 * 3600)[0]) == 3
    text, during = reply([100, None, 102], 7 * 3600)
    assert len(md.parse(text, during)[0]) == 2


def futures_row(day, month, close, spread, volume, session="position"):
    return {"date": day, "futures_id": "TX", "contract_date": month, "open": close, "max": close, "min": close, "close": close,
            "spread": spread, "spread_per": 0, "volume": volume, "settlement_price": 0, "open_interest": 0, "trading_session": session}


def test_taifex_rolls_without_fake_moves_and_night_belongs_to_next_day():
    table = md.read_taifex([
        futures_row("2026-12-16", "202612", 100.0, 1.0, 900), futures_row("2026-12-16", "202701", 200.0, 2.0, 100),
        futures_row("2026-12-17", "202701", 204.0, 4.0, 900), futures_row("2026-12-17", "202701", 202.0, 2.0, 500, "after_market"),
        futures_row("2026-12-17", "202701W1", 300.0, 99.0, 9999), futures_row("2026-12-17", "202701/202702", 1.0, 0.0, 9999),
        futures_row("2026-12-17", "202702", 0.0, 0.0, 9999), futures_row("2026-12-18", "202701", 206.0, 2.0, 500, "after_market")])
    assert table["close"].tolist()[:2] == [100, 204] and np.isnan(table["close"].iloc[2])      # 換月不是漲一倍；只有夜盤的日子還沒有收盤價
    np.testing.assert_allclose(table["move"][:2], [1 / 99, 4 / 200])
    assert np.isnan(table["night"].iloc[0]) and table["night"].iloc[1:].tolist() == pytest.approx([0.01, 2 / 204])


def test_missing_last_close_is_taken_from_the_quote():
    days = [1798592400, 1798678800]                                    # 台北 12/30、12/31 09:00
    bars = {"open": [90.5, None], "high": [91.7, None], "low": [89.8, None], "close": [91.5, None], "volume": [7, None]}
    meta = {"exchangeTimezoneName": "Asia/Taipei", "instrumentType": "ETF", "regularMarketTime": 1798695001, "regularMarketPrice": 90.9,
            "regularMarketDayHigh": 91.35, "regularMarketDayLow": 89.95, "regularMarketVolume": 5,
            "currentTradingPeriod": {"regular": {"start": days[1], "end": 1798695000}}}
    reply = json.dumps({"chart": {"result": [{"meta": meta, "timestamp": days, "indicators": {"quote": [bars]}}]}})
    assert md.parse(reply, 1798700000)[0]["close"].tolist() == [91.5, 90.9]
    assert md.parse(reply, 1798690000)[0]["close"].tolist() == [91.5]      # 還沒收盤，不能拿盤中價
    meta["regularMarketTime"] = days[0]
    assert len(md.parse(json.dumps({"chart": {"result": [{"meta": meta, "timestamp": days, "indicators": {"quote": [bars]}}]}}), 1798700000)[0]) == 1


@pytest.mark.parametrize("message, symbol", [("美股會漲嗎", "^GSPC"), ("日股明天會漲嗎", "^N225"), ("日股豐田會漲嗎", "7203.T"), ("美股NVDA會漲嗎", "NVDA")])
def test_asking_about_a_whole_market(message, symbol):
    assert mm.asked_symbol(message) == symbol


def test_taifex_keeps_downloaded_days_when_finmind_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(md, "TAIFEX_SAVED", tmp_path)

    def use(answer):
        monkeypatch.setattr(md.urllib.request, "urlopen", answer)
        md.taifex.cache_clear()
        table, _ = md.fetch_taifex("TXF.TW")
        md.taifex.cache_clear()
        return table

    def refuse(*_, **__):
        raise md.urllib.error.HTTPError("x", 402, "Payment Required", None, None)

    last = pd.read_csv(md.TAIFEX_FILE, encoding="utf-8-sig", parse_dates=["日期"])["日期"].max()
    day = f"{last + pd.Timedelta(days=1):%Y-%m-%d}"
    assert use(refuse).index[-1] == last
    reply = lambda request, **_: io.BytesIO(json.dumps({"data": [futures_row(day, "209901", 100.0, 1.0, 9)] if "data_id=TX" in request.full_url else []}).encode())
    assert use(reply).index[-1] == pd.Timestamp(day)
    assert use(refuse)["close"].iloc[-1] == 100                     # 上次抓到的還在


def test_missing_futures_day_is_refused(monkeypatch):
    days = pd.bdate_range("2026-10-01", periods=60)
    data = pd.DataFrame({"close": 1.0}, index=days.delete(40))
    monkeypatch.setattr(mm, "load", lambda *_: {})
    monkeypatch.setattr(md, "fetch_signals", lambda *_: {"^TWII": pd.DataFrame({"close": 1.0}, index=days)})
    monkeypatch.setattr(md, "fetch_many", lambda *_: ({"TXF.TW": (data, "FUTURE")}, {}))
    done, bad = mm.ask(["TXF.TW"])
    assert not done and f"缺少 {days[40]:%Y-%m-%d}" in bad["TXF.TW"]


def test_works_without_night_session(world):
    days, signals, stocks = world
    table = md.make_table("9002.TW", stocks["9002.TW"], signals)
    assert table["ready"] and "台指期夜盤" in table["late"]


def test_next_day():
    day = pd.Timestamp
    assert md.next_day(day("2026-12-31"), "台股") == day("2027-01-04")       # 元旦是星期五
    assert md.next_day(day("2026-12-30"), "日股") == day("2027-01-04")
    assert md.next_day(day("2026-12-24"), "美股") == day("2026-12-28")


def test_threshold_needs_to_beat_fixed_guess():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(400), 5)
    up = rng.random(2000) < 0.1                                    # 幾乎不動的股票：永遠猜沒漲就有九成
    assert mm.pick_threshold(up, np.full(2000, 0.1), np.zeros(2000, bool), day) is None
    up = rng.random(2000) < 0.5
    good = np.where(rng.random(2000) < 0.9, up, ~up)
    assert mm.pick_threshold(up, np.where(good, 0.8, 0.2), np.ones(2000, bool), day) is not None


def test_margin_counts_days_not_stocks():
    one = np.random.default_rng(0).choice([-1.0, 1.0], 300)
    assert mm.day_margin(np.repeat(one, 50), np.repeat(np.arange(300), 50)) == pytest.approx(mm.day_margin(one, np.arange(300)), rel=0.01)


def test_train_then_predict(world, tmp_path, monkeypatch):
    days, signals, stocks = world
    raw = {s: (t, "EQUITY") for s, t in stocks.items()} | {"9009.TW": (stocks["9000.TW"].iloc[:5], "EQUITY")}
    tables, bad = mm.build_tables(raw, signals)
    assert len(tables) == 6 and "9009.TW" in bad
    results = mm.train_market("台股", tables, 2, tmp_path)
    s = mm.grade_result(results["測試"], None)["all"]
    assert s["accuracy"] > s["baseline"] + 0.05                    # 假資料真的有規律，要學得到

    today = {k: v.copy() for k, v in signals.items()}
    monkeypatch.setattr(md, "fetch_signals", lambda market, start: today)
    monkeypatch.setattr(md, "fetch_many", lambda symbols, *a: ({s: raw[s] for s in symbols if s in raw}, {s: "沒有" for s in symbols if s not in raw}))
    done, bad = mm.ask(["9000.TW", "9009.TW", "8888.TW", "0700.HK"], folder=tmp_path, now=pd.Timestamp("2026-07-01 07:00", tz="Asia/Taipei"))
    assert [p["symbol"] for p in done] == ["9000.TW"] and set(bad) == {"9009.TW", "8888.TW", "0700.HK"}
    assert done[0]["day"] == days[-1] + pd.offsets.BDay(1) and done[0]["late"]      # 還沒有當天日韓的開盤價
    assert "9000.TW" in mm.describe(done[0])[0]
    whole = np.concatenate([t["x"].to_numpy("f4")[-1:] for t in tables if t["symbol"] == "9000.TW"])
    assert done[0]["chance"] == pytest.approx(float(mm.predict(mm.load("台股", tmp_path)["model"], whole)[0]))


def test_stale_or_closed_day_is_refused(world, tmp_path, monkeypatch):
    days, signals, stocks = world
    monkeypatch.setattr(mm, "load", lambda *a: {"columns": [], "each": {}})
    monkeypatch.setattr(md, "fetch_signals", lambda market, start: signals)
    monkeypatch.setattr(md, "fetch_many", lambda symbols, *a: ({s: (stocks["9000.TW"].iloc[:-20], "EQUITY") for s in symbols}, {}))
    done, bad = mm.ask(["9000.TW"], folder=tmp_path, now=pd.Timestamp("2026-07-01 07:00", tz="Asia/Taipei"))
    assert not done and "已經收盤" in bad["9000.TW"]               # 停牌的股票不能「預測」過去的日子
    done, bad = mm.ask(["9000.TW"], day=pd.Timestamp("2026-07-04"), folder=tmp_path)
    assert "沒有開市" in bad["9000.TW"]
    assert md.is_over(pd.Timestamp("2026-12-30"), "期貨", pd.Timestamp("2026-12-31 06:30", tz="Asia/Taipei"))
    assert not md.is_over(pd.Timestamp("2026-12-31"), "日股", pd.Timestamp("2026-12-31 07:30", tz="Asia/Taipei"))


def test_evening_price_is_added_before_tokyo_opens(monkeypatch):
    """台北 7:30 時，Yahoo 還沒把紐約那天算成結束，要自己補上日經期貨 16:00 的價格。"""
    hours = pd.date_range("2026-12-30 10:00", "2026-12-30 18:00", freq="h", tz="America/New_York")
    text = json.dumps({"chart": {"result": [{"timestamp": [int(t.timestamp()) for t in hours], "indicators": {"quote": [{"close": [float(t.hour) for t in hours]}]}}]}})
    monkeypatch.setattr(md, "ask_yahoo", lambda address: text)
    table = pd.DataFrame({k: [1.0] for k in ("open", "high", "low", "close", "volume", "adjusted")}, index=[pd.Timestamp("2026-12-29")])
    now = pd.Timestamp("2026-12-31 07:30", tz="Asia/Taipei").timestamp()
    fixed = md.add_evening("NIY=F", table, now)
    assert fixed.index[-1] == pd.Timestamp("2026-12-30") and fixed["close"].iloc[-1] == 15
    assert len(md.add_evening("NIY=F", table, now - 4 * 3600)) == 1        # 紐約還沒 17:00


def test_shipped_models_match_features():
    for market in md.MARKETS:
        info = mm.load(market)
        assert len(info["columns"]) == info["model"]["xgb"].num_features() == len(info["model"]["line"].weight)
        assert info["scores"]["測試"] and info["each"]


def test_symbols():
    assert md.resolve("2330") == "2330.TW" and md.resolve("6488") == "6488.TWO" and md.resolve("7203") == "7203.T"
    assert md.resolve("長榮") == "2603.TW" and md.resolve("豐田") == "7203.T" and md.resolve("aapl") == "AAPL" and md.resolve("brk.b") == "BRK-B"
    assert [md.market_of(s) for s in ("0050.TW", "7203.T", "PLTR", "ES=F", "0700.HK")] == ["台股", "日股", "美股", "期貨", None]


@pytest.mark.parametrize("text, symbol", [
    ("長榮會漲嗎", "2603.TW"), ("請問NVDA明天會漲嗎", "NVDA"), ("7203.T 走勢", "7203.T"), ("豐田股價預測", "7203.T"), ("ES=F 看漲嗎", "ES=F"),
    ("世界先進會漲嗎", "5347.TWO"), ("00878會漲嗎", "00878.TW"), ("AI 會漲嗎", None), ("房價會漲嗎", None), ("2027年會漲嗎", None),
    ("大同小異的東西會漲嗎", None), ("統一發票會漲嗎", None), ("我的體重會漲嗎", None),
    ("RTX 4060 會漲嗎", None), ("USB 線會漲嗎", None), ("房子 3008 萬會漲嗎", None), ("微軟 Office 訂閱費會漲嗎", None), ("特斯拉的車會不會再漲", None),
    ("台積電ADR會漲嗎", "TSM"), ("明天聯發科會漲嗎", "2454.TW"), ("你覺得長榮海運會漲嗎", "2603.TW"), ("那長榮呢會漲嗎", "2603.TW"),
    ("幫我看一下長榮會不會漲", "2603.TW"), ("日股豐田會漲嗎", "7203.T"), ("tsla會漲嗎", "TSLA"), ("幫我預測長榮", "2603.TW"), ("台指期會漲嗎", "TXF.TW")])
def test_asked_symbol(text, symbol):
    assert mm.asked_symbol(text) == symbol


@pytest.mark.parametrize("text, symbol", [
    ("台股2603會漲嗎", "2603.TW"), ("台股長榮會漲嗎", "2603.TW"), ("2330.T 會漲嗎", "2330.T"), ("台積電ADR會漲嗎", "TSM"),
    ("台股會漲嗎", "^TWII"), ("大盤可能走向", "^TWII"), ("2330會漲嗎", None), ("2330.TW會漲嗎", None)])
def test_chat_picks_the_right_market(text, symbol, monkeypatch):
    import stocks_news
    asked = []
    monkeypatch.setattr(mm, "lines_for", lambda s: asked.append(s) or ["預測"])
    monkeypatch.setattr(stocks_news, "known_stocks", lambda *a: {"2330": "台積電"})
    monkeypatch.setattr(stocks_news, "news_lines", lambda *a, **k: ["新聞"])
    monkeypatch.setattr(stocks_news, "newer_lines", lambda *a: None)
    monkeypatch.setattr(stocks_news.stocks_predict, "report", lambda *a: [["Excel"]])
    monkeypatch.setattr(stocks_news.stocks_predict, "advanced_lines", lambda *a: [])
    assert stocks_news.answer(text) and asked == ([symbol] if symbol else [])
