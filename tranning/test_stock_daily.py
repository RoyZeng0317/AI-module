import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stock_daily as sd


def table(days, start="2026-12-01", close=100.0):
    return pd.DataFrame({"date": pd.bdate_range(start, periods=days), "close": close + np.arange(days), "volume": 10.0, "value": 1000.0})


def yahoo(days):
    stamps = [int(pd.Timestamp(f"{d} 09:00", tz="Asia/Taipei").timestamp()) for d in days]
    quote = {k: [100.0 + i for i in range(len(days))] for k in ("open", "high", "low", "close")} | {"volume": [5000] * len(days)}
    return {"timestamp": stamps, "indicators": {"quote": [quote]}, "meta": {"regularMarketTime": stamps[-1], "regularMarketPrice": 999.0, "previousClose": 555.0}}


def test_today_is_ignored_until_the_market_closes():
    reply = yahoo(["2026-12-29", "2026-12-30"])
    at = lambda clock: pd.Timestamp(f"2026-12-30 {clock}", tz="Asia/Taipei").timestamp()
    assert len(sd.parse_taiwan(reply, at("10:00"))) == 1
    late = sd.parse_taiwan(reply, at("15:00"))
    assert len(late) == 2 and late["volume"].iloc[0] == 5 and late["value"].iloc[1] == 505


def test_extend_adds_days_and_refuses_a_split():
    old, new = table(10), table(13).assign(volume=5.0, value=500.0)
    joined = sd.extend(old, new, "2330")
    assert len(joined) == 13 and joined["volume"].iloc[-1] == 10 and joined["value"].iloc[-1] == 1000
    with pytest.raises(SystemExit):
        sd.extend(old, new.assign(close=new["close"] / 4), "0050")
    with pytest.raises(SystemExit):
        sd.extend(old, table(5, "2027-03-01"), "0050")


def test_threshold_reaches_the_goal():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < truth).astype(int)
    limit = sd.threshold_for(y, truth)
    sure = np.abs(truth - 0.5) >= limit
    assert ((truth >= 0.5) == y)[sure].mean() >= 0.9 and sure.sum() >= 100
    assert sd.threshold_for(rng.integers(0, 2, 5000), truth) is None


def test_threshold_counts_tied_days_together():
    chance = np.r_[np.full(100, 0.9), np.full(20, 0.8)]
    y = np.r_[np.ones(100), np.ones(12), np.zeros(8)].astype(int)
    assert sd.threshold_for(y, chance) == pytest.approx(0.3)            # 112／120
    y = np.r_[np.ones(100), np.ones(5), np.zeros(15)].astype(int)       # 105／120 不到九成，不能只取前幾天
    assert sd.threshold_for(y, chance) == pytest.approx(0.4)


def test_a_stock_with_an_old_close_is_skipped(monkeypatch):
    seen = []
    monkeypatch.setattr(sd.models, "make_table", lambda code, *_: seen.append(code) or {"x": pd.DataFrame({"a": [np.nan]})})
    saved = {"models": {"tabular": {("XGBoost", c, True): 0 for c in ("0050", "2330", "6116")}}}
    prices = {"0050": table(10), "2330": table(10), "6116": table(9)}
    sd.predict(saved, {}, prices, None, None, None, None)
    assert seen == ["0050", "2330"]
    assert sd.predict(saved, {}, prices | {"0050": table(9)}, None, None, None, None) == [] and len(seen) == 2


def test_answers_are_filled_only_after_the_day():
    row = {"代號": "2330", "預測": "漲", "有把握": "是", "前收盤": 1.0}
    log = pd.DataFrame([row | {"日期": d} for d in ("2026-12-02", "2026-12-05", "2026-12-31")], columns=sd.COLUMNS)
    done = sd.answer(log, {"2330": table(10)})
    assert done["結果"].tolist()[:2] == ["對", "休市"] and pd.isna(done["結果"].iloc[2])
    assert "1／1 對" in sd.show(done)[1]


def test_log_survives_a_round_trip(tmp_path):
    row = {"日期": "2026-12-02", "代號": "0050", "預測": "漲", "有把握": "否", "前收盤": 1.0}
    path = tmp_path / "a" / "daily.csv"
    sd.write_log(pd.DataFrame([row], columns=sd.COLUMNS), path)
    log = sd.read_log(path)
    assert log["代號"].iloc[0] == "0050" and pd.isna(log["結果"].iloc[0])
    assert sd.answer(log, {"0050": table(10)})["結果"].iloc[0] == "對"


def test_a_day_yahoo_lost_is_filled_or_stops(monkeypatch, tmp_path):
    days = ["2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"]
    now = pd.Timestamp("2026-12-30 15:00", tz="Asia/Taipei").timestamp()

    def lost(day):
        daily = yahoo(days)
        for column in daily["indicators"]["quote"][0].values():
            column[days.index(day)] = None
        replies = {"range=3mo&interval=1d": daily, "range=1d&interval=5m": yahoo(days[-1:]), "range=1mo&interval=5m": yahoo(days)}
        monkeypatch.setattr(sd, "ask_yahoo", lambda _, options: replies[options])

    lost("2026-12-29")
    filled = sd.fetch_taiwan("0050", now, tmp_path)
    assert filled["close"].iloc[2] == 555 and filled["volume"].iloc[2] == 5
    lost("2026-12-30")
    assert sd.fetch_taiwan("0050", now)["close"].iloc[3] == 999
    lost("2026-12-24")
    with pytest.raises(SystemExit):
        sd.fetch_taiwan("0050", now)
    assert sd.fetch_taiwan("0050", now, tmp_path)["close"].iloc[0] == 100   # 之前存過就不受影響


def test_a_missing_day_is_not_called_a_holiday(monkeypatch):
    whole = table(60)
    monkeypatch.setattr(sd.base, "find_file", lambda code, _: code)
    monkeypatch.setattr(sd.base, "read_prices", lambda code: whole[:50])
    monkeypatch.setattr(sd, "fetch_taiwan", lambda code, *_: whole.drop(55) if code == "6116" else whole)
    assert set(sd.load_prices(["6116", "2409"])) == {"0050", "2330", "2409"}
