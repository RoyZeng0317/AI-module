import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stock_models as sm

DAYS = 700


def walk(days, seed, start=100.0, size=0.012):
    return start * np.cumprod(1 + np.random.default_rng(seed).normal(0, size, days))


def prices(seed, days=DAYS):
    close, volume = walk(days, seed), np.random.default_rng(seed + 50).integers(900, 1100, days).astype(float)
    return pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=days), "close": close, "volume": volume, "value": close * volume})


@pytest.fixture(scope="module")
def world():
    index = pd.bdate_range("2020-06-01", periods=DAYS + 170)
    us = pd.DataFrame({s: walk(len(index), i + 200) for i, s in enumerate(sm.SYMBOLS)}, index=index)
    asia = pd.DataFrame({f"{s}{k}": walk(len(index), i * 2 + j + 300) for i, s in enumerate(sm.ASIA) for j, k in enumerate("開收")}, index=index)
    for s in sm.ASIA:   # 開盤價貼近前一天收盤價
        asia[f"{s}開"] = asia[f"{s}收"].shift(1).bfill() * (1 + np.random.default_rng(9).normal(0, 0.01, len(index)))
    return {c: prices(i) for i, c in enumerate(("0050", "2330", "00632R"))}, us, asia


def table(world, code="2330", cut=None, us=None, asia=None, target=None):
    data, us0, asia0 = world
    data = {c: p[:cut] for c, p in data.items()}
    return sm.make_table(code, data[code], us0 if us is None else us, data["0050"], data["2330"], asia0 if asia is None else asia, target)


def test_features_do_not_use_the_future(world):
    _, us, asia = world
    full = table(world)
    for cut in (200, 351, 500):
        day = full["day"][cut - 1]
        late = asia.loc[:day].copy()
        late.loc[day, [c for c in late if c.endswith("收")]] = np.nan   # 當天早上還不知道收盤價
        short = table(world, cut=cut, us=us[us.index < day], asia=late)
        np.testing.assert_allclose(short["x"].iloc[-1], full["x"].iloc[cut - 1], atol=1e-9)
        assert short["day"][-1] == day


def test_answer_is_the_next_day(world):
    result = table(world)
    close = world[0]["2330"]["close"].to_numpy()
    assert result["y"][100] == int(close[101] > close[100]) and result["day"][100] == world[0]["2330"]["date"][101]
    assert not result["usable"][-1]


def test_korea_opens_late_on_some_days():
    days = pd.DatetimeIndex(["2024-01-02", "2023-11-16", "2020-12-03", "2013-11-07", "2024-03-05"])
    assert sm.late_korea(days).tolist() == [True, True, True, True, False]


def test_target_day_after_a_holiday(world):
    target = world[0]["2330"]["date"].iloc[-1] + pd.Timedelta(days=11)
    result = table(world, target=target)
    assert result["day"][-1] == target and result["x"]["休市天數"].iloc[-1] == pytest.approx(np.log(11))


def test_without_asia_uses_the_night_model(world):
    data, us, _ = world
    result = sm.make_table("2330", data["2330"], us, data["0050"], data["2330"], None)
    assert not result["morning"].any() and not result["x"][sm.MORNING].to_numpy().any()
    assert not set(sm.MORNING) & set(sm.columns(result, False))


def test_blend_is_between_the_models():
    assert 0.3 < sm.blend([np.array([0.3]), np.array([0.7]), np.array([0.6])])[0] < 0.7


def test_broken_cache_is_downloaded_again(tmp_path, monkeypatch):
    path = tmp_path / "us.csv"
    path.write_text("a,b\nx,y\n", encoding="utf-8")
    monkeypatch.setattr(sm, "download", lambda _: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(SystemExit):
        sm.load_us(pd.Timestamp("2024-01-01"), path)
    monkeypatch.setattr(sm, "fetch_asia", lambda *_: (_ for _ in ()).throw(OSError("offline")))
    assert sm.load_asia(pd.Timestamp("2024-01-01"), path) is None


def test_train_save_resume_and_report(world, tmp_path, monkeypatch, capsys):
    tables = {c: table(world, c) for c in world[0]}
    monkeypatch.setattr(sm, "FOLDS", [("2022-09-01", "2023-01-01")])
    monkeypatch.setattr(sm.base, "TEST_START", "2023-01-01")
    fit = sm.fit_net
    monkeypatch.setattr(sm, "fit_net", lambda *a: fit(*a, epochs=5))
    saved, checked, tested = sm.train(tables, tmp_path, seeds=1)
    assert set(sm.NAMES) < set(tested["2330"]["chance"])
    assert set(sm.load_saved(tmp_path)["limits"]["2330"]) == {"綜合", "綜合（8 點前）"}   # 每日紀錄要用
    assert all(((v >= 0) & (v <= 1)).all() for v in tested["00632R"]["chance"].values())
    monkeypatch.setattr(sm, "fit_net", lambda *a: pytest.fail("應該接續，不必重練"))
    sm.train(tables, tmp_path, seeds=1)
    closed = {c: t | {"morning": np.zeros_like(t["morning"])} for c, t in tables.items()}   # 韓國休市：要用「8 點前」的模型計分
    scored = sm.evaluate(closed, "2023-01-01", None, sm.Shelf(tmp_path, tables), 1)["2330"]["chance"]
    np.testing.assert_allclose(scored["綜合"], scored["綜合（8 點前）"])
    assert not np.allclose(scored["綜合"], tested["2330"]["chance"]["綜合"])
    lines, chance = sm.report("2330", sm.load_saved(tmp_path), tables, world[1])
    assert 0 <= chance <= 1 and "LSTM" in lines[1] and "2330" in lines[0]
    old = world[1][world[1].index < tables["2330"]["day"][-1] - pd.Timedelta(days=10)]
    assert sm.report("2330", saved, tables, old)[1] is None
    assert sm.report("9999", saved, tables, world[1])[1] is None
