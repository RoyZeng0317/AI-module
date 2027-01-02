"""Kronos 回測的測試。有下載模型時會和官方程式逐項比對；沒有時只跳過那幾項。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kronos_backtest as kb

has_model = (kb.MODEL_DIR / "Kronos-small" / "model.safetensors").exists()
needs_model = pytest.mark.skipif(not has_model, reason="還沒下載 Kronos")


def make_table(days=640, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, days)))
    index = pd.bdate_range("2023-01-02", periods=days)
    opens = close * np.exp(rng.normal(0, 0.003, days))
    table = pd.DataFrame({"open": opens, "high": np.maximum(opens, close) * 1.005, "low": np.minimum(opens, close) * 0.995, "close": close}, index=index)
    table["volume"] = rng.uniform(1e6, 2e6, days) * (1 + seed)
    table["amount"] = table["volume"] * table["close"]
    return table


@pytest.fixture
def prices():
    tables = {f"{1000 + i}.TW": make_table(seed=i) for i in range(60)}
    return {"tables": tables, "names": {s: f"股{s[:4]}" for s in tables}, "failed": {}}


# ---------- 沒有偷看未來 ----------

def test_plan_only_uses_the_past(prices):
    calendar, starts, _, then = kb.plan(prices["tables"], 4)
    assert len(calendar) - 1 - starts[-1] == 20 and set(np.diff(starts)) == {20}
    for table in prices["tables"].values():                       # 竄改起點之後的資料，當時的名單不可以變
        table.loc[calendar[starts[1] + 1]:, "amount"] *= np.random.default_rng(1).uniform(0, 50)
    again = kb.plan(prices["tables"], 4)[3]
    assert again[starts[0]] == then[starts[0]] and again[starts[1]] == then[starts[1]]


def test_window_splits_past_and_future():
    table = make_table()
    past, real, entry, odd = kb.window(table, table.index, 500)
    assert past.index[-1] == table.index[500] and len(past) == kb.LOOKBACK
    assert np.allclose(real, table["close"].iloc[501:521]) and entry == table["open"].iloc[501] and not odd


def test_window_suspended_new_and_bad_prices():
    table = make_table()
    calendar = table.index
    halted = table.drop(calendar[503:506])
    real = kb.window(halted, calendar, 500)[1]
    assert np.allclose(real[2:5], table["close"].iloc[502])        # 停牌沿用前一天
    assert kb.window(table.iloc[450:], calendar, 500) is None      # 上市太短
    assert kb.window(table.drop(calendar[500]), calendar, 500) is None
    jump = table.copy()
    jump.loc[calendar[510]:, "close"] *= 2
    assert kb.window(jump, calendar, 500)[3]


# ---------- 計分 ----------

def test_score_known_answer():
    paths = np.tile(np.arange(1, 102, dtype=float)[:, None] + 49, (1, 20))      # 每天都是 50…150
    row = {r["第幾天"]: r for r in kb.score(paths, np.full(20, 145.0), 100.0)}[20]
    assert row["p10"] == pytest.approx(-0.4) and row["p90"] == pytest.approx(0.4) and row["80%寬度"] == pytest.approx(0.8)
    assert row["真實"] == pytest.approx(0.45) and not row["在80%範圍"] and row["在90%範圍"]
    assert row["在最高最低內"] and np.isnan(row["方向對"]) and row["整段在80%比例"] == 0


def test_crps_matches_definition():
    x = np.random.default_rng(0).normal(size=80)
    slow = np.abs(x - 0.3).mean() - np.abs(x[:, None] - x[None]).mean() / 2
    assert kb.crps(x, 0.3) == pytest.approx(slow)


def test_interval_treats_same_day_as_one():
    """50 檔同進同退時，誤差範圍要和 24 次測試一樣寬，不是 1200 次。"""
    low, high = kb.interval([(50 * (i % 2), 50) for i in range(24)])
    assert high - low > 0.3


def test_random_paths_are_calibrated():
    rng = np.random.default_rng(3)
    hit = []
    for i in range(300):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 81)))
        made = kb.random_paths(close[:61], 200, 20, i)
        low, high = np.quantile(made[:, -1], [.1, .9])
        hit.append(low <= close[80] <= high)
    assert 0.72 < np.mean(hit) < 0.88


def test_trade_finds_a_perfect_model_and_not_a_useless_one():
    rng, rows = np.random.default_rng(0), []
    for start in pd.bdate_range("2025-01-01", periods=12, freq="20B"):
        real = rng.normal(0, 0.1, 50)
        for key, guess in (("main", real), ("full", rng.normal(size=50))):
            rows += [{"做法": key, "起點": start, "代號": str(i), "名稱": str(i), "當時前50": True, "第幾天": 20, "p50": guess[i], "隔天開盤進場": real[i]} for i in range(50)]
    totals = kb.trade(pd.DataFrame(rows), repeats=300)[1].set_index("做法")
    assert totals.loc["main", "比多少比例的亂選好"] == 1 and totals.loc["main", "超額_低"] > 0
    assert totals.loc["full", "超額_低"] < 0 < totals.loc["full", "超額_高"]


# ---------- 整條流程（只用簡單做法，不需要模型）----------

def test_whole_run_resumes_and_writes(prices, tmp_path, monkeypatch):
    first = kb.run(prices, tmp_path / "work", "cpu", 40, 3, ["random"])
    monkeypatch.setattr(kb, "random_paths", lambda *a: pytest.fail("已經算過的不該重算"))
    again = kb.run(prices, tmp_path / "work", "cpu", 40, 3, ["random"])
    pd.testing.assert_frame_equal(first[0], again[0])
    assert len(kb.summarize(first[0])) == 8


def test_broken_file_is_recomputed(prices, tmp_path):
    first = kb.run(prices, tmp_path, "cpu", 40, 2, ["random"])[0]
    saved = next(tmp_path.glob("*.npy"))
    saved.write_bytes(saved.read_bytes()[:300])
    pd.testing.assert_frame_equal(first, kb.run(prices, tmp_path, "cpu", 40, 2, ["random"])[0])


def test_report_text_follows_the_numbers_and_escapes(prices, tmp_path):
    """壞模型不可以被寫成有用；股票名稱裡的標籤不可以變成網頁語法。"""
    import kronos_report
    prices["names"] = {s: "</script><b>" for s in prices["names"]}
    table, samples, skipped, planned = kb.run(prices, tmp_path, "cpu", 40, 3, ["random"])
    fake = table.assign(做法="main")
    fake["crps"] *= 1.5
    table = pd.concat([fake, table])
    samples |= {("main", *k[1:]): v for k, v in samples.items()}
    summary, (trades, totals) = kb.summarize(table), kb.trade(table, repeats=50)
    use = kronos_report.verdict(summary, totals)
    assert use["範圍更差"] and not use["範圍"]
    page = kronos_report.write(tmp_path / "r.html", table, summary, trades, totals, samples, skipped, planned, prices["names"], 40).read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "比簡單做法還差" in page


# ---------- 和官方程式比對 ----------

@pytest.fixture(scope="module")
def official():
    import torch
    torch.set_num_threads(4)
    return kb.load("Kronos-small", "cpu")


def inputs(lookback=90):
    tables = [make_table(seed=i) for i in (1, 2)]
    past = [t.iloc[300 - lookback:300] for t in tables]
    return past, tables[0].index[300:320]


@needs_model
def test_same_as_official_when_always_taking_the_likeliest(official):
    from model.kronos import KronosPredictor
    past, future = inputs()
    theirs = KronosPredictor(official[1], official[0], device="cpu").predict_batch(
        past, [pd.Series(p.index) for p in past], [pd.Series(future)] * 2, 20, top_k=1, top_p=1.0, verbose=False)
    ours = kb.simulate(*official, np.stack([p[kb.COLUMNS] for p in past]), np.stack([kb.stamps(p.index) for p in past]), kb.stamps(future), 3, top_k=1, top_p=1.0)
    for one, mine in zip(theirs, ours):
        assert np.allclose(mine, one["close"].to_numpy(), rtol=2e-4)


@needs_model
def test_same_spread_as_official_when_sampling(official):
    """抽樣時沒辦法逐條比，改比第 1 天與第 10 天的分布。"""
    from model.kronos import KronosPredictor
    past, future = inputs(60)
    one = past[0]
    theirs = KronosPredictor(official[1], official[0], device="cpu").predict_batch(
        [one] * 300, [pd.Series(one.index)] * 300, [pd.Series(future[:10])] * 300, 10, verbose=False)
    theirs = np.stack([t["close"] for t in theirs]) / one["close"].iloc[-1]
    ours = kb.simulate(*official, one[kb.COLUMNS].to_numpy()[None], kb.stamps(one.index)[None], kb.stamps(future[:10]), 1500)[0] / one["close"].iloc[-1]
    for day in (0, 9):
        spread = theirs[:, day].std()
        assert abs(ours[:, day].mean() - theirs[:, day].mean()) < 0.25 * spread
        assert ours[:, day].std() == pytest.approx(spread, rel=0.15)


@needs_model
def test_future_prices_cannot_change_the_forecast(official):
    table = make_table()
    made = []
    for change in (1, 3):
        later = table.copy()
        later.iloc[501:] *= change
        past = kb.window(later, later.index, 500)[0]
        made.append(kb.simulate(*official, past[kb.COLUMNS].to_numpy()[None], kb.stamps(past.index)[None], kb.stamps(table.index[501:506]), 5, seed=1))
    assert np.array_equal(*made)
