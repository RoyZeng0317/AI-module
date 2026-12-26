import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stocks_predict as sp


def fake_prices(days=120, seed=0, start="2022-01-03"):
    change = np.random.default_rng(seed).normal(0, 0.015, days)
    close = 20 * np.cumprod(1 + change)
    volume = np.full(days, 1000.0)
    return pd.DataFrame({"date": pd.bdate_range(start, periods=days), "close": close,
                         "volume": volume, "value": close * volume})


def write_excel(path, data):
    table = data.rename(columns={"date": "日期", "close": "未調整收盤價(元)",
                                 "volume": "當日成交量", "value": "當日成交值"})
    table["日期"] = table["日期"].dt.strftime("%Y/%m/%d")
    with pd.ExcelWriter(path) as book:
        table.to_excel(book, startrow=1, index=False)


def test_answers_are_the_following_day():
    data = fake_prices()
    x, y, dates, usable = sp.make_samples(data)
    assert x.shape == (len(data) - sp.WARMUP - sp.WINDOW + 1, sp.WINDOW, len(sp.FEATURES))
    assert len(x) == len(y) + 1 == len(dates) + 1
    first = sp.WARMUP + sp.WINDOW
    # 第一個視窗的最後一天是 first-1，答案是 first 那天
    assert x[0, -1, 0] == pytest.approx(data["close"][first - 1] / data["close"][first - 2] - 1, rel=1e-4)
    assert y[0] == (data["close"][first] > data["close"][first - 1])
    assert dates[0] == data["date"][first]


def test_features_do_not_see_the_future():
    data = fake_prices()
    before = sp.make_samples(data)[0]
    changed = data.copy()
    changed.loc[100:, ["close", "value"]] *= 1.05
    after = sp.make_samples(changed)[0]
    last_safe = 100 - sp.WARMUP - sp.WINDOW + 1   # 這些視窗都在第 100 天之前結束
    np.testing.assert_array_equal(before[:last_safe], after[:last_safe])
    assert not np.array_equal(before[last_safe], after[last_safe])


def test_split_is_not_treated_as_a_crash():
    data = fake_prices(140)
    plain, _, _, _ = sp.make_samples(data)
    split = data.copy()
    split.loc[80:, "close"] /= 4
    split.loc[80:, "volume"] *= 4                 # 一股變四股，成交值不變
    x, _, dates, usable = sp.make_samples(split)
    assert list(dates[~usable]) == [data["date"][80].to_datetime64()]
    assert np.abs(x[:, :, 0]).max() < sp.PRICE_LIMIT
    np.testing.assert_allclose(x[-1], plain[-1], atol=1e-5)


def test_leveraged_etf_keeps_real_moves_up_to_20_percent():
    data = fake_prices(140)
    data.loc[80:, ["close", "value"]] *= 1.18     # 兩倍槓桿 ETF 的真實大漲
    data.loc[100:, "close"] /= 22                 # 1 拆 22
    day = lambda i: data["date"][i].to_datetime64()
    for code, excluded in (("00631L", [day(100)]), ("00632R", [day(80), day(100)])):
        _, _, dates, usable = sp.make_samples(data, sp.price_limit(code))
        assert list(dates[~usable]) == excluded


def test_read_prices_sorts_and_drops_halted_days(tmp_path):
    data = fake_prices(60)
    data.loc[10, ["volume", "value"]] = 0
    write_excel(tmp_path / "1234-a.xlsx", data[::-1])
    result = sp.read_prices(tmp_path / "1234-a.xlsx")
    assert len(result) == 59 and result["date"].is_monotonic_increasing


def test_bad_input_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="找不到股票"):
        sp.find_file("9999", tmp_path)
    with pytest.raises(SystemExit, match="至少需要"):
        sp.make_samples(fake_prices(20))
    pd.DataFrame({"a": [1]}).to_excel(tmp_path / "1111-a.xlsx")
    with pytest.raises(SystemExit, match="欄位不符"):
        sp.read_prices(tmp_path / "1111-a.xlsx")


def test_numbers_with_commas_are_read(tmp_path):
    data = fake_prices(60).astype({"volume": object})
    data.loc[5, "volume"] = "12,345"
    write_excel(tmp_path / "1234-a.xlsx", data)
    assert sp.read_prices(tmp_path / "1234-a.xlsx")["volume"][5] == 12345


@pytest.mark.parametrize("column", ["date", "close", "volume", "value"])
def test_blank_cells_stop_instead_of_dropping_days(tmp_path, column):
    data = fake_prices(60)
    data.loc[59, column] = None
    write_excel(tmp_path / "1234-a.xlsx", data)
    with pytest.raises(SystemExit, match="第 62 列"):
        sp.read_prices(tmp_path / "1234-a.xlsx")


def test_newest_file_is_used(tmp_path):
    for name in ("2409-20100105-20250101.xlsx", "~$2409-20090105-20261218.xlsx",
                 "2409-20090105-20260929.xlsx", "2409-20090105-20261218.xlsx"):
        (tmp_path / name).touch()
    assert sp.find_file("2409", tmp_path).name.endswith("20261218.xlsx")


def test_date_split_has_no_overlap():
    dates = pd.date_range("2022-12-30", "2025-01-02").to_numpy()
    train, val, test = sp.split_by_date(dates)
    assert (train.astype(int) + val + test == 1).all()
    assert dates[train].max() < dates[val].min() and dates[val].max() < dates[test].min()


def test_score_against_fixed_guess():
    result = sp.score(np.array([0, 0, 1]), np.array([1, 0, 0, 1]), np.array([0.9, 0.2, 0.6, 0.1]))
    assert result["accuracy"] == 0.5 and result["baseline"] == 0.5
    assert (result["said_up"], result["said_up_correct"]) == (2, 1)


def test_train_then_predict_give_the_same_answer(tmp_path):
    pytest.importorskip("tensorflow")
    write_excel(tmp_path / "1234-a.xlsx", fake_prices(900, start="2022-01-03"))
    first = sp.train("1234", epochs=1, data_dir=tmp_path, out_dir=tmp_path / "runs", verbose=0)
    second = sp.predict("1234", data_dir=tmp_path, out_dir=tmp_path / "runs")
    assert 0 < first < 1 and second == pytest.approx(first, abs=1e-5)
    (tmp_path / "runs" / "1234.json").write_text("{}")
    with pytest.raises(SystemExit, match="請重新訓練"):
        sp.predict("1234", data_dir=tmp_path, out_dir=tmp_path / "runs")
    with pytest.raises(SystemExit, match="還沒訓練過"):
        sp.predict("5678", data_dir=tmp_path, out_dir=tmp_path / "runs")
