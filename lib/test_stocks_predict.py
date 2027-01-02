import json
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


def fake_us(start="2021-06-01", days=1500, seed=1):
    change = np.random.default_rng(seed).normal(0, 0.01, (days, 2))
    return pd.DataFrame(100 * np.cumprod(1 + change, axis=0), columns=["SPY", "TSM"],
                        index=pd.bdate_range(start, periods=days))


def samples(data, us=None, limit=sp.PRICE_LIMIT):
    return sp.make_samples(data, fake_us() if us is None else us, limit)


def test_answers_are_the_following_day():
    data = fake_prices()
    x, y, dates, usable = samples(data)
    assert len(x) == len(y) + 1 == len(dates) + 1 == len(usable) + 1
    first = sp.WARMUP
    assert x["漲跌幅"].iloc[0] == pytest.approx(data["close"][first - 1] / data["close"][first - 2] - 1)
    assert y[0] == (data["close"][first] > data["close"][first - 1])
    assert dates[0] == data["date"][first]


def test_us_session_ends_before_the_taiwan_open():
    data, us = fake_prices(), fake_us()
    x, _, dates, _ = samples(data, us)
    # 兩邊每天都開盤時，要用的是台股前一個交易日當晚的美股，不是同一天的
    i = us.index.get_loc(dates[5])
    assert x["SPY"].iloc[5] == pytest.approx(np.log(us["SPY"].iloc[i - 1] / us["SPY"].iloc[i - 2]))
    # 改掉答案那天（含）以後的美股，特徵不可以變
    changed = us.copy()
    changed.loc[dates[5]:] *= 2
    pd.testing.assert_frame_equal(x.iloc[:6], samples(data, changed)[0].iloc[:6])


def test_features_do_not_see_the_future():
    data = fake_prices()
    before = samples(data)[0]
    changed = data.copy()
    changed.loc[100:, ["close", "value"]] *= 1.05
    after = samples(changed)[0]
    pd.testing.assert_frame_equal(before.loc[:99], after.loc[:99])
    assert not before.loc[100].equals(after.loc[100])


def test_taiwan_holiday_adds_up_the_us_sessions():
    data, us = fake_prices(), fake_us()
    data = data.drop(index=range(80, 85)).reset_index(drop=True)   # 台股休市五天，美股照常
    x, _, dates, _ = samples(data, us)
    row = list(dates).index(data["date"][80])
    end, start = us.index.get_loc(data["date"][80]) - 1, us.index.get_loc(data["date"][79]) - 1
    assert end - start == 6
    assert x["TSM"].iloc[row] == pytest.approx(np.log(us["TSM"].iloc[end] / us["TSM"].iloc[start]))


def test_days_after_the_us_data_ends_are_not_scored():
    data, us = fake_prices(), fake_us()
    end = data["date"][100]
    _, _, dates, usable = samples(data, us.loc[:end])
    # 資料到 end 當晚為止，所以下一個交易日仍可用，再之後就不行
    assert usable[dates <= data["date"][101]].all() and not usable[dates > data["date"][101]].any()


def test_split_is_not_treated_as_a_crash():
    data = fake_prices(200)
    split = data.copy()
    split.loc[80:, "close"] /= 4
    split.loc[80:, "volume"] *= 4                 # 一股變四股，成交值不變
    x, _, dates, usable = samples(split)
    assert list(dates[~usable]) == [data["date"][80]]
    assert x["漲跌幅"].abs().max() < sp.PRICE_LIMIT
    np.testing.assert_allclose(x.iloc[-1], samples(data)[0].iloc[-1], atol=1e-9)


def test_leveraged_etf_keeps_real_moves_up_to_20_percent():
    data = fake_prices(140)
    data.loc[80:, ["close", "value"]] *= 1.18     # 兩倍槓桿 ETF 的真實大漲
    data.loc[100:, "close"] /= 22                 # 1 拆 22
    for code, excluded in (("00631L", [data["date"][100]]), ("00632R", [data["date"][80], data["date"][100]])):
        _, _, dates, usable = samples(data, limit=sp.price_limit(code))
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
        samples(fake_prices(20))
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


def test_score_against_fixed_guess():
    result = sp.score(np.array([0, 0, 1]), np.array([1, 0, 0, 1]), np.array([0.9, 0.2, 0.6, 0.1]))
    assert result["accuracy"] == 0.5 and result["baseline"] == 0.5
    assert sp.score(np.array([0]), np.array([], int), np.array([]))["days"] == 0


def test_threshold_needs_real_accuracy():
    rng = np.random.default_rng(0)
    chance = rng.uniform(0, 1, 500)
    assert sp.pick_threshold((chance > 0.5).astype(int), chance) == 0 or \
        sp.pick_threshold((chance > 0.5).astype(int), chance) < 0.01
    assert sp.pick_threshold(rng.integers(0, 2, 500), chance) is None


def test_backtest_finds_a_real_link_but_not_a_fake_one():
    data = fake_prices(1500, start="2020-01-02")
    us = fake_us("2019-06-03", 2000)
    assert not sp.beats_baseline(sp.backtest(*known(data, us))["all"])
    # 讓台股跟著前一晚的美股走
    night = np.log(us["TSM"]).diff().shift(1).reindex(data["date"]).to_numpy()
    data["close"] = 20 * np.cumprod(1 + night)
    data["value"] = data["close"] * data["volume"]
    result = sp.backtest(*known(data, us))
    assert result["all"]["accuracy"] > 0.85 and sp.beats_baseline(result["all"])


def known(data, us):
    x, y, dates, usable = samples(data, us)
    return x[:-1][usable], y[usable], dates[usable]


def test_run_needs_the_latest_us_session(tmp_path, capsys):
    data, us = fake_prices(1500, start="2020-01-02"), fake_us("2019-06-03", 2000)
    write_excel(tmp_path / "1234-a.xlsx", data)
    chance, _ = sp.run("1234", tmp_path, us)
    assert 0 < chance < 1 and "這一天已經過去了" in capsys.readouterr().out
    chance, _ = sp.run("1234", tmp_path, us[us.index < data["date"].iloc[-1]])
    assert chance is None and "還不能預測" in capsys.readouterr().out


def test_us_holidays():
    # 台股 7/7（一）開盤前，最後一場美股是 7/3：7/4 國慶日休市
    assert pd.Timestamp("2025-07-07") - sp.US_BUSINESS_DAY == pd.Timestamp("2025-07-03")
    assert pd.Timestamp("2026-12-21") - sp.US_BUSINESS_DAY == pd.Timestamp("2026-12-18")


def test_damaged_us_file_is_downloaded_again(tmp_path, monkeypatch):
    path = tmp_path / "us.csv"
    good = pd.DataFrame(1.0, index=pd.bdate_range("2026-01-01", "2026-12-18"), columns=sp.US_SYMBOLS)
    needed = pd.Timestamp("2026-12-18")
    text = good.to_csv()
    monkeypatch.setattr(sp, "download_us", lambda p: Path(p).write_text(text, encoding="utf-8"))
    for damaged in ("", "<html>", text.splitlines()[0], text[:-30], "date,SPY\n2026-12-18,1\n"):
        path.write_text(damaged, encoding="utf-8")
        assert len(sp.load_us(needed, path)) == len(good)

    def offline(path):
        raise OSError("offline")
    monkeypatch.setattr(sp, "download_us", offline)
    assert len(sp.load_us(pd.Timestamp("2026-12-24"), path)) == len(good)   # 離線時先用舊資料
    path.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="無法下載美股資料"):
        sp.load_us(needed, path)


def yahoo_reply(days, end_hour=16):
    stamps = [int(pd.Timestamp(f"{day} 09:30", tz="America/New_York").timestamp()) for day in days]
    end = int(pd.Timestamp(f"{days[-1]} {end_hour}:00", tz="America/New_York").timestamp())
    return json.dumps({"chart": {"result": [{
        "timestamp": stamps, "meta": {"currentTradingPeriod": {"regular": {"start": stamps[-1], "end": end}}},
        "indicators": {"quote": [{"close": [100.0 + i for i in range(len(days))]}]}}]}}), end


def test_yahoo_price_during_the_session_is_not_a_close():
    reply, end = yahoo_reply(["2026-07-01", "2026-07-02"])
    assert list(sp.parse_yahoo(reply, end - 60).index) == ["2026-07-01"]
    assert list(sp.parse_yahoo(reply, end).index) == ["2026-07-01", "2026-07-02"]


def test_backup_is_used_when_yahoo_fails(tmp_path, monkeypatch, capsys):
    def blocked():
        raise OSError("429")
    table = pd.DataFrame(1.0, index=["2026-12-17", "2026-12-18"], columns=sp.US_SYMBOLS)
    table.loc["2026-12-18", "TSM"] = np.nan        # 其中一檔還沒更新，那天就不能用
    monkeypatch.setattr(sp, "from_yahoo", blocked)
    monkeypatch.setattr(sp, "from_backup", lambda: table)
    sp.download_us(tmp_path / "us.csv")
    assert sp.read_us(tmp_path / "us.csv").index[-1] == pd.Timestamp("2026-12-17")
    assert "備用來源" in capsys.readouterr().out


def test_old_gap_only_affects_that_symbol(tmp_path, monkeypatch):
    table = pd.DataFrame(1.0, index=["2026-12-16", "2026-12-17", "2026-12-18"], columns=sp.US_SYMBOLS)
    table.loc["2026-12-17"] = 2.0
    table.loc["2026-12-17", "TSM"] = np.nan
    monkeypatch.setattr(sp, "from_yahoo", lambda: table)
    sp.download_us(tmp_path / "us.csv")
    saved = sp.read_us(tmp_path / "us.csv").loc["2026-12-17"]
    assert saved["TSM"] == 1.0 and saved["SPY"] == 2.0
