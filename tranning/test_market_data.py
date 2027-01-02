"""股價來源的異常情況：回傳網頁、空的結果、重複的日子、存檔壞掉。全部用假的回覆，不連網。"""
import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

import market_data as md
import stocks_predict

ZONE = "Asia/Taipei"


def chart(days, closes, *, ended=True, **meta):
    stamps = [int(pd.Timestamp(f"{d} 09:00", tz=ZONE).timestamp()) for d in days]
    end = stamps[-1] + 4 * 3600 + 1800
    quote = {k: closes for k in ("open", "high", "low", "close", "volume")}
    body = {"meta": {"exchangeTimezoneName": ZONE, "instrumentType": "EQUITY",
                     "currentTradingPeriod": {"regular": {"start": stamps[-1], "end": end}}, **meta},
            "timestamp": stamps, "indicators": {"quote": [quote]}}
    return json.dumps({"chart": {"result": [body]}}).encode(), end + (1 if ended else -60)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda s: None)


def test_duplicate_days_keep_the_last_price():
    reply, now = chart(["2026-12-30", "2026-12-31", "2026-12-31"], [10, 11, 12])
    table, kind = md.parse(reply, now)
    assert list(table["close"]) == [10, 12] and kind == "EQUITY"


def test_unfinished_day_is_dropped_or_keeps_only_the_open():
    reply, now = chart(["2026-12-30", "2026-12-31"], [10, 11], ended=False)
    assert list(md.parse(reply, now)[0]["close"]) == [10]
    table, _ = md.parse(reply, now, keep_open=True)
    assert table["open"].iloc[-1] == 11 and np.isnan(table["close"].iloc[-1])


@pytest.mark.parametrize("junk", [b"<html>Too Many Requests</html>", b'{"chart": {"result": null}}', b'{"chart": {"result": []}}', b""])
def test_unreadable_reply_is_retried(monkeypatch, junk):
    good, _ = chart(["2026-12-30", "2026-12-31"], [10, 11])
    replies = iter([junk, good])
    monkeypatch.setattr(md, "ask_yahoo", lambda address: next(replies))
    assert len(md.fetch("2330.TW")[0]) == 2


def test_always_unreadable_reply_becomes_a_clear_error(monkeypatch):
    calls = []
    monkeypatch.setattr(md, "ask_yahoo", lambda address: calls.append(1) or b"<html>")
    with pytest.raises(md.NoData, match="2330.TW"):
        md.fetch("2330.TW")
    assert len(calls) == 3


def test_unknown_symbol_is_not_retried(monkeypatch):
    calls = []

    def missing(address):
        calls.append(1)
        raise urllib.error.HTTPError(address, 404, "Not Found", {}, None)

    monkeypatch.setattr(md, "ask_yahoo", missing)
    with pytest.raises(md.NoData):
        md.fetch("NOPE")
    assert len(calls) == 1


def test_one_failure_does_not_stop_the_others(monkeypatch):
    good, _ = chart(["2026-12-30", "2026-12-31"], [10, 11])
    monkeypatch.setattr(md, "ask_yahoo", lambda address: b"oops" if "2317" in address else good)
    found, bad = md.fetch_many(["2330.TW", "2317.TW"], workers=1)
    assert list(found) == ["2330.TW"] and "看不懂" in bad["2317.TW"]


def test_damaged_futures_cache_is_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "TAIFEX_SAVED", tmp_path)
    saved = tmp_path / "taifex-TX.csv"
    saved.write_bytes(b"")
    asked = []

    def offline(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(b'{"data": []}')

    monkeypatch.setattr(md.urllib.request, "urlopen", offline)
    md.taifex.cache_clear()
    try:
        table = md.taifex("TX", -1)
    finally:
        md.taifex.cache_clear()
    assert asked and len(table) > 1000 and table.index.is_unique and table.index.is_monotonic_increasing


def test_us_prices_drop_duplicate_days():
    """同一天兩筆時，合併各檔會失敗，整批改用較慢更新的備用來源。"""
    reply, now = chart(["2026-12-30", "2026-12-31", "2026-12-31"], [10, 11, 12])
    close = stocks_predict.parse_yahoo(reply, now)
    assert close.index.is_unique and close.iloc[-1] == 12
