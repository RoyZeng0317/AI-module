"""伺服器時區是 UTC 時，「今天、昨天、現在幾點」仍要是台灣的日期。"""
import os
import time
from datetime import datetime, timezone

import pytest

import local_time
import tools
import web_answer

pytestmark = pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows 不能在程式裡改時區")
# 台灣 1 月 2 日早上 7:30，UTC 還是 1 月 1 日
MOMENT = datetime(2027, 1, 1, 23, 30, tzinfo=timezone.utc)


@pytest.fixture
def server_zone(monkeypatch):
    def use(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()
    yield use
    os.environ.pop("TZ", None)
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("zone, expected", [
    ("UTC", (2, 7, 30)), ("Asia/Taipei", (2, 7, 30)), ("America/New_York", (1, 18, 30)),
])
def test_utc_server_answers_in_taiwan_time(server_zone, zone, expected):
    server_zone(zone)
    now = local_time.local_now(MOMENT)
    assert (now.day, now.hour, now.minute) == expected and now.tzinfo


def test_clock_and_search_words_use_taiwan_day(server_zone, monkeypatch):
    server_zone("UTC")
    fixed = local_time.local_now(MOMENT)
    monkeypatch.setattr(tools, "local_now", lambda: fixed)
    monkeypatch.setattr(web_answer, "local_now", lambda: fixed)
    assert "1 月 2 日星期六，07:30（台灣時間）" in tools._clock_reply("現在幾點", "zh")
    assert "2027年1月1日" in web_answer.build_query("昨天的地震")


def test_today_can_be_compared_with_price_dates(server_zone):
    pd = pytest.importorskip("pandas")
    server_zone("UTC")
    today = local_time.today()
    assert today.tzinfo is None and (today.hour, today.minute) == (0, 0)
    assert pd.Timestamp("2000-01-03") < today < pd.Timestamp("2100-01-01")
    assert today.date() == pd.Timestamp.now("Asia/Taipei").date()
