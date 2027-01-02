"""twse_db 的測試：用假的證交所回覆，不連網路。"""
import math
import urllib.error
from datetime import date, datetime

import pytest

import twse_db as t
from local_time import TAIWAN

QUOTE = ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價", "漲跌(+/-)", "漲跌價差"]
DAYS = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]
EVENT = {"exRight": ("資料日期", "股票代號", "除權息前收盤價", "除權息參考價"), "reducation": ("恢復買賣日期", "股票代號", "停止買賣前收盤價格", "恢復買賣參考價"),
         "change": ("恢復買賣日期", "股票代號", "停止買賣前收盤價格", "恢復買賣參考價"), "split": ("恢復買賣日期", "ETF代號", "停止買賣前收盤價格", "恢復買賣參考價")}


def roc(day):
    return f"{int(day[:4]) - 1911}/{day[5:7]}/{day[8:]}"


def quote(code, close, change=0.0, value=1000, name=None):
    """close 給 None 代表當天沒有收盤價；change 給 "X" 代表不比價。"""
    price = "--" if close is None else f"{close:,.2f}"
    sign = "X" if change == "X" else "+" if change > 0 else "-" if change < 0 else " "
    return [code, name or f"名{code}", "1,000", "5", f"{value:,}", price, price, price, price, f"<p style= color:red>{sign}</p>", "0.00" if change == "X" else f"{abs(change):.2f}"]


class Fake:
    """假的證交所，記下每次被要了什麼。"""

    def __init__(self, market, events=(), halts=(), delisted=()):
        self.market, self.events, self.halts, self.delisted, self.asked = market, events, halts, delisted, []

    def __call__(self, path):
        self.asked.append(path)
        day = path.partition("ate=")[2][:8]
        if "FMTQIK" in path:
            rows = [[roc(d), "1,000", "2,000", "30,000.00"] for d in self.market if d.replace("-", "")[:6] == day[:6]]
            rows = rows or [["79/01/04", "1,000", "2,000", "30,000.00"]]      # 真的證交所每個月都有交易日；這裡用範圍外的日子代替
            return {"stat": "OK", "fields": ["日期", "成交股數", "成交金額", "發行量加權股價指數"], "data": rows}
        if "MI_INDEX" in path:
            rows = self.market[f"{day[:4]}-{day[4:6]}-{day[6:]}"]
            if isinstance(rows, Exception):
                raise rows
            total = sum(t.number(r[4]) for r in rows) + 500
            return {"stat": "OK", "date": day, "tables": [
                {"title": "大盤統計資訊", "fields": ["成交統計", "成交金額(元)"], "data": [["7.認購(售)權證", "500"], ["總計(1~15)", f"{total:,.0f}"]]},
                {"title": "每日收盤行情(全部)", "fields": list(QUOTE), "data": rows}, {}]}
        if "TWTAWU" in path:
            return {"stat": "OK", "fields": ["證券代號", "暫停交易日期", "暫停交易時間", "恢復交易日期", "恢復交易時間"], "data": [h for h in self.halts if self.same_year(h[1], day)]}
        if "suspendListing" in path:
            return {"status": "ok", "fields": ["終止上市日期", "公司名稱", "上市編號"], "data": self.delisted or [["90/01/01", "很久以前", "9999"]]}
        route = path.split("/")[0]
        rows = [[f"{int(day[:4]) - 1911}/12/01", "9999", "10.00", "9.00"]] if route == "exRight" else []      # 真的證交所每年都有除權息
        rows += [[roc(d), code, before, after] for r, d, code, before, after in self.events if r == route and d[:4] == day[:4]]
        return {"stat": "OK", "fields": list(EVENT[route]), "data": rows}

    @staticmethod
    def same_year(text, day):
        return t.iso(text)[:4] == day[:4]

    def count(self, word):
        return sum(word in path for path in self.asked)


@pytest.fixture
def db(tmp_path):
    with t.closing(t.connect(tmp_path / "x" / "twse.db")) as one:
        yield one


def run(db, fake, now="2026-12-25 20:00", years=1):
    return t.update(db, years, fake, datetime.fromisoformat(now).replace(tzinfo=TAIWAN), lambda _: None)


def adjusted(db, code):
    return {day: close and round(close, 4) for day, close in db.execute("SELECT day, close FROM adjusted WHERE code = ? ORDER BY day", (code,))}


def test_parsing():
    assert (t.number("1,215.00"), t.number("--"), t.number("")) == (1215.0, None, None)
    assert t.iso("115年07月01日") == "2026-07-01" and t.iso("115/01/12") == "2026-01-12"
    kinds = {"2330": "股票", "1101B": "特別股", "2887Z1": "特別股", "0050": "ETF", "00631L": "ETF", "00400A": "ETF", "006205": "ETF", "01001T": "REIT",
             "020000": "ETN", "02001L": "ETN", "9105": "存託憑證", "910322": "存託憑證"}
    assert {code: t.kind_of(code) for code in kinds} == kinds
    assert t.years_before(date(2028, 2, 29), 5) == date(2023, 2, 28)


def test_adjustment_uses_every_event_and_keeps_raw_prices(db):
    closes = [100, 95, 95, 19.5, 20]
    fake = Fake({d: [quote("2330", c, "X" if d in (DAYS[1], DAYS[3]) else 0.5 if d == DAYS[4] else 0.0)] for d, c in zip(DAYS, closes)},
                [("exRight", DAYS[1], "2330", "100.00", "95.00"), ("change", DAYS[3], "2330", "95.00", "19.00")])
    assert run(db, fake) == 5
    assert adjusted(db, "2330") == {DAYS[0]: 19.0, DAYS[1]: 19.0, DAYS[2]: 19.0, DAYS[3]: 19.5, DAYS[4]: 20.0}
    assert [r[0] for r in db.execute("SELECT close FROM prices ORDER BY day")] == closes
    assert not any(t.check(db).values())


def test_incremental_update_only_asks_for_new_days(db):
    market = {d: [quote("2330", 100)] for d in DAYS[:3]}
    fake = Fake(market)
    assert run(db, fake, "2026-12-23 20:00") == 3
    fake.asked.clear()
    assert run(db, fake, "2026-12-23 21:00") == 0
    assert fake.count("MI_INDEX") == 0 and fake.count("FMTQIK") == 1      # 只重看這個月的行事曆
    market[DAYS[3]] = [quote("2330", 90, "X")]                            # 隔天除息，舊的還原價要跟著變
    fake.events = [("exRight", DAYS[3], "2330", "100.00", "90.00")]
    fake.asked.clear()
    assert run(db, fake, "2026-12-24 20:00") == 1
    assert fake.count("MI_INDEX") == 1
    assert set(adjusted(db, "2330").values()) == {90.0}


def test_finished_year_is_refetched_until_it_is_final(db):
    fake = Fake({DAYS[0]: [quote("2330", 100)]})
    for now, asked in (("2026-12-21 20:00", 2), ("2027-01-05 20:00", 2), ("2027-01-11 20:00", 2), ("2027-01-12 20:00", 1)):
        fake.asked.clear()
        run(db, fake, now)
        assert fake.count("exRight") == asked, now


def test_events_that_are_withdrawn_or_still_ahead_do_not_change_prices(db):
    fake = Fake({d: [quote("2330", 100)] for d in DAYS[:2]}, [("exRight", DAYS[1], "2330", "100.00", "50.00"), ("exRight", DAYS[4], "2330", "100.00", "50.00")])
    run(db, fake, "2026-12-22 20:00")
    assert adjusted(db, "2330") == {DAYS[0]: 50.0, DAYS[1]: 100.0}        # 還沒到的除息日不算
    fake.events = []
    run(db, fake, "2026-12-22 21:00")
    assert set(adjusted(db, "2330").values()) == {100.0}


def test_today_is_left_alone_until_the_market_is_finished(db):
    fake = Fake({d: [quote("2330", 100)] for d in DAYS})
    assert run(db, fake, "2026-12-25 17:29") == 4
    assert run(db, fake, "2026-12-25 17:30") == 1


def test_interrupted_update_keeps_finished_days_and_continues(db):
    market = {d: [quote("2330", 100)] for d in DAYS}
    good, market[DAYS[2]] = market[DAYS[2]], KeyboardInterrupt()
    with pytest.raises(BaseException):
        run(db, BrokenAt(market, DAYS[2]))
    assert [r[0] for r in db.execute("SELECT day FROM trading_days WHERE loaded = 1 ORDER BY day")] == DAYS[3:]
    assert set(adjusted(db, "2330")) == set(DAYS[3:])                     # 已抓到的馬上能查
    market[DAYS[2]] = good
    assert run(db, Fake(market)) == 3


class BrokenAt(Fake):
    def __init__(self, market, day):
        super().__init__(market)
        self.day = day

    def __call__(self, path):
        if "MI_INDEX" in path and self.day.replace("-", "") in path:
            raise KeyboardInterrupt
        return super().__call__(path)


@pytest.mark.parametrize("damage", [
    lambda r: r.update(date="20261220"),
    lambda r: r.update(stat="很抱歉，沒有符合條件的資料!"),
    lambda r: r["tables"].pop(1),
    lambda r: r.pop("tables"),
    lambda r: r["tables"][1]["data"].pop(),
    lambda r: r["tables"][1]["fields"].__setitem__(8, "收盤"),
    lambda r: r["tables"][0]["data"].pop(),
])
def test_wrong_or_partial_replies_are_never_stored(db, damage):
    fake = Fake({DAYS[0]: [quote("2330", 100), quote("2317", 50)]})

    def ask(path):
        reply = fake(path)
        if "MI_INDEX" in path:
            damage(reply)
        return reply

    with pytest.raises(t.SourceError):
        run(db, ask)
    assert db.execute("SELECT count(*) FROM prices").fetchone()[0] == 0
    assert db.execute("SELECT sum(loaded) FROM trading_days").fetchone()[0] == 0


def test_no_trade_is_not_filled_and_suspensions_get_a_reason(db):
    always = quote("2330", 100)
    market = {DAYS[0]: [always, quote("1111", 10), quote("2222", 10), quote("3333", 10), quote("4444", 10), quote("5555", 10), quote("6666", 10)],
              DAYS[1]: [always, quote("1111", None), quote("2222", 10), quote("4444", 10)],
              DAYS[2]: [always, quote("1111", 11, 1.0), quote("4444", 10)],
              DAYS[3]: [always, quote("1111", None), quote("2222", 21, 1.0), quote("3333", 10), quote("4444", 10), quote("6666", 10)],
              DAYS[4]: [always, quote("1111", 11), quote("2222", 20, -1.0), quote("3333", 10), quote("6666", 10)]}
    fake = Fake(market, [("reducation", DAYS[3], "2222 ", "10.00", "20.00")],
                [["3333", roc(DAYS[1]), "8:00", roc(DAYS[3]), "8:00"], ["4444", roc(DAYS[4]), "8:00", "", ""],
                 ["1111", roc(DAYS[3]), "8:00", roc(DAYS[4]), "8:00"]],
                [[roc(DAYS[2]), "公司", "5555"], ["90/01/01", "別家", "6666"]])
    run(db, fake)
    assert adjusted(db, "1111")[DAYS[1]] is None
    assert {r[0]: r[1:] for r in db.execute("SELECT * FROM suspensions")} == {
        "1111": (DAYS[3], DAYS[3], 1, "暫停交易（重大訊息等）"),       # 只停一天：有列出來但沒有成交
        "2222": (DAYS[2], DAYS[2], 1, "減資停止買賣"),
        "3333": (DAYS[1], DAYS[2], 2, "暫停交易（重大訊息等）"),
        "4444": (DAYS[4], None, 1, "暫停交易（重大訊息等）"),
        "5555": (DAYS[1], DAYS[1], 1, "終止上市前停止買賣"),
        "6666": (DAYS[1], DAYS[2], 2, "停止買賣（此來源沒有寫原因）")}
    assert dict(db.execute("SELECT code, delisted_on FROM securities WHERE delisted_on IS NOT NULL")) == {"5555": DAYS[2]}
    assert adjusted(db, "2222") == {DAYS[0]: 20.0, DAYS[1]: 20.0, DAYS[3]: 21.0, DAYS[4]: 20.0}
    assert not any(t.check(db).values())


def test_empty_replies_never_wipe_good_data(db):
    market = {"2026-11-02": [quote("2330", 100)], **{d: [quote("2330", 100)] for d in DAYS}}
    fake = Fake(market, [("exRight", DAYS[1], str(1000 + n), "100.00", "95.00") for n in range(20)])
    run(db, fake)
    for word in ("FMTQIK?date=20261001", "exRight/TWT49U?startDate=20260101"):
        with pytest.raises(t.SourceError):
            run(db, lambda path: {"stat": "OK"} if word.split("?")[0] in path else fake(path), "2026-12-25 21:00", years=1 if "ex" in word else 2)
    assert db.execute("SELECT count(*) FROM events WHERE code LIKE '10%'").fetchone()[0] == 20
    assert not db.execute("SELECT 1 FROM fetched WHERE period = '2024-12'").fetchone()      # 空的月份沒有記成抓完


def test_withdrawn_halts_and_delistings_disappear(db):
    market = {DAYS[0]: [quote("2330", 100), quote("1111", 10)], DAYS[1]: [quote("2330", 100)]}
    fake = Fake(market, halts=[["1111", roc(DAYS[1]), "8:00", "", ""]], delisted=[[roc(DAYS[3]), "公司", "1111"]])
    run(db, fake, "2026-12-22 20:00")
    fake.halts, fake.delisted = [], [[roc(DAYS[4]), "公司", "1111"]]
    run(db, fake, "2026-12-22 21:00")
    assert db.execute("SELECT count(*) FROM halts").fetchone()[0] == 0
    assert db.execute("SELECT delisted_on FROM securities WHERE code = '1111'").fetchone()[0] == DAYS[4]


def test_big_jump_on_a_day_without_comparison_is_reported_and_extra_events_fill_it(db, monkeypatch):
    run(db, Fake({DAYS[0]: [quote("8101", 1.9)], DAYS[1]: [quote("8101", 10.45, "X")]}))
    assert t.check(db)["漏掉的事件"] == [("8101", DAYS[0], DAYS[1], 1.9, 10.45)]
    db.execute("INSERT INTO prices (code, day) VALUES ('8101', '2026-12-21x')")      # 中間有列出來只是沒成交，是真的漲跌，不算漏掉
    assert not t.check(db)["漏掉的事件"]
    db.execute("DELETE FROM prices WHERE close IS NULL")
    monkeypatch.setattr(t, "EXTRA_EVENTS", [("8101", DAYS[1], "減資", 1.9, 9.5)])
    t.rebuild(db)
    assert not t.check(db)["漏掉的事件"] and adjusted(db, "8101")[DAYS[0]] == 9.5


def test_check_finds_a_missing_event(db):
    run(db, Fake({DAYS[0]: [quote("2330", 100)], DAYS[1]: [quote("2330", 51, 1.0)]}))
    assert t.check(db)["漏掉的事件"] == [("2330", DAYS[0], DAYS[1], 100.0, 50.0)]


def test_year_return(db):
    market = {"2025-12-24": [quote("2330", 100), quote("0050", 10)], "2025-12-25": [quote("2330", None), quote("0050", 10)], "2025-12-26": [quote("2330", 500)],
              DAYS[3]: [quote("2330", 120), quote("7777", 10)], DAYS[4]: [quote("2330", 108, "X"), quote("7777", 12, 2.0)]}
    run(db, Fake(market, [("exRight", DAYS[4], "2330", "120.00", "108.00")]), years=2)
    found = t.year_return(db, "2330")
    assert (found["起"], found["迄"], found["滿一年"]) == ("2025-12-24", DAYS[4], True)      # 一年前那天沒成交，往前找
    assert found["還原報酬%"] == pytest.approx(20) and found["未還原報酬%"] == pytest.approx(8)
    young = t.year_return(db, "7777")
    assert young["滿一年"] is False and young["還原報酬%"] == pytest.approx(20)
    with pytest.raises(t.SourceError):
        t.year_return(db, "0000")


def test_rankings(db):
    moves = {"1111": [100, 110, 99, 108.9, 98.01], "2222": [100, 101, 100, 101, 100], "3333": [100, None, None, 300, 100], "0050": [100, 200, 100, 200, 100]}
    values = {"1111": 5000, "2222": 9000, "3333": 100, "0050": 99999}
    market = {d: [quote(code, closes[i], "X", values[code]) for code, closes in moves.items()] for i, d in enumerate(DAYS)}
    run(db, Fake(market))
    assert [r[0] for r in t.turnover_rank(db)] == ["2222", "1111", "3333"]
    assert t.turnover_rank(db, days=3, top=1, kind="全部") == [("0050", "名0050", 299997, 99999)]
    assert t.turnover_rank(db, days=500, top=1)[0][3] == 9000               # 平均只除以真的有的天數
    with pytest.raises(t.SourceError, match="4 天"):
        t.volatility_rank(db, days=5)
    ranked = t.volatility_rank(db, days=4)
    assert [r[0] for r in ranked] == ["1111", "2222"]                     # 3333 收盤價太少，不排名
    assert ranked[0][2] == pytest.approx(math.sqrt(4 * 0.01 / 3 * 250) * 100) and ranked[0][3] == 4
    assert [r[0] for r in t.volatility_rank(db, days=4, lowest=True)] == ["2222", "1111"]


def test_site_retries_when_blocked(monkeypatch):
    replies = [urllib.error.HTTPError("u", 307, "blocked", {}, None), b"<html>", b"[]", b'{"stat": "OK"}']

    class Reply:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return self.body

    def urlopen(*_, **__):
        one = replies.pop(0)
        if isinstance(one, Exception):
            raise one
        return Reply(one)

    monkeypatch.setattr(t.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(t.time, "sleep", lambda _: None)
    assert t.Site()("x") == {"stat": "OK"}
    replies[:] = [b"<html>"] * 3
    with pytest.raises(t.SourceError, match="重跑會接續"):
        t.Site(tries=3)("x")


def test_commands(tmp_path, capsys, monkeypatch):
    path = tmp_path / "a.db"
    assert t.main(["--db", str(path), "return", "2330"]) == 1 and not path.exists()      # 查詢不會留下空資料庫
    fake = Fake({"2025-12-24": [quote("2330", 100)], **{d: [quote("2330", 120)] for d in DAYS}})
    with t.closing(t.connect(path)) as db:
        run(db, fake, years=2)
    for command, word in ((["return", "2330"], "+20.00%"), (["turnover", "--days", "2"], "2330"), (["volatility", "--days", "4"], "0.0%"), (["check"], "漏掉的事件")):
        assert t.main(["--db", str(path), *command]) == 0
        assert word in capsys.readouterr().out
    assert t.main(["--db", str(path), "return", "x"]) == 1
    broken = tmp_path / "broken.db"
    broken.write_text("不是資料庫" * 50, encoding="utf-8")
    assert t.main(["--db", str(broken), "check"]) == 1 and "打不開" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        t.main(["--db", str(path), "turnover", "--days", "0"])
