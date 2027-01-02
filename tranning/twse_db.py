"""證交所全部上市證券的每日行情，存成 SQLite，只補還沒有的日子。

    python tranning/twse_db.py update              # 第一次約 1.5 小時（近五年），之後每次約一分鐘；可隨時中斷，重跑會接續
    python tranning/twse_db.py return 2330         # 近一年報酬（還原後與未還原）
    python tranning/twse_db.py turnover --days 20  # 成交值排行
    python tranning/twse_db.py volatility          # 波動率排行
    python tranning/twse_db.py check               # 檢查缺漏與漏掉的還原事件

資料全部來自證交所官網，一次請求是「某一天的整個市場」，所以已經下市的股票也在裡面。
- prices 只放原始價格，永遠不改寫；還原價由 adjusted 這個 view 乘上 factors 得到，新的除權息只要重算 factors。
- 沒有成交的日子 close 是 NULL，不拿前一天的價格補；停牌區間與原因在 suspensions。
"""
import argparse
import http.client
import json
import math
import re
import sqlite3
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "tranning"))
from local_time import TAIWAN

DB_PATH = BASE_DIR / "data" / "twse" / "twse.db"
SITE = "https://www.twse.com.tw/rwd/zh/"
PAUSE = 3.0                       # 每次請求至少間隔幾秒；太快會被證交所擋
TRIES = 9
READY = (17, 30)                  # 當天盤後定價與鉅額交易都結束後才抓，否則成交值不完整
FINAL_AFTER = timedelta(days=10)  # 一段期間結束超過這麼久才抓的事件表，就不再重抓

# 會讓股價不連續的事件：路徑、停止前收盤價的欄位、參考價的欄位
EVENTS = {
    "除權息": ("exRight/TWT49U", "除權息前收盤價", "除權息參考價"),
    "減資": ("reducation/TWTAUU", "停止買賣前收盤價格", "恢復買賣參考價"),
    "變更面額": ("change/TWTB8U", "停止買賣前收盤價格", "恢復買賣參考價"),
    "ETF分割": ("split/TWTCAU", "停止買賣前收盤價格", "恢復買賣參考價"),
}
# 證交所的減資表漏掉的事件（check 會列出可疑的日子，查證後才加）：代號、日期、種類、停止前收盤價、參考價
EXTRA_EVENTS = [
    ("8101", "2024-11-19", "減資", 1.90, 9.50),     # 華冠減資 80%，新股當天上市；首日漲停 10.45 = 9.50 × 1.1
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS securities (code TEXT PRIMARY KEY, name TEXT, kind TEXT, first_day TEXT, last_day TEXT, delisted_on TEXT);
CREATE TABLE IF NOT EXISTS trading_days (day TEXT PRIMARY KEY, volume INTEGER, value INTEGER, taiex REAL, loaded INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS prices (
    code TEXT, day TEXT, open REAL, high REAL, low REAL, close REAL,
    volume INTEGER, trades INTEGER, value INTEGER,
    change REAL,                  -- 證交所公布的漲跌；NULL 表示沒有收盤價或當天不比價
    PRIMARY KEY (code, day)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS prices_day ON prices (day);
CREATE TABLE IF NOT EXISTS events (code TEXT, day TEXT, kind TEXT, before REAL, reference REAL, PRIMARY KEY (code, day, kind));
CREATE TABLE IF NOT EXISTS halts (code TEXT, start TEXT, start_time TEXT, resume TEXT, resume_time TEXT, PRIMARY KEY (code, start, start_time));
CREATE TABLE IF NOT EXISTS delistings (code TEXT, day TEXT, name TEXT, PRIMARY KEY (code, day));
CREATE TABLE IF NOT EXISTS fetched (source TEXT, period TEXT, day TEXT, PRIMARY KEY (source, period));
-- 以下兩張表每次更新後由上面的資料重算
CREATE TABLE IF NOT EXISTS factors (code TEXT, start TEXT, stop TEXT, factor REAL, PRIMARY KEY (code, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS suspensions (code TEXT, start TEXT, stop TEXT, days INTEGER, reason TEXT, PRIMARY KEY (code, start));
CREATE VIEW IF NOT EXISTS adjusted AS
    SELECT p.code, p.day, p.open * f.factor AS open, p.high * f.factor AS high, p.low * f.factor AS low,
           p.close * f.factor AS close, p.volume, p.value, p.close AS raw_close, f.factor
    FROM prices p JOIN factors f ON f.code = p.code AND p.day >= f.start AND p.day < f.stop;
"""

Ask = Callable[[str], dict[str, Any]]


class SourceError(Exception):
    """證交所沒有給出可以使用的資料。"""


# ---------- 下載 ----------

class Site:
    """依序向證交所要資料，控制間隔；被擋或斷線時越等越久再試。"""

    def __init__(self, pause: float = PAUSE, tries: int = TRIES) -> None:
        self.pause, self.tries, self.last = pause, tries, 0.0
        self.context = ssl.create_default_context()
        # 證交所的憑證少一個欄位，Python 3.13 起的嚴格模式會拒絕；憑證鏈與網域仍然照常檢查
        self.context.verify_flags &= ~ssl.VERIFY_X509_STRICT

    def __call__(self, path: str) -> dict[str, Any]:
        request = urllib.request.Request(f"{SITE}{path}{'&' if '?' in path else '?'}response=json", headers={"User-Agent": "Mozilla/5.0"})
        problem: Exception | None = None
        for attempt in range(self.tries):
            wait = self.pause if not attempt else min(self.pause * 2 ** (attempt - 1), 60)
            time.sleep(max(0.0, self.last + wait - time.monotonic()))
            try:
                with urllib.request.urlopen(request, timeout=60, context=self.context) as reply:
                    answer = json.loads(reply.read())
                if not isinstance(answer, dict):
                    raise ValueError("回覆的格式不對")
                return answer
            except (OSError, http.client.HTTPException, ValueError) as error:      # 被擋時回 307 或一頁 HTML
                problem = error
            finally:
                self.last = time.monotonic()
        raise SourceError(f"試了 {self.tries} 次都拿不到 {path}（{problem}）。已經存好的資料不受影響，稍後重跑會接續。")


# ---------- 解析 ----------

def number(text: Any) -> float | None:
    """'1,215.00' → 1215.0；'--' 或空白 → None。"""
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return None


def iso(text: str) -> str:
    """民國日期（115/01/12、115年07月01日）→ 2026-01-12。"""
    year, month, day = (int(part) for part in re.findall(r"\d+", text))
    return date(year + 1911, month, day).isoformat()


def kind_of(code: str) -> str:
    for pattern, kind in ((r"01\d{3}[A-Z]", "REIT"), (r"02\d{3}\w", "ETN"), (r"0\w{3,5}", "ETF"), (r"91\d{2,4}", "存託憑證"),
                          (r"\d{4}", "股票"), (r"\d{4}[A-Z]\d?", "特別股")):
        if re.fullmatch(pattern, code):
            return kind
    return "其他"


def rows_of(reply: dict[str, Any], path: str, needed: tuple[str, ...]) -> list[dict[str, Any]]:
    """把 fields＋data 變成字典。查無資料回空串列；欄位改名就停下來，不要存進錯的數字。"""
    stat = str(reply.get("stat", reply.get("status", "")))
    if not reply.get("data"):
        if stat.upper() == "OK" or "沒有符合條件" in stat:
            return []
        raise SourceError(f"{path} 回覆：{stat or '沒有狀態'}")
    missing = set(needed) - set(reply.get("fields", []))
    if missing:
        raise SourceError(f"{path} 的欄位改了，找不到 {'、'.join(sorted(missing))}")
    return [dict(zip(reply["fields"], row)) for row in reply["data"]]


def parse_day(reply: dict[str, Any], day: str) -> list[tuple[Any, ...]]:
    """某一天整個市場的行情，順便核對日期與成交總值，避免存進半份或別天的資料。"""
    if reply.get("stat") != "OK" or reply.get("date") != day.replace("-", ""):
        raise SourceError(f"{day} 的行情還沒有公布，或回覆的是別天：{reply.get('stat')} {reply.get('date')}")
    tables = {key: table for table in reply.get("tables") or [] for key in ("每日收盤行情", "大盤統計資訊") if key in (table.get("title") or "")}
    if len(tables) != 2:
        raise SourceError(f"{day} 的行情少了表格")
    quotes = rows_of({"stat": "OK", **tables["每日收盤行情"]}, "MI_INDEX",
                     ("證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價", "漲跌(+/-)", "漲跌價差"))
    result = []
    for row in quotes:
        prices = [number(row[name]) or None for name in ("開盤價", "最高價", "最低價", "收盤價")]
        sign = re.sub(r"<[^>]*>", "", row["漲跌(+/-)"]).strip()
        change = None if prices[3] is None or sign == "X" else (number(row["漲跌價差"]) or 0.0) * (-1 if sign == "-" else 1)
        counts = [int(number(row[name]) or 0) for name in ("成交股數", "成交筆數", "成交金額")]
        result.append((row["證券代號"].strip(), row["證券名稱"].strip(), *prices, *counts, change))
    totals = {row[0].split(".")[-1]: number(row[1]) or 0 for row in tables["大盤統計資訊"]["data"]}
    whole = next((value for name, value in totals.items() if name.startswith("總計")), None)
    if whole is None:
        raise SourceError(f"{day} 找不到市場總成交值")
    expected, got = whole - totals.get("認購(售)權證", 0), sum(row[8] for row in result)
    if abs(got - expected) > expected * 0.001:
        raise SourceError(f"{day} 的行情不完整：個別加總 {got:,.0f}，市場總計 {expected:,.0f}")
    return result


# ---------- 更新 ----------

def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.executescript(SCHEMA)
    return db


def _stale(db: sqlite3.Connection, source: str, period: str, end: date) -> bool:
    row = db.execute("SELECT day FROM fetched WHERE source = ? AND period = ?", (source, period)).fetchone()
    return row is None or date.fromisoformat(row[0]) <= end


def _mark(db: sqlite3.Connection, source: str, period: str, today: date) -> None:
    db.execute("INSERT OR REPLACE INTO fetched VALUES (?, ?, ?)", (source, period, today.isoformat()))


def update_calendar(db: sqlite3.Connection, ask: Ask, start: date, today: date) -> None:
    """交易日以證交所的每月成交資訊為準，颱風假、補班日都不用自己猜。"""
    month = start.replace(day=1)
    while month <= today:
        following = (month + timedelta(days=32)).replace(day=1)
        period = f"{month:%Y-%m}"
        if _stale(db, "calendar", period, following - timedelta(days=1)):
            path = f"afterTrading/FMTQIK?date={month:%Y%m%d}"
            rows = rows_of(ask(path), path, ("日期", "成交股數", "成交金額", "發行量加權股價指數"))
            if not rows and following <= today:
                raise SourceError(f"{period} 一個交易日都沒有，證交所的回覆不對，稍後重跑會接續")
            with db:
                db.executemany("""INSERT INTO trading_days (day, volume, value, taiex) VALUES (?, ?, ?, ?) ON CONFLICT (day)
                                  DO UPDATE SET volume = excluded.volume, value = excluded.value, taiex = excluded.taiex""",
                               [(iso(r["日期"]), *(number(r[n]) for n in ("成交股數", "成交金額", "發行量加權股價指數"))) for r in rows])
                _mark(db, "calendar", period, today)
        month = following


def _replace(db: sqlite3.Connection, table: str, where: str, values: tuple[str, ...], rows: list[tuple[Any, ...]]) -> None:
    """用新抓到的整段換掉舊的，撤銷的才會消失。突然少一半以上多半是來源出錯，寧可停下來也不要刪掉好的資料。"""
    old = db.execute(f"SELECT count(*) FROM {table} WHERE {where}", values).fetchone()[0]
    if old >= 10 and len(rows) < old / 2:
        raise SourceError(f"{table} {' '.join(values)} 原本有 {old} 筆，這次只拿到 {len(rows)} 筆，先保留舊的，稍後再重跑")
    db.execute(f"DELETE FROM {table} WHERE {where}", values)
    if rows:
        db.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)


def update_events(db: sqlite3.Connection, ask: Ask, start: date, today: date) -> None:
    """除權息、減資、變更面額、ETF 分割、暫停交易，一次一整年；今年的每次都重抓。"""
    for year in range(start.year, today.year + 1):
        period, end = str(year), date(year, 12, 31)
        span = f"startDate={year}0101&endDate={min(end, today):%Y%m%d}"
        within = (f"{year}-01-01", f"{year}-12-31")
        for kind, (route, before, reference) in EVENTS.items():
            if not _stale(db, kind, period, end + FINAL_AFTER):
                continue
            path = f"{route}?{span}"
            reply = ask(path)
            code = next((name for name in reply.get("fields", []) if name in ("股票代號", "ETF代號")), "股票代號")
            when = next((name for name in reply.get("fields", []) if name in ("資料日期", "恢復買賣日期")), "恢復買賣日期")
            rows = rows_of(reply, path, (code, when, before, reference))
            if kind == "除權息" and not rows and end < today:
                raise SourceError(f"{year} 年一筆除權息都沒有，證交所的回覆不對，稍後重跑會接續")
            found = [(r[code].strip(), iso(r[when]), kind, number(r[before]), number(r[reference])) for r in rows]
            with db:
                _replace(db, "events", "kind = ? AND day BETWEEN ? AND ?", (kind, *within), found)
                _mark(db, kind, period, today)
        if _stale(db, "halts", period, end + FINAL_AFTER):
            path = f"afterTrading/TWTAWU?{span}&querytype=3&stockNo="
            rows = rows_of(ask(path), path, ("證券代號", "暫停交易日期", "暫停交易時間", "恢復交易日期", "恢復交易時間"))
            found = [(r["證券代號"].strip(), iso(r["暫停交易日期"]), r["暫停交易時間"], iso(r["恢復交易日期"]) if re.search(r"\d", r["恢復交易日期"] or "") else None,
                      r["恢復交易時間"]) for r in rows]
            with db:
                _replace(db, "halts", "start BETWEEN ? AND ?", within, [r for r in found if kind_of(r[0]) != "其他"])
                _mark(db, "halts", period, today)
    path = "company/suspendListing"
    rows = rows_of(ask(path), path, ("終止上市日期", "公司名稱", "上市編號"))
    with db:
        _replace(db, "delistings", "1", (), [(r["上市編號"].strip(), iso(r["終止上市日期"]), r["公司名稱"].strip()) for r in rows])


def update_prices(db: sqlite3.Connection, ask: Ask, start: date, now: datetime, say: Callable[[str], None] = print) -> int:
    """只抓還沒有的交易日，新的先抓；一天一次存檔，中斷也只損失正在抓的那一天。"""
    last = now.date() if (now.hour, now.minute) >= READY else now.date() - timedelta(days=1)
    days = [row[0] for row in db.execute("SELECT day FROM trading_days WHERE loaded = 0 AND day BETWEEN ? AND ? ORDER BY day DESC",
                                         (start.isoformat(), last.isoformat()))]
    for count, day in enumerate(days, 1):
        rows = parse_day(ask(f"afterTrading/MI_INDEX?date={day.replace('-', '')}&type=ALLBUT0999"), day)
        with db:
            db.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [(r[0], day, *r[2:]) for r in rows])
            db.executemany("""INSERT INTO securities (code, name, kind, first_day, last_day) VALUES (?, ?, ?, ?, ?) ON CONFLICT (code) DO UPDATE SET
                              name = CASE WHEN excluded.last_day >= last_day THEN excluded.name ELSE name END,
                              first_day = min(first_day, excluded.first_day), last_day = max(last_day, excluded.last_day)""",
                           [(r[0], r[1], kind_of(r[0]), day, day) for r in rows])
            db.execute("UPDATE trading_days SET loaded = 1 WHERE day = ?", (day,))
        if count % 20 == 0 or count == len(days):
            say(f"行情 {count}/{len(days)} 天（{day}，{len(rows)} 檔）")
    return len(days)


def rebuild(db: sqlite3.Connection) -> None:
    """重算還原係數、停牌區間與下市日。每次更新後執行，約幾秒。"""
    days = [row[0] for row in db.execute("SELECT day FROM trading_days WHERE loaded = 1 ORDER BY day")]
    if not days:
        return
    with db:
        db.executemany("INSERT OR IGNORE INTO events (code, day, kind, before, reference) VALUES (?, ?, ?, ?, ?)", EXTRA_EVENTS)
    place = {day: index for index, day in enumerate(days)}
    events: dict[str, dict[str, float]] = defaultdict(dict)
    for code, day, before, reference in db.execute("SELECT code, day, before, reference FROM events WHERE day <= ? ORDER BY day DESC", (days[-1],)):
        if before and reference and before > 0 and reference > 0:
            events[code][day] = events[code].get(day, 1.0) * reference / before
    factors = []
    codes = db.execute("SELECT code, first_day, last_day FROM securities").fetchall()
    for code, _, _ in codes:
        stop, factor = "9999-12-31", 1.0
        for day, ratio in events.get(code, {}).items():      # 由新到舊，越早的價格乘上越多次
            factors.append((code, day, stop, factor))
            stop, factor = day, factor * ratio
        factors.append((code, "0000-00-00", stop, factor))

    halts: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for code, start, resume in db.execute("SELECT code, start, resume FROM halts"):
        halts[code].append((start, resume or "9999-12-31"))

    def reason(code: str, start: str, resume: str | None) -> str:
        if resume in events.get(code, {}):
            kinds = [row[0] for row in db.execute("SELECT kind FROM events WHERE code = ? AND day = ?", (code, resume))]
            return "、".join(kinds) + "停止買賣"
        if any(begin <= start < until for begin, until in halts[code]):
            return "暫停交易（重大訊息等）"
        return "停止買賣（此來源沒有寫原因）" if resume else "行情表不再列出（可能到期、收回或下市）"

    missing = []
    # 長期停牌的日子行情表沒有那一檔；只停一天的會列出來但沒有成交，要對照暫停交易名單才知道是停牌
    for code, day, previous in db.execute("""SELECT code, day, lag(day) OVER (PARTITION BY code ORDER BY day) FROM prices p WHERE close IS NOT NULL
            OR NOT EXISTS (SELECT 1 FROM halts h WHERE h.code = p.code AND h.start <= p.day AND p.day < coalesce(h.resume, '9999-12-31'))"""):
        if previous and place[day] - place[previous] > 1:
            first, final = days[place[previous] + 1], days[place[day] - 1]
            missing.append((code, first, final, place[day] - place[previous] - 1, reason(code, first, day)))
    delisted = dict(db.execute("SELECT s.code, min(d.day) FROM securities s JOIN delistings d ON d.code = s.code AND d.day > s.last_day GROUP BY s.code"))
    for code, _, last_day in codes:
        if last_day == days[-1]:
            continue
        until = [day for day in days[place[last_day] + 1:] if day < delisted.get(code, "9999-12-31")]
        if until:
            final = until[-1] if code in delisted else None        # None：到最後一天都還沒恢復
            why = "終止上市前停止買賣" if code in delisted else reason(code, until[0], None)
            missing.append((code, until[0], final, len(until), why))
    with db:
        db.execute("DELETE FROM factors")
        db.executemany("INSERT INTO factors VALUES (?, ?, ?, ?)", factors)
        db.execute("DELETE FROM suspensions")
        db.executemany("INSERT INTO suspensions VALUES (?, ?, ?, ?, ?)", missing)
        db.execute("UPDATE securities SET delisted_on = NULL")
        db.executemany("UPDATE securities SET delisted_on = ? WHERE code = ?", [(day, code) for code, day in delisted.items()])


def years_before(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year - years)
    except ValueError:                                   # 2 月 29 日
        return day.replace(year=day.year - years, day=28)


def update(db: sqlite3.Connection, years: int = 5, ask: Ask | None = None, now: datetime | None = None, say: Callable[[str], None] = print) -> int:
    ask, now = ask or Site(), now or datetime.now(TAIWAN)
    today = now.date()
    start = years_before(today, years)
    say(f"更新 {start} 到 {today} 的交易日、除權息、減資、分割與暫停交易……")
    try:
        update_calendar(db, ask, start, today)
        update_events(db, ask, start, today)
        return update_prices(db, ask, start, now, say)
    finally:
        rebuild(db)                                      # 中斷時，已經抓到的部分也能直接查


# ---------- 查詢 ----------

def latest_day(db: sqlite3.Connection) -> str:
    day = db.execute("SELECT max(day) FROM trading_days WHERE loaded = 1").fetchone()[0]
    if day is None:
        raise SourceError("資料庫還是空的，請先執行 update")
    return day


def year_return(db: sqlite3.Connection, code: str) -> dict[str, Any]:
    """近一年報酬：最後一個收盤價，對上一年前那天（沒交易就往前找）的收盤價。上市不滿一年就從第一個收盤價算。"""
    found = db.execute("SELECT name, delisted_on FROM securities WHERE code = ?", (code,)).fetchone()
    last = db.execute("SELECT day, raw_close, close FROM adjusted WHERE code = ? AND close IS NOT NULL ORDER BY day DESC LIMIT 1", (code,)).fetchone()
    if not found or not last:
        raise SourceError(f"資料庫裡沒有 {code} 的收盤價")
    target = years_before(date.fromisoformat(last[0]), 1).isoformat()
    first = db.execute("SELECT day, raw_close, close FROM adjusted WHERE code = ? AND day <= ? AND close IS NOT NULL ORDER BY day DESC LIMIT 1", (code, target)).fetchone()
    whole = first is not None
    if not whole:
        first = db.execute("SELECT day, raw_close, close FROM adjusted WHERE code = ? AND close IS NOT NULL ORDER BY day LIMIT 1", (code,)).fetchone()
    return {"代號": code, "名稱": found[0], "起": first[0], "迄": last[0], "起始收盤": first[1], "最後收盤": last[1],
            "還原報酬%": (last[2] / first[2] - 1) * 100, "未還原報酬%": (last[1] / first[1] - 1) * 100, "滿一年": whole, "下市日": found[1]}


def _window(db: sqlite3.Connection, days: int) -> str:
    return db.execute("SELECT min(day) FROM (SELECT day FROM trading_days WHERE loaded = 1 ORDER BY day DESC LIMIT ?)", (days,)).fetchone()[0]


def turnover_rank(db: sqlite3.Connection, days: int = 1, top: int = 20, kind: str = "股票") -> list[tuple[Any, ...]]:
    """最近 days 個交易日的成交值排行：代號、名稱、總成交值、平均每日成交值。"""
    latest_day(db)
    return db.execute("""SELECT p.code, s.name, sum(p.value) AS total, sum(p.value) / (SELECT count(*) FROM trading_days WHERE loaded = 1 AND day >= ?) FROM prices p JOIN securities s ON s.code = p.code
                         WHERE p.day >= ? AND (? = '全部' OR s.kind = ?) GROUP BY p.code ORDER BY total DESC LIMIT ?""",
                      (_window(db, days), _window(db, days), kind, kind, top)).fetchall()


def volatility_rank(db: sqlite3.Connection, days: int = 250, top: int = 20, kind: str = "股票", lowest: bool = False) -> list[tuple[Any, ...]]:
    """年化波動率排行（還原後每日報酬的標準差 × √250）：代號、名稱、波動率%、用了幾天。

    沒有收盤價的日子跳過；有收盤價的日子不到八成的不排名（剛上市、長期停牌、很少成交）。
    """
    latest_day(db)
    have = db.execute("SELECT count(*) - 1 FROM trading_days WHERE loaded = 1").fetchone()[0]
    if days > have:
        raise SourceError(f"資料庫只夠算 {have} 天的報酬，請把 --days 改小")
    found = db.execute(f"""
        WITH moves AS (SELECT code, close / lag(close) OVER (PARTITION BY code ORDER BY day) - 1 AS move FROM adjusted WHERE day >= ? AND close IS NOT NULL),
             spread AS (SELECT code, count(move) AS n, avg(move * move) - avg(move) * avg(move) AS variance FROM moves GROUP BY code)
        SELECT v.code, s.name, v.variance * v.n / (v.n - 1), v.n FROM spread v JOIN securities s ON s.code = v.code
        WHERE v.n >= max(2, ? * 0.8) AND (? = '全部' OR s.kind = ?) ORDER BY 3 {'ASC' if lowest else 'DESC'} LIMIT ?""",
                       (_window(db, days + 1), days, kind, kind, top))
    return [(code, name, math.sqrt(max(variance, 0) * 250) * 100, n) for code, name, variance, n in found]


def check(db: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    """找可疑的資料。最重要的是「漏掉的事件」：證交所公布的漲跌是跟參考價比，
    如果收盤價減漲跌不等於前一個收盤價，中間一定有除權息之類的事；事件表裡沒有就代表還原會錯。
    標成不比價的日子沒有漲跌可以對，改看收盤價是不是一次差超過兩成
    （中間有列出來、只是沒人成交的不算，那是真的漲跌）。"""
    return {
        "還沒抓的交易日": db.execute("SELECT day FROM trading_days WHERE loaded = 0 AND day > (SELECT min(day) FROM trading_days WHERE loaded = 1) ORDER BY day").fetchall(),
        "價格不合理": db.execute("SELECT code, day, open, high, low, close FROM prices WHERE low > high OR close NOT BETWEEN low AND high OR open NOT BETWEEN low AND high").fetchall(),
        "漏掉的事件": db.execute("""
            WITH steps AS (SELECT code, day, close, change, lag(close) OVER w AS previous, lag(day) OVER w AS before_day
                           FROM prices WHERE close IS NOT NULL WINDOW w AS (PARTITION BY code ORDER BY day))
            SELECT code, before_day, day, previous, round(close - coalesce(change, 0), 2) FROM steps
            WHERE (abs(close - change - previous) > 0.011 OR (change IS NULL AND abs(close / previous - 1) > 0.2
                   AND NOT EXISTS (SELECT 1 FROM prices q WHERE q.code = steps.code AND q.day > before_day AND q.day < steps.day)))
              AND NOT EXISTS (SELECT 1 FROM events e WHERE e.code = steps.code AND e.day > before_day AND e.day <= steps.day) ORDER BY day""").fetchall(),
        "事件缺參考價": db.execute("SELECT code, day, kind, before, reference FROM events WHERE coalesce(before, 0) <= 0 OR coalesce(reference, 0) <= 0").fetchall(),
    }


# ---------- 指令 ----------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="證交所每日行情資料庫")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="資料庫檔案")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("update", help="補上還沒有的日子").add_argument("--years", type=int, default=5)
    commands.add_parser("return", help="近一年報酬").add_argument("code")
    for name, days in (("turnover", 1), ("volatility", 250)):
        one = commands.add_parser(name, help={"turnover": "成交值排行", "volatility": "波動率排行"}[name])
        one.add_argument("--days", type=int, default=days, help="看最近幾個交易日")
        one.add_argument("--top", type=int, default=20)
        one.add_argument("--kind", default="股票", choices=["股票", "ETF", "ETN", "特別股", "存託憑證", "REIT", "全部"])
    one.add_argument("--lowest", action="store_true", help="改列波動最小的")
    commands.add_parser("check", help="檢查資料")
    args = parser.parse_args(argv)
    for name in ("years", "days", "top"):
        if getattr(args, name, 1) < (2 if (args.command, name) == ("volatility", "days") else 1):
            parser.error(f"--{name} 太小")
    if args.command != "update" and not args.db.exists():
        print("還沒有資料庫，請先執行：python tranning/twse_db.py update")
        return 1
    try:
        opened = connect(args.db)
    except sqlite3.DatabaseError as error:
        print(f"打不開 {args.db}（{error}）。檔案可能損壞，改名後重新執行 update 會重抓。")
        return 1
    with closing(opened) as db:
        try:
            if args.command == "update":
                count = update(db, args.years)
                print(f"完成，新增 {count} 個交易日，資料到 {latest_day(db)}。")
            elif args.command == "return":
                r = year_return(db, args.code.strip().upper())
                print(f"{r['代號']} {r['名稱']}　{r['起']} 收盤 {r['起始收盤']:g} → {r['迄']} 收盤 {r['最後收盤']:g}")
                print(f"{'近一年' if r['滿一年'] else '資料不滿一年，從第一天算起'}：還原後 {r['還原報酬%']:+.2f}%，未還原 {r['未還原報酬%']:+.2f}%")
                if r["下市日"]:
                    print(f"注意：已於 {r['下市日']} 下市")
            elif args.command == "turnover":
                print(f"最近 {args.days} 個交易日成交值（到 {latest_day(db)}，{args.kind}）")
                for rank, (code, name, total, average) in enumerate(turnover_rank(db, args.days, args.top, args.kind), 1):
                    print(f"{rank:>3}. {code:<7}{name}　{total / 1e8:,.1f} 億" + (f"（每日 {average / 1e8:,.1f} 億）" if args.days > 1 else ""))
            elif args.command == "volatility":
                print(f"最近 {args.days} 個交易日年化波動率（到 {latest_day(db)}，{args.kind}，{'低到高' if args.lowest else '高到低'}）")
                for rank, (code, name, percent, used) in enumerate(volatility_rank(db, args.days, args.top, args.kind, args.lowest), 1):
                    print(f"{rank:>3}. {code:<7}{name}　{percent:.1f}%（{used} 天）")
            else:
                for title, rows in check(db).items():
                    print(f"{title}：{len(rows)}")
                    for row in rows[:10]:
                        print("   ", *row)
        except SourceError as error:
            print(error)
            return 1
        except sqlite3.OperationalError as error:
            print(f"資料庫正被別的程式使用或無法寫入（{error}）。關掉其他正在用它的程式再重跑。")
            return 1
        except KeyboardInterrupt:
            print("已中斷，抓到的都存好了，重跑同一行會接續。")
            return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
