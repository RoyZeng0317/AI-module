"""台股、日股、美股、基金、期貨的每日資料與特徵，給 tranning/market_models.py 用。

清單在 data/stock_lists/universe.csv；清單以外的代號，只要 Yahoo Finance 查得到也能用（例如 PLTR、7203.T）。
每個特徵都只用「那個市場開盤前就知道的事」，各市場的截止時間寫在 MARKETS。
"""
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "lib"))
import local_time
from stocks_predict import US_BUSINESS_DAY      # 美股行事曆

UNIVERSE = BASE_DIR / "data" / "stock_lists" / "universe.csv"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"
START = "2010-01-01"
WARMUP = 260                     # 算一年的上漲比例需要的天數
BETA_DAYS = 120

# 每個市場看哪些外部資料。"before"：日期早於目標日（美股當晚收盤，隔天早上才輪到亞洲）；
# "same"：同一天但已經收盤（亞洲收盤時美國還沒開盤）；"open"：同一天的開盤價（日韓 8 點、歐洲在美股開盤前 6 小時開盤）。
MARKETS = {
    "台股": {"index": "^TWII", "before": ["SPY", "QQQ", "^SOX", "EWT", "TSM", "^VIX"], "same": [],
           "open": ["^N225", "^KS11", "005930.KS"], "gap": ("EWT", "^TWII"), "cutoff": "台北 8:25 到 8:45（個股可到 9:00）", "night": "TXF.TW"},
    "日股": {"index": "^N225", "before": ["SPY", "QQQ", "^SOX", "EWJ", "NIY=F", "JPY=X", "^VIX", "^TWII"], "same": [],
           "open": [], "gap": ("NIY=F", "^N225"), "cutoff": "台北 8:00（東京 9:00）開盤前"},
    "美股": {"index": "SPY", "before": ["^VIX", "^TNX", "JPY=X"], "same": ["^N225", "^HSI", "^KS11", "^TWII"],
           "open": ["^GDAXI", "^FTSE"], "gap": None, "cutoff": "美國東部 9:30 開盤前"},
    # 期貨幾乎整天交易，所以只用新的一節開始之前的資料
    "期貨": {"index": "SPY", "before": ["^VIX", "^TNX", "JPY=X", "^N225", "^HSI", "^GDAXI"], "same": [],
           "open": [], "gap": None, "cutoff": "前一個交易日收盤後"},
}
LABELS = {"^N225": "日經", "^KS11": "韓國", "005930.KS": "三星電子", "^HSI": "香港", "^TWII": "台股", "^GDAXI": "德國", "^FTSE": "英國", "NIY=F": "日經期貨", "JPY=X": "日圓", "TXF.TW": "台指期夜盤"}
# 期交所的期貨，Yahoo 沒有歷史資料。歷史檔附在專案裡，之後的日子向 FinMind 查（期交所資料的轉載）
TAIFEX = {"TXF.TW": "TX", "TEF.TW": "TE", "TFF.TW": "TF"}
TAIFEX_FILE = BASE_DIR / "data" / "stock_lists" / "taifex.csv"
FINMIND = "https://api.finmindtrade.com/api/v4/data"
TAIFEX_SAVED = BASE_DIR / "lib" / "stocks_runs"      # 存上次下載到的，FinMind 次數用完時接著用
CLOSE = {"台股": ("Asia/Taipei", "13:30"), "日股": ("Asia/Tokyo", "15:30"), "美股": ("America/New_York", "16:00"), "期貨": ("America/New_York", "17:00")}
# 常用的中文說法；台股名稱已經在清單裡
ALIASES = {"輝達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA", "微軟": "MSFT", "超微": "AMD", "英特爾": "INTC", "美光": "MU", "博通": "AVGO",
           "亞馬遜": "AMZN", "谷歌": "GOOGL", "台積電ADR": "TSM", "世界先進": "5347.TWO", "長榮海運": "2603.TW", "長榮航空": "2618.TW", "豐田": "7203.T", "索尼": "6758.T", "任天堂": "7974.T", "軟銀": "9984.T",
           "日經": "^N225", "日經225": "^N225", "道瓊": "^DJI", "那斯達克": "^IXIC", "標普500": "^GSPC", "費半": "^SOX", "加權指數": "^TWII",
           "台指期": "TXF.TW", "臺指期": "TXF.TW", "台指期貨": "TXF.TW", "小台": "TXF.TW", "微台": "TXF.TW", "大台": "TXF.TW", "電子期": "TEF.TW", "金融期": "TFF.TW",
           "黃金期貨": "GC=F", "原油期貨": "CL=F", "日經期貨": "NIY=F", "日經225期貨": "NIY=F", "那斯達克期貨": "NQ=F", "道瓊期貨": "YM=F"}
NO_VOLUME = {"基金", "指數", "期貨"}   # 這些沒有可靠的成交量


# ---------- 清單 ----------

@lru_cache
def universe():
    with open(UNIVERSE, encoding="utf-8-sig", newline="") as file:
        return {r["代號"]: r for r in csv.DictReader(file)}


def resolve(text):
    """把使用者輸入的代號或名稱轉成 Yahoo 的代號。台股和日股都有的四位數代號以台股優先，日股請加 .T。"""
    listed, text = universe(), text.strip()
    if text in ALIASES:
        return ALIASES[text]
    code = text.upper()
    for one in (code, f"{code}.TW", f"{code}.TWO", f"{code}.T"):
        if one in listed:
            return one
    for one, row in listed.items():
        if row["名稱"].casefold() == text.casefold():
            return one
    return re.sub(r"^([A-Z]+)\.([A-Z])$", r"\1-\2", code) if not code.endswith(".T") else code      # BRK.B 在 Yahoo 是 BRK-B


def market_of(symbol):
    row = universe().get(symbol)
    if row:
        return row["市場"]
    for end, market in ((".TW", "台股"), (".TWO", "台股"), (".T", "日股"), ("=F", "期貨")):
        if symbol.endswith(end):
            return market
    return None if "." in symbol else "美股"


def kind_of(symbol, instrument=None):
    row = universe().get(symbol)
    if row:
        return row["種類"]
    return {"MUTUALFUND": "基金", "ETF": "ETF", "INDEX": "指數", "FUTURE": "期貨"}.get(instrument, "股票")


# ---------- 下載 ----------

class NoData(Exception):
    pass


def parse(reply, now, keep_open=False):
    """回傳（每日表格, 種類）。還沒收盤的那一天只是盤中價，丟掉；keep_open 時留下那天的開盤價，其他欄清空。"""
    chart = json.loads(reply)["chart"]["result"][0]
    meta = chart["meta"]
    if not chart.get("timestamp"):
        raise NoData("沒有每日資料")
    zone, quote = meta["exchangeTimezoneName"], chart["indicators"]["quote"][0]
    index = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert(zone).tz_localize(None).normalize()
    table = pd.DataFrame({k: quote[k] for k in ("open", "high", "low", "close", "volume")}, index=index, dtype=float)
    adjusted = chart["indicators"].get("adjclose")
    table["adjusted"] = np.asarray(adjusted[0]["adjclose"], dtype=float) if adjusted else table["close"]
    session = meta["currentTradingPeriod"]["regular"]
    if now < session["end"]:
        today = pd.Timestamp(session["start"], unit="s", tz="UTC").tz_convert(zone).tz_localize(None).normalize()
        table.loc[table.index >= today, ["high", "low", "close", "adjusted", "volume"]] = np.nan
    elif len(table) and np.isnan(table["close"].iloc[-1]) and meta["instrumentType"] not in ("FUTURE", "CURRENCY"):
        # Yahoo 有時漏掉最後一天的收盤價（2026-12-29、12-31 的台股 ETF），收盤後的報價裡有
        day = pd.Timestamp(meta.get("regularMarketTime", 0), unit="s", tz="UTC").tz_convert(zone).tz_localize(None).normalize()
        if day == table.index[-1] and meta.get("regularMarketPrice"):
            price = meta["regularMarketPrice"]
            values = {"close": price, "adjusted": price, "high": meta.get("regularMarketDayHigh"), "low": meta.get("regularMarketDayLow"), "volume": meta.get("regularMarketVolume")}
            for name, value in values.items():
                table.iloc[-1, table.columns.get_loc(name)] = np.nan if value is None else value
    table = table[~table.index.duplicated(keep="last")]
    good = (table["close"] > 0) & (table["adjusted"] > 0)
    if keep_open:
        good |= (table.index == table.index[-1]) & (table["open"] > 0)
    return table[good], meta["instrumentType"]


def ask_yahoo(address):
    request = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as answer:
        return answer.read()


def evening_price(reply, day, currency=False):
    """期貨、匯率在紐約 17:00 收盤，但 Yahoo 到半夜才算那天結束。從每小時的資料取 17:00 前的價格。

    歷史每日資料的收盤價接近紐約 16:00 的價格，所以優先用 15:00 那一小時的收盤，沒有才用更早的。
    匯率不一樣：和每小時的資料比對過，Yahoo 某一天的歷史收盤價其實是前一晚紐約 18–19 點的價格，這裡照同樣的算法才會和訓練時一致。
    """
    chart = json.loads(reply)["chart"]["result"][0]
    index = pd.to_datetime(chart.get("timestamp", []), unit="s", utc=True).tz_convert("America/New_York")
    close = pd.Series(chart["indicators"]["quote"][0].get("close", []), index=index, dtype=float).dropna()
    if currency:
        end = day - pd.Timedelta(hours=5)
        close = close[(close.index.tz_localize(None) <= end) & (close.index.tz_localize(None) > end - pd.Timedelta(days=4))]
        return float(close.iloc[-1]) if len(close) else None
    close = close[(close.index.tz_localize(None).normalize() == day) & (close.index.hour <= 15)]
    return float(close.iloc[-1]) if len(close) else None


def add_evening(symbol, table, now):
    """台北早上 5 點到 8 點（日股開盤前）要用的那一天，補上它的收盤價。"""
    york = pd.Timestamp(now, unit="s", tz="UTC").tz_convert("America/New_York")
    day = york.tz_localize(None).normalize()
    if york.hour < 17 or day.dayofweek > 4 or (len(table) and table.index[-1] >= day):
        return table
    price = evening_price(ask_yahoo(f"{YAHOO}{urllib.parse.quote(symbol)}?range=5d&interval=60m"), day, symbol.endswith("=X"))
    if price:
        table = pd.concat([table, pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 0.0, "adjusted": price}, index=[day])])
    return table


def read_taifex(rows):
    """FinMind 轉載的期交所每日行情轉成表格：每天取成交量最大的月份，漲跌都和「同一個月份前一天的結算價」比，換月才不會有假漲跌。

    夜盤的交易日期是它所屬的下一個交易日：12/1 的夜盤是 11/30 15:00 到 12/1 05:00，所以 12/1 早上開盤前已經知道。
    """
    rows = pd.DataFrame(rows, columns=["date", "futures_id", "contract_date", "open", "max", "min", "close", "spread", "volume", "trading_session"])
    rows = rows[rows["contract_date"].astype(str).str.fullmatch(r"\d{6}") & (rows["close"] > 0)]      # 不要週選、價差單；沒成交的價格是 0
    table = rows.rename(columns={"futures_id": "契約", "max": "high", "min": "low"}).assign(日期=pd.to_datetime(rows["date"]))
    table = table.sort_values("volume", kind="stable").groupby(["日期", "契約", "trading_session"]).tail(1)
    table["move"] = table["spread"] / (table["close"] - table["spread"])
    day = table[table["trading_session"] == "position"].set_index(["日期", "契約"])[["open", "high", "low", "close", "volume", "move"]]
    night = table[table["trading_session"] == "after_market"].set_index(["日期", "契約"])["move"].rename("night")
    return day.join(night, how="outer").reset_index().sort_values(["契約", "日期"])


@lru_cache(maxsize=3)
def taifex(contract, now):
    """附在專案裡的歷史，加上之後的日子；連不上時只用已經有的。每次都從歷史檔的隔天重抓，漏抓幾天也會自己補齊。now 只是讓快取每十分鐘更新一次。

    期交所自己的下載頁從 2027-01-01 起要求真人驗證，所以改向 FinMind 拿同一份資料（使用者 2026-12-31 已同意使用）。
    """
    history = pd.read_csv(TAIFEX_FILE, encoding="utf-8-sig", parse_dates=["日期"])
    history = history[history["契約"] == contract]
    path = TAIFEX_SAVED / f"taifex-{contract}.csv"
    later = None
    if path.exists():
        try:
            later = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["日期"])
        except ValueError:          # 存到一半關機留下的壞檔；從歷史檔的隔天重抓就會補齊
            print(f"{path.name} 壞掉了，重新下載")
    query = urllib.parse.urlencode({"dataset": "TaiwanFuturesDaily", "data_id": contract, "start_date": f"{history['日期'].max() + pd.Timedelta(days=1):%Y-%m-%d}"})
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{FINMIND}?{query}", headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as answer:
            rows = json.loads(answer.read())["data"]
        if rows:
            later = pd.concat([later, read_taifex(rows)]).drop_duplicates("日期", keep="last")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            later.to_csv(temporary, index=False, encoding="utf-8-sig")
            os.replace(temporary, path)
    except (OSError, ValueError, KeyError) as error:
        print(f"FinMind 連不上，{contract} 只用已經有的資料（{type(error).__name__}）")
    return pd.concat([history, later]).drop_duplicates("日期", keep="first").set_index("日期").sort_index()


def fetch_taifex(symbol, start=START):
    table = taifex(TAIFEX[symbol], int(time.time() // 600)).copy()
    table["adjusted"] = 100 * (1 + table["move"].fillna(0)).cumprod()
    return table[table.index >= start], "FUTURE"


def fetch(symbol, start=START, keep_open=False, tries=3):
    if symbol in TAIFEX:
        table, kind = fetch_taifex(symbol, start)
        return table[table["close"] > 0], kind
    now = int(time.time())
    address = f"{YAHOO}{urllib.parse.quote(symbol)}?period1={int(pd.Timestamp(start).timestamp())}&period2={now}&interval=1d"
    for attempt in range(tries):
        try:
            table, kind = parse(ask_yahoo(address), now, keep_open and not symbol.endswith(("=F", "=X")))
            if symbol.endswith(("=F", "=X")):
                table = add_evening(symbol, table, now)
            return table, kind
        except urllib.error.HTTPError as error:
            if error.code in (400, 404):
                raise NoData(f"Yahoo Finance 沒有 {symbol}") from error
            if attempt + 1 == tries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt + 1 == tries:
                raise
        except (ValueError, KeyError, IndexError, TypeError) as error:      # 被限流時偶爾回傳網頁或空的結果
            if attempt + 1 == tries:
                raise NoData(f"Yahoo Finance 回傳的 {symbol} 資料看不懂，請晚點再試") from error
        time.sleep(2 * 3 ** attempt)       # 被限流時等久一點


def fetch_many(symbols, start=START, workers=6, progress=None, keep_open=False):
    """回傳（{代號: (表格, 種類)}, {代號: 原因}）；一檔失敗不影響其他檔。"""
    good, bad = {}, {}

    def one(symbol):
        try:
            return symbol, fetch(symbol, start, keep_open), None
        except Exception as error:
            return symbol, None, f"{type(error).__name__}: {error}"

    with ThreadPoolExecutor(workers) as pool:
        for i, (symbol, result, error) in enumerate(pool.map(one, symbols), 1):
            if error:
                bad[symbol] = error
            else:
                good[symbol] = result
            if progress and i % progress == 0:
                print(f"  已下載 {i}／{len(symbols)}", flush=True)
    return good, bad


def signal_symbols(market):
    spec = MARKETS[market]
    return list(dict.fromkeys([spec["index"], *spec["before"], *spec["same"], *spec["open"]]))


def fetch_signals(market, start=START):
    good, bad = fetch_many(signal_symbols(market), start, keep_open=True)
    if bad:
        raise SystemExit("無法下載外部市場的資料：" + "；".join(f"{s} {e}" for s, e in bad.items()))
    signals = {s: table for s, (table, _) in good.items()}
    if "night" in MARKETS[market]:
        signals[MARKETS[market]["night"]] = fetch_taifex(MARKETS[market]["night"], start)[0]     # 缺最近的夜盤也能預測，只是比較不準
    return signals


# ---------- 特徵 ----------

def limit_of(symbol, kind):
    """超過這個幅度的漲跌當作分割、減資或錯誤報價，不拿來學也不計分。"""
    if kind == "興櫃":                               # 興櫃沒有漲跌幅限制
        return 0.5
    if market_of(symbol) == "台股" and kind == "股票":
        return 0.105
    return 0.25 if market_of(symbol) in ("台股", "期貨") else 0.5


def next_day(date, market="台股"):
    """下一個交易日。美股照美國行事曆；台股、日股只排除元旦假期，其他國定假日請用 --day 指定。"""
    if market in ("美股", "期貨"):
        return date + US_BUSINESS_DAY
    day = date + pd.offsets.BDay(1)
    while (day.month, day.day) == (1, 1) or (market == "日股" and (day.month, day.day) in ((12, 31), (1, 2), (1, 3))):
        day += pd.offsets.BDay(1)
    return day


def is_open(day, market):
    return next_day(day - pd.Timedelta(days=1), market) == day


def is_over(day, market, now=None):
    """那個交易日在當地是不是已經收盤了。"""
    zone, close = CLOSE[market]
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    return now >= pd.Timestamp(f"{day:%Y-%m-%d} {close}", tz=zone)


def late_korea(days):
    """韓國每年第一個交易日和大學入學考試日延後開盤，那時台股也開盤了，不能用。"""
    exam = (days.month == 11) & (days.dayofweek == 3) & (days.day >= 7) & (days.day <= 23)
    return exam | (days == "2020-12-03") | ((days.month == 1) & (days.day <= 4))


def make_table(symbol, data, signals, kind="股票", target=None):
    """每一列是一個交易日收盤後、下一個交易日開盤前知道的事；最後一列是還沒發生的那天，沒有答案。"""
    market = market_of(symbol)
    spec = MARKETS[market]
    if kind not in NO_VOLUME:
        data = data[data["volume"] > 0]              # 停牌或沒有成交的日子
    if len(data) < 30:
        raise NoData(f"{symbol} 的交易日太少（{len(data)} 天）")
    dates = data.index
    change = data["adjusted"].pct_change()
    event = change.abs() > limit_of(symbol, kind)
    change = change.mask(event, 0).fillna(0)
    price = (1 + change).cumprod()
    spread = change.rolling(20).std()
    scale = spread.clip(lower=1e-4)
    gain, loss = change.clip(lower=0).rolling(14).mean(), (-change.clip(upper=0)).rolling(14).mean()
    span = (data["high"] - data["low"]).where(lambda v: v > 0)
    x = {
        "漲跌": change / scale, "前1天": change.shift(1) / scale, "前2天": change.shift(2) / scale,
        "5日報酬": price.pct_change(5) / scale, "20日報酬": price.pct_change(20) / scale,
        "收盤／5日均": (price / price.rolling(5).mean() - 1) / scale,
        "收盤／20日均": (price / price.rolling(20).mean() - 1) / scale,
        "收盤／60日均": (price / price.rolling(60).mean() - 1) / scale,
        "20日波動": np.log(scale), "波動變化": change.rolling(5).std() / scale,
        "RSI": gain / (gain + loss), "日內位置": (data["close"] - data["low"]) / span,
        "盤中漲跌": (data["close"] / data["open"].where(data["open"] > 0) - 1) / scale,
        "一年上漲比例": (change > 0).rolling(250).mean(), "一年平盤比例": (change == 0).rolling(250).mean(),
        "近20日平盤比例": (change == 0).rolling(20).mean(),
    }
    value = (data["close"] * data["volume"]).where(lambda v: v > 0)
    x["成交值比"] = np.log(value / value.rolling(20).mean())
    x = pd.DataFrame(x)
    if kind in NO_VOLUME:
        x[["成交值比", "日內位置", "盤中漲跌"]] = np.nan

    if target is not None and not is_open(target, market):
        raise NoData(f"{market} {target:%Y-%m-%d} 沒有開市")
    if target is None:
        target = next_day(dates[-1], market)
    if (target - dates[-1]).days > 14 and target > local_time.today():     # 春節最長也不到兩週
        raise NoData(f"資料只到 {dates[-1]:%Y-%m-%d}，離 {target:%Y-%m-%d} 太久")
    if target <= dates[-1]:
        raise NoData(f"要預測的日子必須晚於資料的最後一天（{dates[-1]:%Y-%m-%d}）")
    days = pd.DatetimeIndex([*dates, target])
    ready = np.ones(len(dates), dtype=bool)          # 外部資料有沒有涵蓋到那一天
    closes = {name: table["close"].dropna() for name, table in signals.items()}

    def known(name, side):
        """每個交易日開盤前，這個外部市場最後一筆收盤價（取對數）。"""
        series = closes[name]
        at = series.index.searchsorted(days, side=side) - 1
        return np.where(at >= 0, np.log(series.to_numpy())[np.maximum(at, 0)], np.nan)

    moves = {}
    for name in spec["before"]:
        moves[name] = np.diff(known(name, "left"))
        ready &= np.asarray(days[1:] - closes[name].index[-1] <= pd.Timedelta(days=5))
    for name in spec["same"]:
        moves[name] = np.diff(known(name, "right"))
        ready &= np.asarray(days[1:] - closes[name].index[-1] <= pd.Timedelta(days=5))
    for name in spec["open"]:
        opened = np.log(signals[name]["open"].where(lambda v: v > 0)).reindex(days[1:]).to_numpy()
        closed = np.log(closes[name]).reindex(dates, method="ffill").to_numpy()
        move = opened - closed
        if name.endswith(".KS") or name == "^KS11":
            move = np.where(late_korea(days[1:]), np.nan, move)
        moves[f"早{name}"] = np.where(np.abs(move) > 0.25, np.nan, move)
    if "night" in spec:
        night = signals[spec["night"]]["night"].reindex(days[1:]).to_numpy() if spec["night"] in signals else np.full(len(dates), np.nan)
        moves["夜盤"] = np.where(np.abs(night) > 0.2, np.nan, night)
    local = closes[spec["index"]].pct_change()
    index_move = local.reindex(dates).fillna(0)
    needed = days[-1] - US_BUSINESS_DAY              # 目標日之前最後一個美股交易日，還沒收盤就不能預測
    ready[-1] &= closes["SPY"].index[-1] >= needed
    following = change.shift(-1)

    # 這檔股票平常跟著外部市場動多少：只用「已經知道答案」的日子算，所以要往後移一天
    def follow(move):
        move = pd.Series(np.nan_to_num(move), index=dates)
        both, square = (move * following).rolling(BETA_DAYS, min_periods=60).sum(), (move ** 2).rolling(BETA_DAYS, min_periods=60).sum()
        return (both / square.where(square > 0)).shift(1)

    for name, move in moves.items():
        x[f"外{name}"] = move * 100
        x[f"跟{name}"] = follow(move) * move / scale
    x["大盤漲跌"] = index_move.to_numpy() * 100
    x["比大盤強"] = (price.pct_change(5) - (1 + index_move).cumprod().pct_change(5)) / scale
    if spec["gap"]:                                  # 期貨或海外 ETF 和當地大盤的差距，偏離平常時開盤會補上
        far, near = spec["gap"]
        gap = pd.Series(known(far, "left")[1:] - np.log(closes[near]).reindex(dates, method="ffill").to_numpy(), index=dates)
        gap = gap - gap.rolling(20).mean()
        x["價差"] = gap * 100
        x["跟價差"] = follow(gap.to_numpy()) * gap / scale
    x["VIX"] = known("^VIX", "left")[1:]
    x["休市天數"] = np.minimum((days[1:] - dates).days, 15)
    # 當天早上才有的資料還缺哪些（太早執行，或那個市場休市）
    late = [n for n in spec["same"] if closes[n].index[-1] < days[-1]] + [n for n in spec["open"] if np.isnan(moves[f"早{n}"][-1])]
    late += [spec["night"]] if "night" in spec and np.isnan(moves["夜盤"][-1]) else []
    late += [n for n in ("NIY=F", "JPY=X") if n in spec["before"] and closes[n].index[-1] < needed]
    x = x.replace([np.inf, -np.inf], np.nan).astype("f4")
    usable = (ready & following.notna().to_numpy() & ~event.shift(-1, fill_value=False).to_numpy()
              & (np.arange(len(dates)) >= min(WARMUP, len(dates))))
    return {"symbol": symbol, "x": x, "y": (following > 0).to_numpy(), "move": following.to_numpy(), "day": days[1:],
            "usable": usable, "ready": bool(ready[-1]), "needed": needed, "late": [LABELS[n] for n in late], "close": float(data["close"].iloc[-1]), "last": dates[-1]}
