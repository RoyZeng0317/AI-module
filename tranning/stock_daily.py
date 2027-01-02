"""每天開盤前先記下預測，收盤後再對答案。這是唯一沒辦法偷看的成績單。

    python tranning/stock_daily.py              # 交易日早上 8:25 到 9:00 執行：對之前的答案，再記下今天的預測
    python tranning/stock_daily.py --show       # 只看成績

Excel 沒更新的日子，自動從 Yahoo Finance 補上（使用者 2026-12-30 同意），不會改動 Excel。
紀錄存成 CSV，每檔每天只有第一次的預測算數；9 點開盤後才執行就不記。
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stock_models as models

base = models.base
LOG = base.BASE_DIR / "lib" / "stocks_runs" / "daily.csv"
COLUMNS = ["日期", "代號", "預測時間", "日韓開盤價", "綜合", *models.NAMES, "預測", "有把握", "模型訓練到", "前收盤", "收盤", "結果"]
GOAL, MIN_DAYS = 0.9, 100


def ask_yahoo(code, options):
    request = urllib.request.Request(f"{base.YAHOO}{code}.TW?{options}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as reply:
        return json.loads(reply.read())["chart"]["result"][0]


def fetch_taiwan(code, now=None, cache=None):
    """最近三個月已經收盤的日子。Yahoo 沒有成交值，用當天高低開收的平均價估計。

    Yahoo 偶爾會漏掉某一天（2026-12-29 的三檔 ETF 就是），先用存過的、再用當天的即時報價補；補不起來就停下來，
    不然漲跌會跨兩天，還會被誤認成休市。
    """
    now = now or time.time()
    chart = ask_yahoo(code, "range=3mo&interval=1d")
    quote = parse_taiwan(chart, now)
    saved = Path(cache) / f"{code}.csv" if cache else None
    if saved and saved.exists():
        old = pd.read_csv(saved, parse_dates=["date"])
        quote = pd.concat([quote.dropna(), old]).drop_duplicates("date").pipe(
            lambda known: pd.concat([known, quote[~quote["date"].isin(known["date"])]])).sort_values("date", ignore_index=True)
    if quote["close"].isna().any():
        quote = fill(quote, chart, ask_yahoo(code, "range=1d&interval=5m"), ask_yahoo(code, "range=1mo&interval=5m"))
    holes = quote.loc[quote["close"].isna(), "date"]
    if len(holes):
        raise SystemExit(f"Yahoo 缺少 {code} 在 {holes.iloc[0]:%Y-%m-%d} 的收盤價")
    if saved:
        saved.parent.mkdir(parents=True, exist_ok=True)
        temporary = saved.with_suffix(".tmp")
        quote.to_csv(temporary, index=False)
        os.replace(temporary, saved)
    return quote


def local_day(stamp):
    return pd.Timestamp(stamp, unit="s", tz="UTC").tz_convert("Asia/Taipei").tz_localize(None).normalize()


def read_chart(chart):
    quote = pd.DataFrame({k: chart["indicators"]["quote"][0][k] for k in ("open", "high", "low", "close", "volume")}, dtype=float)
    quote.insert(0, "date", pd.DatetimeIndex([local_day(t) for t in chart["timestamp"]]))
    return quote


def tidy(quote):
    quote = quote.assign(volume=quote["volume"] / 1000)   # Excel 用張
    quote["value"] = quote[["open", "high", "low", "close"]].mean(axis=1, skipna=False) * quote["volume"]
    return quote[["date", "close", "volume", "value"]].reset_index(drop=True)


def parse_taiwan(chart, now):
    """只留已經收盤的日子；沒有成交的日子拿掉，Yahoo 漏掉的日子留著空白。"""
    quote = read_chart(chart).drop_duplicates("date", keep="last")
    # 下午兩點以前，今天的數字還是盤中價
    today, hour = local_day(now), pd.Timestamp(now, unit="s", tz="UTC").tz_convert("Asia/Taipei").hour
    quote = quote[(quote["date"] < today) | ((quote["date"] == today) & (hour >= 14))]
    quote.loc[quote.isna().any(axis=1), ["open", "high", "low", "close", "volume"]] = np.nan
    return tidy(quote[quote["volume"] != 0])


def fill(quote, daily, latest, minutes):
    """用報價裡的正式收盤價補空白，成交量用五分鐘資料估計。只有最近兩個交易日補得到。"""
    quote, bars = quote.copy(), read_chart(minutes).dropna().groupby("date").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).reset_index()
    last = local_day(daily["meta"]["regularMarketTime"])
    official = {last: daily["meta"].get("regularMarketPrice")}
    before = quote.loc[quote["date"] < last, "date"]
    if len(before) and local_day(latest["meta"]["regularMarketTime"]) == last and local_day(latest["timestamp"][0]) == last:
        official[before.iloc[-1]] = latest["meta"].get("previousClose")
    guess = tidy(bars).set_index("date")
    share = (quote.set_index("date")["volume"] / guess["volume"]).median()
    for i in quote.index[quote["close"].isna()]:
        day = quote.loc[i, "date"]
        if official.get(day) and day in guess.index:
            quote.loc[i, ["close", "volume", "value"]] = [official[day], guess.loc[day, "volume"] * share, guess.loc[day, "value"] * share]
    return quote


def extend(data, recent, code):
    """把 Excel 之後的日子接上去。重疊的收盤價對不上（分割、減資）就停下來，不硬接。"""
    both = data.merge(recent, on="date", suffixes=("", "_y")).tail(10)
    if both.empty:
        raise SystemExit(f"{code} 的 Excel 只到 {data['date'].iloc[-1]:%Y-%m-%d}，和 Yahoo 的資料接不起來，請更新 Excel")
    if (np.abs(both["close"] / both["close_y"] - 1) > 0.005).any():
        raise SystemExit(f"{code} 的 Excel 和 Yahoo 收盤價不一致，可能有分割或減資，請更新 Excel")
    # Yahoo 的成交量不含盤後和鉅額交易，比 Excel 少，照重疊日子的比例放大
    recent = recent.copy()
    recent[["volume", "value"]] *= (both["volume"] / both["volume_y"]).median()
    return pd.concat([data[["date", "close", "volume", "value"]], recent[recent["date"] > data["date"].iloc[-1]]], ignore_index=True)


def load_prices(codes, data_dir=base.DATA_DIR, now=None, cache=None):
    """回傳每檔的完整價格；資料有問題的股票印出原因後跳過。"""
    prices = {}
    for code in sorted({*codes, "0050", "2330"}):
        try:
            prices[code] = extend(base.read_prices(base.find_file(code, data_dir)), fetch_taiwan(code, now, cache), code)
        except (SystemExit, Exception) as error:
            print(f"{code} 先跳過：{error}")
    recent = {c: set(p["date"].tail(40)) for c, p in prices.items()}
    for code in list(prices):   # 別檔都有、只有這檔沒有的日子：停牌或 Yahoo 漏掉，漲跌會跨好幾天
        others = [d for c, d in recent.items() if c != code]
        gap = [d for d in (set.intersection(*others) if others else set()) - recent[code] if d > min(recent[code])]
        if gap:
            print(f"{code} 先跳過：缺少 {min(gap):%Y-%m-%d} 的資料")
            del prices[code]
    return prices


def threshold_for(y, chance, goal=GOAL, days=MIN_DAYS):
    """最寬鬆的把握門檻，讓驗證期間的準確率還有 goal；至少要有 days 天，否則多半是運氣。找不到回傳 None。"""
    sure = np.abs(chance - 0.5)
    order = np.argsort(-sure)
    correct, ranked = ((chance >= 0.5) == y)[order], sure[order]
    whole = np.append(ranked[1:] < ranked[:-1], True)   # 分數相同的日子要一起算，門檻分不開它們
    reach = np.flatnonzero(whole & (np.cumsum(correct) / np.arange(1, len(y) + 1) >= goal)) + 1
    return float(ranked[reach[-1] - 1]) if len(reach) and reach[-1] >= days else None


def thresholds(checked):
    """驗證期間（2019–2024）每檔、每種模型要多有把握才有九成。"""
    return {c: {k: threshold_for(r["y"], r["chance"][k]) for k in ("綜合", "綜合（8 點前）")} for c, r in checked.items()}


def read_log(path=LOG):
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"代號": str, "結果": str, "預測": str, "有把握": str}, encoding="utf-8-sig")


def write_log(log, path=LOG):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log[COLUMNS].to_csv(path.with_suffix(".tmp"), index=False, encoding="utf-8-sig")
    os.replace(path.with_suffix(".tmp"), path)


def predict(saved, limits, prices, day, us, asia, made):
    """回傳今天每檔的預測，每檔一列。最新收盤日比別檔舊的股票先跳過，否則漲跌會跨好幾天。"""
    if not {"0050", "2330"} <= set(prices):
        return []
    rows, newest = [], max(p["date"].iloc[-1] for p in prices.values())
    if any(prices[c]["date"].iloc[-1] < newest for c in ("0050", "2330")):   # 每檔的特徵都用到這兩檔
        return rows
    for code in sorted({c for _, c, _ in saved["models"]["tabular"]} & set(prices)):
        if prices[code]["date"].iloc[-1] < newest:
            continue
        tables = {code: models.make_table(code, prices[code], us, prices["0050"], prices["2330"], asia, day)}
        table = tables[code]
        if table["x"].iloc[-1].isna().any():
            continue
        morning = bool(table["morning"][-1])
        chance = models.predict_all(saved["models"], tables, {code: np.array([len(table["x"]) - 1])}, morning)[code]
        limit, score = limits[code]["綜合" if morning else "綜合（8 點前）"], float(chance["綜合"][0])
        rows.append({"日期": f"{day:%Y-%m-%d}", "代號": code, "預測時間": f"{made:%Y-%m-%d %H:%M}", "日韓開盤價": "有" if morning else "沒有",
                     "綜合": round(score, 4), **{k: round(float(chance[k][0]), 4) for k in models.NAMES},
                     "預測": "漲" if score >= 0.5 else "不漲", "有把握": "是" if limit is not None and abs(score - 0.5) >= limit else "否",
                     "模型訓練到": saved["end"], "前收盤": prices[code]["close"].iloc[-1]})
    return rows


def answer(log, prices):
    """已經收盤的日子填上結果；台股那天休市就標記休市。"""
    log = log.copy()
    for column in ("收盤", "結果"):
        log[column] = log[column].astype(object)
    for i, row in log[log["結果"].isna()].iterrows():
        data = prices.get(row["代號"])
        if data is None or data["date"].iloc[-1] < pd.Timestamp(row["日期"]):
            continue
        found = data.index[data["date"] == row["日期"]]
        if not len(found):
            log.loc[i, "結果"] = "休市"
            continue
        close, before = data["close"].iloc[found[0]], data["close"].iloc[found[0] - 1]
        log.loc[i, "收盤"] = close
        log.loc[i, "結果"] = "對" if (close > before) == (row["預測"] == "漲") else "錯"
    return log


def show(log):
    done = log[log["結果"].isin(["對", "錯"])]
    if done.empty:
        return ["還沒有可以對答案的日子。"]
    lines = [f"已對答案 {done['日期'].nunique()} 個交易日（{done['日期'].min()} 到 {done['日期'].max()}）"]
    for name, part in [*done.groupby("代號"), ("全部", done)]:
        sure = part[part["有把握"] == "是"]
        lines.append(f"{name}：有把握 {(sure['結果'] == '對').sum()}／{len(sure)} 對" + (f"（{(sure['結果'] == '對').mean():.0%}）" if len(sure) else "")
                     + f"，佔 {len(sure) / len(part):.0%} 的日子；每天都預測 {(part['結果'] == '對').mean():.0%}")
    if done["日期"].nunique() < 60:
        lines.append("天數還少，這些百分比會大幅跳動，不能當成真正的準確率。")
    return lines


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="開盤前記下預測、收盤後對答案（僅供學習，不是投資建議）")
    parser.add_argument("--show", action="store_true", help="只看成績")
    parser.add_argument("--data-dir", type=Path, default=base.DATA_DIR)
    parser.add_argument("--models", type=Path, default=models.MODELS)
    parser.add_argument("--log", type=Path, default=LOG)
    args = parser.parse_args()
    log = read_log(args.log)
    if args.show:
        print("\n".join(show(log)))
        return
    saved = models.load_saved(args.models)
    if saved is None or "limits" not in saved:
        raise SystemExit("沒有已訓練的模型，或模型裡沒有九成把握的門檻")
    now = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    day = now.normalize()
    prices = load_prices({c for _, c, _ in saved["models"]["tabular"]}, args.data_dir, cache=args.log.parent / "prices")
    log = answer(log, prices)
    write_log(log, args.log)
    if day.weekday() >= 5 or now.hour >= 9:
        print("現在不是交易日的開盤前，只對答案，不記新的預測。")
    elif set(saved["limits"]) <= set(log.loc[log["日期"] == f"{day:%Y-%m-%d}", "代號"]):
        print("今天已經記過了，以第一次的預測為準。")
    else:
        us = models.load_us(day - base.US_BUSINESS_DAY)
        if us.index[-1] < day - base.US_BUSINESS_DAY:
            raise SystemExit(f"美股資料只到 {us.index[-1]:%Y-%m-%d}，還不能預測")
        rows = predict(saved, saved["limits"], prices, day, us, models.load_asia(day), now)
        if pd.Timestamp.now(tz="Asia/Taipei").hour >= 9:
            raise SystemExit("算完時已經開盤，今天不記")
        noted = set(log.loc[log["日期"] == f"{day:%Y-%m-%d}", "代號"])   # 記過的不改，只補上次缺資料的
        rows = [r for r in rows if r["代號"] not in noted]
        missing = set(saved["limits"]) - noted - {r["代號"] for r in rows}
        if missing:
            print(f"資料還沒到齊，這次沒有記：{'、'.join(sorted(missing))}。9 點前可以再執行一次。")
        fresh = pd.DataFrame(rows, columns=COLUMNS)
        write_log(fresh if log.empty else pd.concat([log, fresh], ignore_index=True), args.log)
        for r in rows:
            print(f"{r['代號']}：{r['預測']}（{r['綜合']}）{'有把握' if r['有把握'] == '是' else '沒有把握'}，日韓開盤價{r['日韓開盤價']}")
        log = read_log(args.log)
    print("\n".join(show(log)))


if __name__ == "__main__":
    main()
