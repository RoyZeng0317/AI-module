"""用自己過去的價量，加上前一晚已收盤的美股，預測下一個交易日的收盤價會不會上漲。

需要的套件：pip install scikit-learn pandas openpyxl
（Yahoo Finance 連不上時會改用 Hugging Face 的備用資料，那需要 pip install pyarrow huggingface_hub）
    python lib/stocks_predict.py                    # 回測並預測 6116
    python lib/stocks_predict.py --stock 2330       # 換一檔股票（data/Stocks Info/ 裡有的都可以）
    python lib/stocks_predict.py --stock all        # 全部股票
    python lib/stocks_predict.py --no-news          # 不要上網整理新聞（見 stocks_news.py）
沒有 Excel 的台股、日股、美股、基金、期貨會自動改用 tranning/market_models.py。

美股在台北時間清晨收盤，台股 9 點才開盤，所以開盤前就能知道。每次執行都會重新訓練，只要幾秒。
預測的是「和前一天收盤價相比」，美股的影響多半在開盤那一刻就反映了，所以猜對不等於開盤買進會賺。
股價沒有還原除權息：超過漲跌幅上限的分割、減資會排除，但小於 10% 的除息仍會被當成下跌。
僅供學習，不是投資建議。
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
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "Stocks Info"
US_CACHE = BASE_DIR / "lib" / "stocks_runs" / "us_market.csv"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"   # 美股收盤後很快就有
BACKUP_SOURCE = "hf://datasets/defeatbeta/yahoo-finance-data/data/US/stock_prices.parquet"   # 約台北中午更新，ODC-BY 授權

# 大盤、台積電與聯電的美國掛牌，以及和台灣電子業連動的公司
US_SYMBOLS = ["SPY", "TSM", "UMC", "ASX", "MU", "AMD", "NVDA", "AMAT", "LRCX", "AAPL",
              "GLW", "INTC", "QCOM", "MSFT", "CHT"]


class USMarketHolidays(AbstractHolidayCalendar):
    rules = [Holiday("元旦", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay,
             Holiday("六月節", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
             Holiday("國慶日", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("聖誕節", month=12, day=25, observance=nearest_workday)]


US_BUSINESS_DAY = CustomBusinessDay(calendar=USMarketHolidays())
WARMUP = 60           # 60 日均線需要的天數
PRICE_LIMIT = 0.1005  # 台股漲跌幅上限 10%，超過的一定是分割、減資或除權息，不是真的漲跌
LEVERAGED_LIMIT = 0.2005  # 國內兩倍槓桿 ETF（代號結尾是 L，例如 00631L）的上限是 20%
VAL_START, TEST_START = "2023-01-01", "2025-01-01"
TARGET = 0.75         # 「有把握」的標準：扣掉誤差後，驗證期間的準確率仍有 75%


def stock_codes(data_dir=DATA_DIR):
    return sorted({p.name.split("-")[0] for p in Path(data_dir).glob("[!~]*-*.xlsx")})


def find_file(code, data_dir=DATA_DIR):
    """同一檔股票有多份時，用檔名結束日期最新的那份。"""
    files = sorted(Path(data_dir).glob(f"{code}-*.xlsx"), key=lambda p: p.stem.split("-")[-1])
    if not files:
        codes = "、".join(stock_codes(data_dir))
        raise SystemExit(f"找不到股票 {code} 的資料，目前有：{codes or '（沒有任何檔案）'}")
    return files[-1]


def read_prices(path):
    # 檔案裡的「N 日均價」「近 N 月最高／最低」是還原股價，會把日後的除權息、減資回頭算進過去，
    # 拿來當特徵等於偷看未來，所以只讀當天的原始數字，均線自己算。
    names = {"日期": "date", "未調整收盤價(元)": "close", "當日成交量": "volume", "當日成交值": "value"}
    try:
        data = pd.read_excel(path, header=1, usecols=list(names)).rename(columns=names)
    except ValueError as error:
        raise SystemExit(f"{Path(path).name} 的欄位不符，需要：{'、'.join(names)}（{error}）")
    data["date"] = pd.to_datetime(data["date"].astype(str), errors="coerce")
    for name in ("close", "volume", "value"):
        text = data[name].astype(str).str.replace(",", "")
        data[name] = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad = data.isna().any(axis=1) | (data["close"] <= 0) | (data["volume"] < 0) | (data["value"] < 0)
    if bad.any():
        # 直接刪掉會讓前後兩天被當成連續兩天，所以停下來請使用者修正。標題佔兩列，所以加 3。
        raise SystemExit(f"{Path(path).name} 第 {bad.idxmax() + 3} 列有缺漏或不合理的數字")
    if data["date"].duplicated().any():
        raise SystemExit(f"{Path(path).name} 有重複的日期")
    data = data.sort_values("date")   # 有的檔案由新到舊，有的由舊到新
    # 停牌日沒有成交，收盤價只是沿用前一天
    data = data[(data["volume"] > 0) & (data["value"] > 0)]
    return data.reset_index(drop=True)


def price_limit(code):
    return LEVERAGED_LIMIT if code.upper().endswith("L") else PRICE_LIMIT


def parse_yahoo(reply, now):
    """把 Yahoo 的回覆轉成每日收盤價；還沒收盤的那一天只是盤中價，不能用。"""
    chart = json.loads(reply)["chart"]["result"][0]
    days = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    close = pd.Series(chart["indicators"]["quote"][0]["close"], index=days.strftime("%Y-%m-%d"), dtype=float)
    session = chart["meta"]["currentTradingPeriod"]["regular"]
    if now < session["end"]:
        today = pd.Timestamp(session["start"], unit="s", tz="UTC").tz_convert("America/New_York")
        close = close[close.index < today.strftime("%Y-%m-%d")]
    return close[~close.index.duplicated(keep="last")]      # Yahoo 偶爾同一天給兩筆，不去掉會整批改用備用來源


def from_yahoo():
    now = int(time.time())
    start = int(pd.Timestamp("2008-06-01").timestamp())
    prices = {}
    for symbol in US_SYMBOLS:
        address = f"{YAHOO}{symbol}?period1={start}&period2={now}&interval=1d"
        request = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=20) as reply:
            prices[symbol] = parse_yahoo(reply.read(), now)
    return pd.DataFrame(prices)


def from_backup():
    rows = pd.read_parquet(BACKUP_SOURCE, columns=["symbol", "report_date", "close"],
                           filters=[("symbol", "in", US_SYMBOLS), ("report_date", ">=", "2008-06-01")])
    return rows.assign(close=rows["close"].astype(float)).pivot(index="report_date", columns="symbol", values="close")


def download_us(path=US_CACHE):
    """下載美股收盤價，存成一個小 CSV。"""
    try:
        table = from_yahoo()
    except Exception as error:   # 連不上、被限流或格式改變
        print(f"Yahoo Finance 無法使用（{type(error).__name__}），改用備用來源…")
        table = from_backup()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先寫到暫存檔再換名字，中途斷掉才不會留下壞掉的檔案
    temporary = path.with_suffix(".tmp")
    table = table[US_SYMBOLS].sort_index()
    table = table.loc[:table.dropna().index[-1]]   # 最後幾天如果有股票還沒更新，整天不要
    table.ffill().dropna().to_csv(temporary)       # 更早以前零星缺的，只補那一檔
    os.replace(temporary, path)


def read_us(path):
    """讀取存好的美股資料；沒有檔案或內容不完整就回傳 None，讓它重新下載。"""
    try:
        table = pd.read_csv(path, index_col=0, parse_dates=True)
    except (OSError, ValueError):
        return None
    complete = (list(table.columns) == US_SYMBOLS and len(table) and isinstance(table.index, pd.DatetimeIndex)
                and not table.isna().any().any())
    return table if complete else None


def load_us(needed, path=US_CACHE):
    """needed 是這次預測需要的最後一個美股交易日，手上的資料不夠新就重新下載。"""
    table = read_us(path)
    if table is not None and table.index[-1] >= needed:
        return table
    print("下載美股資料…")
    try:
        download_us(path)
    except Exception as error:   # 網路、套件、來源格式都可能出錯，有舊資料就先用舊的
        if table is None:
            raise SystemExit(f"無法下載美股資料，請檢查網路與套件（{type(error).__name__}: {error}）")
        print(f"下載失敗，先用舊資料（{type(error).__name__}）")
    table = read_us(path)
    if table is None:
        raise SystemExit("下載的美股資料不完整，請稍後再試")
    return table


def next_weekday(date):
    """下一個平日。台股如果剛好休市，實際會是更晚的日子，要等開盤前再跑一次。"""
    return date + pd.offsets.BDay(1)


def make_samples(data, us, limit=PRICE_LIMIT):
    """回傳特徵、答案、答案日期、答案是否可用；最後一列是還沒發生的下一個交易日，沒有答案。"""
    if len(data) <= WARMUP:
        raise SystemExit(f"至少需要 {WARMUP + 1} 個交易日，只有 {len(data)} 個")
    change = data["close"].pct_change().fillna(0)
    event = change.abs() > limit
    change = change.mask(event, 0)
    price = (1 + change).cumprod()    # 去掉分割、減資造成的假漲跌
    value = data["value"]
    own = pd.DataFrame({
        "漲跌幅": change, "前1天漲跌幅": change.shift(1), "前2天漲跌幅": change.shift(2),
        "收盤／5日均價": price / price.rolling(5).mean() - 1,
        "收盤／20日均價": price / price.rolling(20).mean() - 1,
        "收盤／60日均價": price / price.rolling(60).mean() - 1,
        "收盤／當日均價": data["close"] / (value / data["volume"]) - 1,
        "成交值／20日均值": np.log(value / value.rolling(20).mean()),
        "20日波動": change.rolling(20).std(),
    })
    # 第 i 列用到第 i 天收盤為止的資料，答案是第 i+1 天
    days = pd.DatetimeIndex([*data["date"], next_weekday(data["date"].iloc[-1])])
    # 美股日期必須早於台股日期：同一天的美股要到隔天清晨才收盤，用了就是偷看
    latest = us.index.searchsorted(days, side="left") - 1
    if latest[0] < 0:
        raise SystemExit("美股資料開始的日期太晚，涵蓋不到這檔股票")
    overnight = np.diff(np.log(us.to_numpy())[latest], axis=0)
    x = own.join(pd.DataFrame(overnight, columns=us.columns, index=own.index)).iloc[WARMUP - 1:]
    y = (change[WARMUP:] > 0).to_numpy(int)
    dates = days[WARMUP:-1]
    # 美股資料結束之後的日子，算出來的美股變化會是假的 0，不能拿來訓練或評分
    covered = np.asarray(dates <= us.index[-1] + US_BUSINESS_DAY)
    return x, y, dates, covered & ~event[WARMUP:].to_numpy()


def build_model():
    from sklearn.ensemble import ExtraTreesClassifier
    # 只用四分之一的 CPU 執行緒，電腦不會吵也不會卡
    return ExtraTreesClassifier(300, min_samples_leaf=20, max_features=0.4, random_state=0,
                                n_jobs=max(1, (os.cpu_count() or 4) // 4))


def fit_predict(x, y, train_rows, test_rows):
    model = build_model().fit(x[train_rows], y[train_rows])
    return model.predict_proba(x[test_rows])[:, 1]


def pick_threshold(y, chance):
    """找出把握要多高，驗證期間的準確率扣掉誤差後才有 75%；找不到就回傳 None。

    門檻是從好幾個裡挑出來的，剛好 75% 多半是運氣，換一段期間就會掉下來，所以要扣掉誤差。
    """
    confidence = np.abs(chance - 0.5)
    correct = (chance >= 0.5) == y
    for share in np.arange(1, 0.05, -0.1):
        threshold = np.quantile(confidence, 1 - share)
        chosen = confidence >= threshold
        accuracy, days = correct[chosen].mean(), chosen.sum()
        if days >= 30 and accuracy - 1.96 * np.sqrt(accuracy * (1 - accuracy) / days) >= TARGET:
            return float(threshold)
    return None


def score(train_y, test_y, chance):
    """和「永遠猜訓練期間比較常見的那一邊」比較，贏不了它就等於沒有預測能力。"""
    guess = int(train_y.mean() > 0.5)
    correct, baseline = (chance >= 0.5) == test_y, test_y == guess
    difference = correct.astype(float) - baseline
    days = len(test_y)
    return {
        "days": days,
        "accuracy": float(correct.mean()) if days else 0.0,
        "baseline": float(baseline.mean()) if days else 0.0,
        "margin": float(1.96 * difference.std() / np.sqrt(days)) if days else 0.0,   # 95% 誤差範圍
    }


def backtest(x, y, dates):
    """依時間先後切分：用驗證期間決定把握門檻，再用沒看過的測試期間評分。"""
    is_train = np.asarray(dates < VAL_START)
    is_test = np.asarray(dates >= TEST_START)
    is_val = ~is_train & ~is_test
    if min(is_train.sum(), is_val.sum(), is_test.sum()) < 30:
        raise SystemExit(f"資料太短，需要從 {VAL_START} 之前涵蓋到 {TEST_START} 之後")
    threshold = pick_threshold(y[is_val], fit_predict(x, y, is_train, is_val))
    known, test_y = y[~is_test], y[is_test]
    chance = fit_predict(x, y, ~is_test, is_test)
    result = {"all": score(known, test_y, chance), "threshold": threshold, "confident": None}
    if threshold is not None:
        chosen = np.abs(chance - 0.5) >= threshold
        result["confident"] = score(known, test_y[chosen], chance[chosen])
    return result


def describe(result):
    return (f"{result['accuracy']:.1%}（固定猜法 {result['baseline']:.1%}，"
            f"差距 {(result['accuracy'] - result['baseline']) * 100:+.1f} ±{result['margin'] * 100:.1f} 個百分點）")


def beats_baseline(result):
    return result["accuracy"] - result["baseline"] > result["margin"]


def report(code, data_dir=DATA_DIR, us=None):
    """回傳（要顯示的每一行、模型分數、回測結果）；還不能預測時分數是 None。"""
    data = read_prices(find_file(code, data_dir))
    target_day = next_weekday(data["date"].iloc[-1])
    last_session = target_day - US_BUSINESS_DAY   # 目標日開盤前，最後一個已收盤的美股交易日
    if us is None:
        us = load_us(last_session)
    x, y, dates, usable = make_samples(data, us, price_limit(code))
    known_x, known_y = x[:-1][usable], y[usable]
    result = backtest(known_x, known_y, dates[usable])
    everyday, confident = result["all"], result["confident"]

    lines = []
    say = lines.append
    say(f"{code} 回測（{TEST_START} 之後，{everyday['days']} 個交易日，訓練時沒看過）")
    say(f"  每天都預測：準確率 {describe(everyday)}")
    if confident is None:
        say(f"  有把握才預測：驗證期間找不到能穩定達到 {TARGET:.0%} 的條件")
    elif confident["days"] == 0:
        say("  有把握才預測：測試期間沒有符合條件的日子")
    else:
        say(f"  有把握才預測：準確率 {describe(confident)}，"
              f"共 {confident['days']} 天，占 {confident['days'] / everyday['days']:.0%}")

    say(f"資料到 {data['date'].iloc[-1]:%Y-%m-%d}，收盤 {data['close'].iloc[-1]:g} 元")
    if us.index[-1] < last_session:
        # 少了最近一晚，美股特徵會變成 0，模型會以為美股沒漲沒跌
        say(f"還不能預測 {target_day:%Y-%m-%d}：需要美股 {last_session:%Y-%m-%d} 的收盤，"
              f"目前只到 {us.index[-1]:%Y-%m-%d}，請等資料更新後再執行。")
        return lines, None, result
    chance = float(build_model().fit(known_x, known_y).predict_proba(x[-1:])[0, 1])
    sure = result["threshold"] is not None and abs(chance - 0.5) >= result["threshold"]
    say(f"預測 {target_day:%Y-%m-%d}：{'上漲' if chance >= 0.5 else '未上漲（下跌或平盤）'}，"
          f"{'屬於有把握的日子' if sure else '沒有把握'}（模型分數 {chance:.3f}，不是實際的上漲機率）")
    if target_day < pd.Timestamp.now("Asia/Taipei").tz_localize(None).normalize():
        say("注意：這一天已經過去了。要預測接下來的交易日，請先更新 data/Stocks Info 的 Excel。")
    if not beats_baseline(everyday):
        say("注意：每天都預測時沒有明顯贏過固定猜法，這檔股票的預測不能當作依據。")
    return lines, chance, result


def run(code, data_dir=DATA_DIR, us=None):
    lines, chance, result = report(code, data_dir, us)
    print("\n" + "\n".join(lines))
    return chance, result


def advanced_lines(code, data_dir=DATA_DIR):
    """四個進階模型（tranning/stock_models.py）的預測；還沒訓練過或缺套件時只說明原因，不影響其他結果。"""
    folder = str(BASE_DIR / "tranning")
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        import stock_models
        saved = stock_models.load_saved()
        if saved is None:
            return ["四個進階模型還沒訓練，執行 python tranning/stock_models.py --train 之後就會一起顯示。"]
        tables, us = stock_models.load_all([code], data_dir)
        return stock_models.report(code, saved, tables, us)[0]
    except (SystemExit, Exception) as error:
        return [f"四個進階模型這次無法預測：{error}"]


def main():
    import stocks_news   # 它也要用這支程式，放在這裡才不會互相等待
    sys.stdout.reconfigure(errors="replace")   # 新聞標題的表情符號在 Windows 主控台可能印不出來
    parser = argparse.ArgumentParser(description="預測下一個交易日會不會上漲（僅供學習，不是投資建議）")
    parser.add_argument("--stock", default="6116", help="股票代號，預設 6116；all 代表 data/Stocks Info 裡全部；沒有 Excel 的台股、日股（7203.T）、美股（AAPL）、基金、期貨（ES=F）也可以")
    parser.add_argument("--no-news", action="store_true", help="不要上網整理新聞")
    args = parser.parse_args()
    code = args.stock.strip()
    if code.upper().removesuffix(".TW") in stock_codes():
        code = code.upper().removesuffix(".TW")
    if not code.replace(".", "").replace("=", "").replace("^", "").replace("-", "").isalnum():
        parser.error("--stock 只能是股票代號，例如 6116")
    if code.lower() != "all" and code.upper() not in stock_codes():
        # 沒有 Excel 的股票、基金、期貨：用整個市場一起訓練的模型，價格從 Yahoo 抓
        sys.path.append(str(BASE_DIR / "tranning"))
        import market_models
        symbol = market_models.md.resolve(code)
        print("\n" + "\n".join(market_models.lines_for(symbol)))
        row = market_models.md.universe().get(symbol, {})
        if not args.no_news and row.get("市場") == "台股" and row["種類"] == "股票":
            short = symbol.split(".")[0]
            print("\n" + "\n".join(stocks_news.news_lines(short, {short: row["名稱"]})))
        print("\n" + market_models.NOTE)
        return
    if code.lower() != "all":
        run(code.upper())
        print("\n" + "\n".join(advanced_lines(code.upper())))
        if not args.no_news:
            print("\n" + "\n".join(stocks_news.news_lines(code.upper(), stocks_news.known_stocks())))
    else:
        names = {} if args.no_news else stocks_news.known_stocks()
        for name in stock_codes():
            try:
                run(name)
                print("\n".join(advanced_lines(name)))
                if names:
                    print("\n".join(stocks_news.news_lines(name, names, brief=True)))
            except (SystemExit, Exception) as error:   # 某一檔太短或損壞，不影響其他檔
                print(f"\n{name}：{error}")
        if names:
            print("\n" + stocks_news.PROOF)
    print("\n模型主要學到的是「前一晚美股漲，台股就容易漲」。僅供學習，不是投資建議。猜對收盤漲跌，不等於開盤買進會賺錢。")


if __name__ == "__main__":
    main()
