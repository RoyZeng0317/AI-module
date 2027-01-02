"""四個進階模型預測股票下一個交易日會不會上漲：Logistic Regression、XGBoost、LSTM、GRU，再合成一個答案。

需要的套件：pip install scikit-learn pandas openpyxl torch xgboost
    python tranning/stock_models.py --train            # 驗證、測試、訓練並存檔；中斷後重跑同一行會接續
    python tranning/stock_models.py --stock 2330       # 用存好的模型預測；all 代表全部股票

全部從零訓練，沒有用別人訓練好的權重。只用台股 9 點開盤前就知道的資料：自己以前的價量、前一晚已收盤的美股，
以及台北時間 8 點開盤的日本、韓國股市的開盤價。早上 8:25 到 9:00 之間執行最準；更早執行時不用日韓的資料。
參數只用 2019–2024 年挑選。預測的是「和前一天收盤價相比」，猜對不等於開盤買進會賺。僅供學習，不是投資建議。
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
sys.path.append(str(Path(__file__).resolve().parent))
import local_time
import stocks_predict as base

# 比 lib/stocks_predict.py 多的美股資料：台灣 ETF、費城半導體、那斯達克、恐慌指數、高收益債
EXTRA = ["EWT", "^SOX", "QQQ", "^VIX", "HYG"]
SYMBOLS = base.US_SYMBOLS + EXTRA
# 日本、韓國股市在台北時間 8 點開盤，比台股早一小時：日經、韓國綜合、三星、海力士、東京威力
ASIA = {"^N225": "Asia/Tokyo", "^KS11": "Asia/Seoul", "005930.KS": "Asia/Seoul", "000660.KS": "Asia/Seoul", "8035.T": "Asia/Tokyo"}
MORNING = [f"早{s}" for s in ASIA]
RUNS = base.BASE_DIR / "lib" / "stocks_runs"
CACHE = RUNS / "us_market_plus.csv"
ASIA_CACHE = RUNS / "asia_open.csv"
MODELS = RUNS / "models"
STEPS = 20                       # LSTM、GRU 一次看幾個交易日
SEEDS = 4                        # LSTM、GRU 各練幾次取平均，減少運氣成分
FOLDS = [("2019-01-01", "2021-01-01"), ("2021-01-01", "2023-01-01"), ("2023-01-01", "2025-01-01")]
THREADS = max(1, (os.cpu_count() or 4) // 4)


# ---------- 資料 ----------

def download(path=CACHE):
    now, start, prices = int(time.time()), int(pd.Timestamp("2008-06-01").timestamp()), {}
    for symbol in SYMBOLS:
        address = f"{base.YAHOO}{urllib.parse.quote(symbol)}?period1={start}&period2={now}&interval=1d"
        request = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=20) as reply:
            series = base.parse_yahoo(reply.read(), now)
        prices[symbol] = series[~series.index.duplicated(keep="last")]
    table = pd.DataFrame(prices)[SYMBOLS].sort_index()
    table = table[table["SPY"].notna()]            # 恐慌指數在美股休市日也有資料，以美股交易日為準
    table = table.loc[:table.dropna().index[-1]]   # 最後幾天如果有還沒更新的，整天不要
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    table.ffill().dropna().to_csv(temporary)
    os.replace(temporary, path)


def load_us(needed=None, path=CACHE):
    def read():
        try:
            table = pd.read_csv(path, index_col=0, parse_dates=True)
        except (OSError, ValueError):
            return None
        return table if list(table.columns) == SYMBOLS and isinstance(table.index, pd.DatetimeIndex) and len(table) and not table.isna().any().any() else None

    table = read()
    if table is None or (needed is not None and table.index[-1] < needed):
        try:
            download(path)
        except Exception as error:   # 連不上時，有舊資料就先用舊的
            if table is None:
                raise SystemExit(f"無法從 Yahoo Finance 下載美股資料（{type(error).__name__}: {error}）")
            print(f"下載失敗，先用舊資料（{type(error).__name__}）")
        table = read()
    return table


def fetch_asia(symbol, zone):
    address = f"{base.YAHOO}{urllib.parse.quote(symbol)}?period1={int(pd.Timestamp('2008-06-01').timestamp())}&period2={int(time.time())}&interval=1d"
    request = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as reply:
        chart = json.loads(reply.read())["chart"]["result"][0]
    quote = chart["indicators"]["quote"][0]
    days = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert(zone).strftime("%Y-%m-%d")
    table = pd.DataFrame({f"{symbol}開": quote["open"], f"{symbol}收": quote["close"]}, index=days, dtype=float)
    return table[~table.index.duplicated(keep="last")]


def load_asia(target=None, path=ASIA_CACHE):
    """日韓的開盤與收盤價。target 是要預測的日子，還沒有那天的開盤價就重新下載；連不上時回傳舊的或 None。"""
    def read():
        try:
            return pd.read_csv(path, index_col=0, parse_dates=True)
        except (OSError, ValueError):
            return None

    table = read()
    wanted = [f"{s}{k}" for s in ASIA for k in "開收"]
    good = table is not None and list(table.columns) == wanted and isinstance(table.index, pd.DatetimeIndex) and len(table)
    if not good or target is None or target not in table.index or table.loc[target].filter(like="開").isna().any():
        try:
            fresh = pd.concat([fetch_asia(s, zone) for s, zone in ASIA.items()], axis=1).sort_index()
            path.parent.mkdir(parents=True, exist_ok=True)
            fresh.to_csv(path.with_suffix(".tmp"))
            os.replace(path.with_suffix(".tmp"), path)
            table = read()
        except Exception as error:
            print(f"日韓股市資料下載失敗，改用不含日韓的模型（{type(error).__name__}）")
            table = table if good else None
    return table


def late_korea(days):
    """韓國每年第一個交易日和大學入學考試日延後到台北 9 點開盤，那時台股也開盤了，不能用。"""
    exam = (days.month == 11) & (days.dayofweek == 3) & (days.day >= 7) & (days.day <= 23)
    return exam | (days == "2020-12-03") | ((days.month == 1) & (days.day <= 4))


def morning_moves(asia, before, days):
    """日韓今天的開盤價，和「上一個台股交易日」它們的收盤價相比。那天休市就是空白。"""
    moves = {}
    for symbol in ASIA:
        opened = np.log(asia[f"{symbol}開"].reindex(days).to_numpy())
        closed = np.log(asia[f"{symbol}收"].dropna().reindex(before, method="ffill").to_numpy())
        move = pd.Series(opened - closed)
        move = move.mask(move.abs() > 0.25)          # 分割或錯誤的報價
        if symbol.endswith(".KS") or symbol == "^KS11":
            move = move.mask(late_korea(days))
        moves[f"早{symbol}"] = move.to_numpy()
    return moves


def clean_change(data, limit):
    change = data["close"].pct_change().fillna(0)
    event = change.abs() > limit
    return change.mask(event, 0), event


def make_table(code, data, us, market, tsmc, asia=None, target=None):
    """每一列是一個交易日收盤後、下一個交易日開盤前知道的事；最後一列還沒有答案。

    market、tsmc 是 0050 和 2330 的資料，用來比較個股和大盤、台積電和它在美國的股價。
    """
    change, event = clean_change(data, base.price_limit(code))
    price, value = (1 + change).cumprod(), data["value"]
    gain, loss = change.clip(lower=0).rolling(14).mean(), (-change.clip(upper=0)).rolling(14).mean()
    mean20, spread20 = price.rolling(20).mean(), price.rolling(20).std()
    macd = price.ewm(span=12).mean() - price.ewm(span=26).mean()
    x = pd.DataFrame({
        "漲跌": change, "前1天": change.shift(1), "前2天": change.shift(2),
        "5日報酬": price.pct_change(5), "20日報酬": price.pct_change(20),
        "收盤／5日均": price / price.rolling(5).mean() - 1, "收盤／20日均": price / mean20 - 1,
        "收盤／60日均": price / price.rolling(60).mean() - 1,
        "收盤／當日均價": data["close"] / (value / data["volume"]) - 1,
        "成交值比": np.log(value / value.rolling(20).mean()),
        "20日波動": change.rolling(20).std(), "波動變化": change.rolling(5).std() / change.rolling(20).std() - 1,
        "RSI": gain / (gain + loss) - 0.5, "布林位置": (price - mean20) / (2 * spread20),
        "MACD柱": (macd - macd.ewm(span=9).mean()) / price,
    })
    dates = pd.DatetimeIndex(data["date"])
    days = pd.DatetimeIndex([*dates, target if target is not None else base.next_weekday(dates[-1])])
    latest = us.index.searchsorted(days, side="left") - 1   # 美股日期一定早於台股日期，否則就是偷看
    if latest[0] < 25:
        raise SystemExit("美股資料開始的日期太晚，涵蓋不到這檔股票")
    logs = np.log(us)
    now, before = logs.to_numpy()[latest[1:]], logs.to_numpy()[latest[:-1]]
    for i, name in enumerate(us.columns):
        x[f"夜{name}"] = now[:, i] - before[:, i]
    for name in ("SPY", "^SOX", "EWT", "TSM"):
        series = logs[name].to_numpy()
        x[f"5日{name}"] = series[latest[1:]] - series[latest[1:] - 5]
    vix = us["^VIX"].to_numpy()
    x["VIX"] = np.log(vix[latest[1:]] / 20)
    x["休市天數"] = np.log((days[1:] - days[:-1]).days.to_numpy())

    # 大盤與台積電：日期對不上時用前一筆，不會用到之後的
    def other(table, code):
        moved, _ = clean_change(table, base.price_limit(code))
        series = pd.Series((1 + moved).cumprod().to_numpy(), index=pd.DatetimeIndex(table["date"]))
        return series.reindex(dates, method="ffill")

    zero50, chip = other(market, "0050"), other(tsmc, "2330")
    x["大盤漲跌"] = zero50.pct_change().fillna(0).to_numpy()
    x["比大盤強"] = x["5日報酬"].to_numpy() - zero50.pct_change(5).to_numpy()
    # 美國掛牌和台灣股價的差距，偏離平常時容易往回補
    for name, local in (("TSM", chip), ("EWT", zero50)):
        gap = pd.Series(logs[name].to_numpy()[latest[1:]] - np.log(local.to_numpy()))
        x[f"{name}價差"] = (gap - gap.rolling(20).mean()).to_numpy()
    moves = morning_moves(asia, dates, days[1:]) if asia is not None else {}
    has_morning = np.isfinite(moves["早^KS11"]) if moves else np.zeros(len(dates), dtype=bool)   # 日韓的幫助大多來自韓國
    for name in MORNING:   # 日韓休市的日子當作沒有變化
        x[name] = np.nan_to_num(moves[name]) if moves else 0.0
    following = change.shift(-1)
    target_day = days[1:]
    covered = np.asarray(target_day <= us.index[-1] + base.US_BUSINESS_DAY)
    usable = covered & ~event.shift(-1, fill_value=False).to_numpy() & following.notna().to_numpy() & x.notna().all(axis=1).to_numpy()
    return {"code": code, "x": x, "move": following.to_numpy(), "y": (following > 0).to_numpy(int),
            "day": target_day, "usable": usable, "morning": has_morning}


def load_all(codes=None, data_dir=base.DATA_DIR, us=None, asia=None, target=None):
    prices = {c: base.read_prices(base.find_file(c, data_dir)) for c in {*(codes or base.stock_codes(data_dir)), "0050", "2330"}}
    prices = {c: p for c, p in prices.items() if len(p) > 1000}   # 太短的沒辦法訓練
    last = max(p["date"].iloc[-1] for p in prices.values())
    if target is not None and target <= last:
        raise SystemExit(f"要預測的日子必須晚於資料的最後一天（{last:%Y-%m-%d}）")
    if target is not None and (target - last).days > 14:   # 春節最長也不到兩週，再久就是 Excel 沒更新
        raise SystemExit(f"資料只到 {last:%Y-%m-%d}，離 {target:%Y-%m-%d} 太久，請先更新 data/Stocks Info 的 Excel")
    needed = target if target is not None else base.next_weekday(last)
    if us is None:
        us, asia = load_us(needed - base.US_BUSINESS_DAY), load_asia(needed)
    return {c: make_table(c, p, us, prices["0050"], prices["2330"], asia, target) for c, p in sorted(prices.items())}, us


# ---------- Logistic Regression、XGBoost（每檔股票各練一個） ----------

def rows(table, start=None, end=None):
    keep = table["usable"].copy()
    if start is not None:
        keep &= np.asarray(table["day"] >= start)
    if end is not None:
        keep &= np.asarray(table["day"] < end)
    return np.flatnonzero(keep)


def columns(table, morning):
    return [c for c in table["x"].columns if morning or c not in MORNING]


class Logistic:
    """彈性網路（L1＋L2）懲罰的邏輯迴歸：把 45 個以上互相重疊的特徵壓低、不重要的歸零；極端值先截掉。"""

    def fit(self, x, y):
        import inspect

        from sklearn.linear_model import LogisticRegression
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        options = {"l1_ratio": 0.5, "solver": "saga", "max_iter": 400, "tol": 1e-3, "random_state": 0}
        known = inspect.signature(LogisticRegression).parameters
        options.update({"alpha": 1 / 0.03} if "alpha" in known else {"C": 0.03})   # 新版 scikit-learn 改了名稱
        import sklearn
        if tuple(int(n) for n in sklearn.__version__.split(".")[:2]) < (1, 8):
            options["penalty"] = "elasticnet"
        self.model = LogisticRegression(**options).fit(self.scale(x), y)
        return self

    def scale(self, x):
        return np.clip((x - self.mean) / self.std, -4, 4)

    def predict(self, x):
        return self.model.predict_proba(self.scale(x))[:, 1]


# 這些美股、日韓股漲，台股只會更容易漲：把常識寫進 XGBoost，避免它從雜訊學到相反的規則
SAME_WAY = ["夜EWT", "夜^SOX", "夜SPY", "夜QQQ", "夜TSM", "夜NVDA", "夜AMAT", "夜LRCX", "夜MU", *MORNING]


def fit_xgboost(x, y, day, names, code):
    from xgboost import XGBClassifier
    way = -1 if code.upper().endswith("R") else 1
    age = (day[-1] - day).days.to_numpy() / 365.25
    return XGBClassifier(n_estimators=300, learning_rate=0.02, max_depth=3, min_child_weight=20, subsample=0.6,
                         colsample_bytree=0.4, reg_lambda=10, tree_method="hist", n_jobs=THREADS, random_state=0,
                         monotone_constraints=tuple(way if n in SAME_WAY else 0 for n in names),
                         ).fit(x, y, sample_weight=0.5 ** (age / 5))   # 五年前的資料重要性減半


def fit_tabular(kind, table, end, morning):
    names, keep = columns(table, morning), rows(table, end=end)
    x, y = table["x"][names].to_numpy()[keep], table["y"][keep]
    if kind == "Logistic Regression":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Logistic().fit(x, y)
    return fit_xgboost(x, y, table["day"][keep], names, table["code"])


def predict_tabular(kind, model, table, keep, morning):
    x = table["x"][columns(table, morning)].to_numpy()[keep]
    return model.predict(x) if kind == "Logistic Regression" else model.predict_proba(x)[:, 1]


# ---------- LSTM、GRU（所有股票一起練，資料多好幾倍） ----------

SEQUENCE = ["漲跌", "成交值比", "收盤／當日均價", "20日波動", "RSI", "布林位置", "大盤漲跌", "夜SPY", "夜^SOX", "夜EWT",
            "夜TSM", "夜QQQ", "夜^VIX", "夜MU", "夜NVDA", "VIX"]
# 反向 ETF 的漲跌和大盤相反，先把方向轉成一致，才能和其他股票一起學
FLIP = ["漲跌", "前1天", "前2天", "5日報酬", "20日報酬", "收盤／5日均", "收盤／20日均", "收盤／60日均", "收盤／當日均價",
        "RSI", "布林位置", "MACD柱", "比大盤強"]


def build_net(kind, sequence, width, stocks, hidden=32, drop=0.4):
    import torch
    from torch import nn

    class Net(nn.Module):
        """雙層結構：循環網路＋注意力看最近 20 天的走勢，另一條直線路徑讓每檔股票有自己的權重。

        同時學兩件事：會不會漲、漲跌多少。後者只在訓練時用，幫助網路分辨大漲和小漲。
        """

        def __init__(self):
            super().__init__()
            self.stock = nn.Embedding(stocks, 4)
            self.enter = nn.Sequential(nn.Linear(sequence + 4, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop / 2))
            self.recurrent = getattr(nn, kind)(hidden, hidden, batch_first=True)
            self.attention = nn.Linear(hidden, 1)
            self.today = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
            self.head = nn.Sequential(nn.LayerNorm(3 * hidden), nn.Dropout(drop), nn.Linear(3 * hidden, hidden), nn.GELU(),
                                      nn.Dropout(drop), nn.Linear(hidden, 2))
            self.line = nn.Embedding(stocks, width + 1)
            nn.init.zeros_(self.line.weight)

        def forward(self, past, x, code):
            stock = self.stock(code)[:, None].expand(-1, past.shape[1], -1)
            steps, _ = self.recurrent(self.enter(torch.cat([past, stock], -1)))
            focus = (steps * torch.softmax(self.attention(steps), 1)).sum(1)
            up, size = self.head(torch.cat([steps[:, -1], focus, self.today(x)], -1)).unbind(1)
            line = self.line(code)
            return up + (line[:, :-1] * x).sum(1) + line[:, -1], size

    return Net()


def direction(code):
    return -1 if code.upper().endswith("R") else 1


def oriented(table):
    x = table["x"].copy()
    x[FLIP] *= direction(table["code"])
    return x.to_numpy()


def net_inputs(tables, scale, codes, picked, morning=True):
    """picked 是 {代號: 要用的列}；回傳序列、當天特徵、股票編號。"""
    parts = []
    for code, keep in picked.items():
        mean, std = scale[code][:2]
        z = np.nan_to_num(np.clip((oriented(tables[code]) - mean) / std, -4, 4)).astype("f4")
        names = list(tables[code]["x"].columns)
        if not morning:
            z[:, [names.index(m) for m in MORNING]] = 0
        watch = [names.index(s) for s in SEQUENCE]
        past = np.stack([z[keep - STEPS + 1 + k][:, watch] for k in range(STEPS)], 1)
        parts.append((past, z[keep], np.full(len(keep), codes.index(code))))
    return [np.concatenate(p) for p in zip(*parts)]


def fit_net(kind, tables, end, seed, epochs=30, patience=5):
    """最後一年留著決定什麼時候停，其餘拿來訓練。"""
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    codes, cut = sorted(tables), (pd.Timestamp(end) - pd.DateOffset(years=1))
    scale = {}
    for code, table in tables.items():
        x, keep = oriented(table)[rows(table, end=cut)], rows(table, end=cut)
        scale[code] = (x.mean(0), x.std(0) + 1e-6, float(table["move"][keep].std()))

    def batch(start, stop):
        picked = {c: rows(t, start, stop) for c, t in tables.items()}
        picked = {c: k[k >= STEPS - 1] for c, k in picked.items()}
        past, x, who = net_inputs(tables, scale, codes, picked)
        move = np.concatenate([direction(c) * tables[c]["move"][k] / scale[c][2] for c, k in picked.items()])
        up = np.concatenate([tables[c]["y"][k] if direction(c) > 0 else 1 - tables[c]["y"][k] for c, k in picked.items()])
        return [torch.tensor(v) for v in (past, x, who, up.astype("f4"), np.clip(move, -3, 3).astype("f4"))]

    train, check = batch(None, cut), batch(cut, end)
    names = list(next(iter(tables.values()))["x"].columns)
    early = torch.ones(len(names))
    early[[names.index(m) for m in MORNING]] = 0
    net = build_net(kind, len(SEQUENCE), len(names), len(codes))
    others = [p for n, p in net.named_parameters() if not n.startswith("line")]
    groups = [{"params": others, "weight_decay": 1e-2}, {"params": net.line.parameters(), "weight_decay": 0.0}]
    optimizer, size = torch.optim.AdamW(groups, lr=1e-3), len(train[0])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=epochs * -(-size // 256), pct_start=0.2)
    best, state, waited = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for picked in torch.randperm(size).split(256):
            past, x, who, up, move = (v[picked] for v in train)
            # 有三成的樣本遮住日韓開盤，讓同一個模型在 8 點以前也能用
            x = torch.where(torch.rand(len(x), 1) < 0.3, x * early, x)
            guess, amount = net(past, x, who)
            loss = (F.binary_cross_entropy_with_logits(guess, up) + 0.3 * F.huber_loss(amount, move)
                    + 3e-3 * (net.line(who)[:, :-1] ** 2).sum(1).mean())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            error = float(F.binary_cross_entropy_with_logits(net(*check[:3])[0], check[3]))
        if error < best - 1e-5:
            best, state, waited = error, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    return {"kind": kind, "state": {k: v.numpy() for k, v in state.items()}, "scale": scale, "codes": codes, "width": len(names)}


def predict_net(saved, tables, picked, morning):
    import torch
    torch.set_num_threads(THREADS)
    net = build_net(saved["kind"], len(SEQUENCE), saved["width"], len(saved["codes"]))
    net.load_state_dict({k: torch.tensor(v) for k, v in saved["state"].items()})
    net.eval()
    chance = {}
    for code, keep in picked.items():
        inputs = net_inputs(tables, saved["scale"], saved["codes"], {code: keep}, morning)
        with torch.no_grad():
            up = torch.sigmoid(net(*map(torch.tensor, inputs))[0]).numpy()
        chance[code] = up if direction(code) > 0 else 1 - up
    return chance


# ---------- 訓練、評分、存檔 ----------

NAMES = ["Logistic Regression", "XGBoost", "LSTM", "GRU"]


def blend(chances):
    """四個模型的分數取平均（在 log-odds 上），不另外學權重，免得又多一層過度擬合。"""
    logits = [np.log(np.clip(c, 1e-3, 1 - 1e-3) / (1 - np.clip(c, 1e-3, 1 - 1e-3))) for c in chances]
    return 1 / (1 + np.exp(-np.mean(logits, axis=0)))


class Shelf:
    """每練好一個模型就存檔；電腦中途關機，重跑時從下一個接續。"""

    def __init__(self, folder, tables):
        source = "".join(f"{c}{len(t['x'])}{t['day'][-1]}{float(np.nansum(t['x'].to_numpy()[:-1])):.6f}{float(np.nansum(t['move'])):.6f}" for c, t in sorted(tables.items()))
        version = hashlib.sha1((source + Path(__file__).read_text(encoding="utf-8")).encode()).hexdigest()[:12]
        self.folder = Path(folder) / f"jobs-{version}"
        self.folder.mkdir(parents=True, exist_ok=True)

    def get(self, name, make):
        path = self.folder / f"{name.replace(' ', '')}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        result = make()
        path.with_suffix(".tmp").write_bytes(pickle.dumps(result))
        os.replace(path.with_suffix(".tmp"), path)
        return result


def fit_all(tables, end, shelf, seeds=SEEDS):
    """用 end 以前的資料訓練四個模型。"""
    ready = {"tabular": {}, "nets": {}}
    for kind in NAMES[:2]:
        for code, table in tables.items():
            for morning in (True, False):
                name = f"{end}-{kind}-{code}-{'morning' if morning else 'night'}"
                ready["tabular"][kind, code, morning] = shelf.get(name, lambda: fit_tabular(kind, table, end, morning))
    for kind in NAMES[2:]:
        ready["nets"][kind] = []
        for seed in range(seeds):
            started = time.time()
            ready["nets"][kind].append(shelf.get(f"{end}-{kind}-{seed}", lambda: fit_net(kind, tables, end, seed)))
            print(f"  {end} 以前的資料：{kind} 第 {seed + 1}／{seeds} 次，{time.time() - started:.0f} 秒", flush=True)
    return ready


def predict_all(ready, tables, picked, morning):
    """回傳 {代號: {模型名稱: 分數}}，含合成後的「綜合」。"""
    result = {code: {} for code in picked}
    for kind in NAMES[:2]:
        for code, keep in picked.items():
            result[code][kind] = predict_tabular(kind, ready["tabular"][kind, code, morning], tables[code], keep, morning)
    for kind in NAMES[2:]:
        each = [predict_net(saved, tables, picked, morning) for saved in ready["nets"][kind]]
        for code in picked:
            result[code][kind] = np.mean([e[code] for e in each], axis=0)
    for code in picked:
        result[code]["綜合"] = blend([result[code][k] for k in NAMES])
    return result


OLD = ["漲跌", "前1天", "前2天", "收盤／5日均", "收盤／20日均", "收盤／60日均", "收盤／當日均價", "成交值比", "20日波動",
       *[f"夜{s}" for s in base.US_SYMBOLS]]


def current_model(table, start, end):
    """lib/stocks_predict.py 現在用的 ExtraTrees 和它的特徵，拿來比較。"""
    x, known, asked = table["x"][OLD].to_numpy(), rows(table, end=start), rows(table, start, end)
    return base.build_model().fit(x[known], table["y"][known]).predict_proba(x[asked])[:, 1]


def evaluate(tables, start, end, shelf, seeds=SEEDS):
    """用 start 以前的資料訓練，預測 start 到 end；回傳每檔的答案與各模型分數。"""
    ready = fit_all(tables, start, shelf, seeds)
    picked = {c: rows(t, start, end) for c, t in tables.items()}
    morning, night = predict_all(ready, tables, picked, True), predict_all(ready, tables, picked, False)
    for code, keep in picked.items():   # 韓國休市或延後開盤的日子，實際預測用的是「8 點前」的模型，計分也要一樣
        early = tables[code]["morning"][keep]
        morning[code] = {k: np.where(early, v, night[code][k]) for k, v in morning[code].items()}
    result = {}
    for code, table in tables.items():
        chances = {**morning[code], "綜合（8 點前）": night[code]["綜合"], "現有模型": current_model(table, start, end)}
        result[code] = {"y": table["y"][picked[code]], "known": table["y"][rows(table, end=start)], "chance": chances}
    return result


def join(parts):
    return {c: {"y": np.concatenate([p[c]["y"] for p in parts]), "known": parts[0][c]["known"],
                "chance": {k: np.concatenate([p[c]["chance"][k] for p in parts]) for k in parts[0][c]["chance"]}} for c in parts[0]}


def summary(result):
    names = list(next(iter(result.values()))["chance"])
    table = pd.DataFrame({c: {k: ((v >= 0.5) == r["y"]).mean() for k, v in r["chance"].items()} for c, r in result.items()}).loc[names]
    table["平均"] = table.mean(axis=1)
    return table


def train(tables, folder=MODELS, seeds=SEEDS, test=True):
    shelf = Shelf(folder, tables)
    print("一、驗證（2019–2024，分三段，每段只用之前的資料訓練）")
    checked = join([evaluate(tables, a, b, shelf, seeds) for a, b in FOLDS])
    print((summary(checked) * 100).round(1).to_string())
    scores = {}
    if test:
        print(f"二、測試（{base.TEST_START} 之後，用之前的資料訓練）")
        tested = evaluate(tables, base.TEST_START, None, shelf, seeds)
        print((summary(tested) * 100).round(1).to_string())
    for code, r in checked.items():
        scores[code] = {}
        for key in ("綜合", "綜合（8 點前）"):
            threshold = base.pick_threshold(r["y"], r["chance"][key])
            scores[code][key] = {"threshold": threshold}
            if test:
                t = tested[code]
                sure = np.abs(t["chance"][key] - 0.5) >= (threshold if threshold is not None else 1)
                scores[code][key] |= {"all": base.score(t["known"], t["y"], t["chance"][key]),
                                      "sure": base.score(t["known"], t["y"][sure], t["chance"][key][sure]) if sure.any() else None}
    print("三、訓練正式的模型（LSTM、GRU 留最後一年決定什麼時候停）")
    last = max(t["day"][rows(t)[-1]] for t in tables.values()) + pd.Timedelta(days=1)
    end = f"{last:%Y-%m-%d}"
    ready = fit_all(tables, end, shelf, seeds)
    from stock_daily import thresholds   # stock_daily 也會匯入這個檔案，所以用到時才匯入
    saved = {"models": ready, "scores": scores, "columns": list(next(iter(tables.values()))["x"].columns), "end": end,
             "limits": thresholds(checked)}   # 每日紀錄用的九成門檻
    path = Path(folder) / "stock_models.pkl"
    path.with_suffix(".tmp").write_bytes(pickle.dumps(saved))
    os.replace(path.with_suffix(".tmp"), path)
    print(f"完成，存到 {path}")
    return saved, checked, tested if test else None


def load_saved(folder=MODELS):
    path = Path(folder) / "stock_models.pkl"
    return pickle.loads(path.read_bytes()) if path.exists() else None   # 只讀自己訓練時存的檔案


def report(code, saved, tables, us):
    """回傳要顯示的每一行，以及綜合分數（還不能預測時是 None）。"""
    table = tables.get(code)
    if table is None or ("XGBoost", code, True) not in saved["models"]["tabular"]:
        return [f"{code} 還沒有訓練過，請先執行 python tranning/stock_models.py --train"], None
    day, needed = table["day"][-1], table["day"][-1] - base.US_BUSINESS_DAY
    if us.index[-1] < needed:
        return [f"{code} 還不能預測 {day:%Y-%m-%d}：需要美股 {needed:%Y-%m-%d} 的收盤，目前只到 {us.index[-1]:%Y-%m-%d}。"], None
    last = np.array([len(table["x"]) - 1])
    if table["x"].iloc[-1].isna().any():
        return [f"{code} 最近的資料不完整，無法預測"], None
    morning = bool(table["morning"][-1])
    chance = {k: float(v[0]) for k, v in predict_all(saved["models"], tables, {code: last}, morning)[code].items()}
    key = "綜合" if morning else "綜合（8 點前）"
    score, up = saved["scores"][code][key], chance["綜合"] >= 0.5
    sure = score["threshold"] is not None and abs(chance["綜合"] - 0.5) >= score["threshold"]
    lines = [f"{code} 四個進階模型預測 {day:%Y-%m-%d}：{'上漲' if up else '未上漲（下跌或平盤）'}，"
             f"{'屬於有把握的日子' if sure else '沒有把握'}（綜合分數 {chance['綜合']:.3f}，不是實際的上漲機率）",
             "  " + "、".join(f"{k} {chance[k]:.3f}" for k in NAMES)]
    if not morning:
        lines.append("  沒有用到日韓開盤價。交易日早上 8:25 到 9:00 之間再執行一次會比較準。")
    if "all" in score:
        lines.append(f"  2025 年之後的測試：每天都預測，準確率 {base.describe(score['all'])}")
        if score["sure"]:
            lines.append(f"  有把握才預測，準確率 {base.describe(score['sure'])}，占 {score['sure']['days'] / score['all']['days']:.0%} 的日子")
        if not base.beats_baseline(score["all"]):
            lines.append("  注意：沒有明顯贏過固定猜法，這檔股票的預測不能當作依據。")
    if day < local_time.today():
        lines.append("  注意：這一天已經過去了，請先更新 data/Stocks Info 的 Excel。"
                     "如果 Excel 已是最新，只是中間台股休市，請加上 --day 指定下一個交易日，例如 --day 2027-01-04。")
    if (day - pd.Timestamp(saved["end"])).days > 60:
        lines.append("  注意：模型超過兩個月沒有重新訓練，建議再執行一次 --train。")
    return lines, chance["綜合"]


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="四個進階模型預測下一個交易日會不會上漲（僅供學習，不是投資建議）")
    parser.add_argument("--train", action="store_true", help="驗證、測試、訓練並存檔")
    parser.add_argument("--stock", help="股票代號；all 代表全部")
    parser.add_argument("--data-dir", type=Path, default=base.DATA_DIR)
    parser.add_argument("--day", type=pd.Timestamp, help="要預測的交易日；連假後第一天要自己指定，例如 2027-01-04")
    args = parser.parse_args()
    if not args.train and not args.stock:
        parser.error("請加上 --train 或 --stock 代號")
    tables, us = load_all(data_dir=args.data_dir, target=args.day)
    if args.train and not any(t["x"][MORNING].to_numpy().any() for t in tables.values()):
        raise SystemExit("沒有日韓股市的資料，請檢查網路後再訓練")
    saved = train(tables)[0] if args.train else load_saved()
    if saved is None:
        raise SystemExit("還沒有訓練過，請先執行 python tranning/stock_models.py --train")
    if saved["columns"] != list(next(iter(tables.values()))["x"].columns):
        raise SystemExit("程式更新後特徵不同了，請重新執行 --train")
    if args.stock:
        for code in tables if args.stock.lower() == "all" else [args.stock.upper()]:
            print("\n".join(report(code, saved, tables, us)[0]))
        print("僅供學習，不是投資建議。猜對收盤漲跌，不等於開盤買進會賺錢。")


if __name__ == "__main__":
    import stock_models   # 用模組名稱執行，存下來的模型才能被其他程式讀取
    stock_models.main()
