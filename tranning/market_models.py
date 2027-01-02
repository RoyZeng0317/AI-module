"""全台股、日股、美股、基金與期貨：預測下一個交易日會不會上漲。

需要的套件：pip install scikit-learn pandas xgboost
    python tranning/market_models.py --stock 2603            # 任何一檔台股（上市、上櫃、ETF）
    python tranning/market_models.py --stock 台指期 7203.T AAPL VFIAX ES=F     # 期貨、日股、美股、基金可以一起問
    python tranning/market_models.py --scan 台股              # 整個市場掃一遍（台股約 3 分鐘，日股約 5 分鐘）
    python tranning/market_models.py --list 半導體             # 查代號
    python tranning/market_models.py --train                 # 重新下載並訓練全部市場，可中斷後接續

每個市場一個從零訓練的模型（XGBoost＋Logistic Regression 平均），由該市場全部股票一起教，所以沒看過的股票也能預測。
模型附在 tranning/market_runs/，不用自己訓練。成績用訓練時沒看過的 2025 年之後計算，並和「固定猜法」比較。
預測的是「和前一天收盤價相比」，外部市場的影響多半在開盤那一刻就反映了，猜對不等於開盤買進會賺。僅供學習，不是投資建議。
"""
import argparse
import csv
import json
import os
import pickle
import re
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_time
import market_data as md

RUNS = Path(__file__).resolve().parent / "market_runs"
FOLDS = [("2021-01-01", "2023-01-01"), ("2023-01-01", "2025-01-01")]    # 挑做法、挑門檻用
TEST_START = "2025-01-01"
MAX_ROWS = 2_000_000             # 每次訓練最多抽幾列，避免記憶體不夠
GOAL = 0.75                      # 「有把握」：驗證期間扣掉誤差後，準確率仍有 75%
MIN_DAYS = 30
THREADS = max(1, (os.cpu_count() or 4) // 4)


# ---------- 模型 ----------

class Logistic:
    """邏輯迴歸，參數存成純數字，不用 pickle。空白當作平均值。"""

    def __init__(self, mean=None, std=None, weight=None, bias=0.0):
        self.mean, self.std, self.weight, self.bias = mean, std, weight, bias

    def scale(self, x):
        return np.nan_to_num(np.clip((x - self.mean) / self.std, -4, 4))

    def fit(self, x, y):
        from sklearn.linear_model import LogisticRegression
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # 整欄空白（例如期貨沒有成交量）；新版 scikit-learn 把 C 改名
            self.mean, self.std = np.nan_to_num(np.nanmean(x, 0)), np.nan_to_num(np.nanstd(x, 0)) + 1e-6
            model = LogisticRegression(C=0.01, max_iter=200).fit(self.scale(x), y)
        self.weight, self.bias = model.coef_[0], float(model.intercept_[0])
        return self

    def predict(self, x):
        return self.scale(x) @ self.weight + self.bias


def fit_xgb(x, y, threads):
    import xgboost
    data = xgboost.QuantileDMatrix(x, y, nthread=threads)
    options = {"objective": "binary:logistic", "max_depth": 6, "eta": 0.05, "min_child_weight": 200, "subsample": 0.6,
               "colsample_bytree": 0.5, "lambda": 10, "tree_method": "hist", "nthread": threads, "seed": 0}
    return xgboost.train(options, data, num_boost_round=300)


def morning_columns(market, columns):
    """當天早上才有的欄位（日韓、歐洲的開盤價，台指期夜盤）。"""
    names = [n for one in [*(f"早{s}" for s in md.MARKETS[market]["open"]), "夜盤"] for n in (f"外{one}", f"跟{one}")]
    return [i for i, c in enumerate(columns) if c in names]


def fit(x, y, threads=THREADS, morning=(), seed=0):
    """morning 的欄位有兩成的列會遮住，這樣太早執行、還沒有開盤價時也能預測。"""
    if len(x) > MAX_ROWS:
        keep = np.sort(np.random.default_rng(seed).choice(len(x), MAX_ROWS, replace=False))
        x, y = x[keep], y[keep]
    if len(morning):
        hide = np.random.default_rng(seed + 2).random(len(x)) < 0.2
        x = x.copy()
        x[np.ix_(hide, morning)] = np.nan
    few = np.sort(np.random.default_rng(seed + 1).choice(len(x), min(len(x), 400_000), replace=False))
    return {"xgb": fit_xgb(x, y, threads), "line": Logistic().fit(x[few], y[few])}


def predict(model, x, threads=THREADS):
    """兩個模型的 log-odds 取平均。"""
    model["xgb"].set_param({"nthread": threads})
    logit = (model["xgb"].inplace_predict(x, predict_type="margin") + model["line"].predict(x)) / 2
    return 1 / (1 + np.exp(-logit))


# ---------- 評分 ----------

def day_margin(difference, day):
    """95% 誤差。同一天的股票會一起漲跌，不能當成各自獨立，所以以「天」為單位計算。"""
    if not len(difference):
        return 0.0
    _, which = np.unique(day, return_inverse=True)
    totals = np.bincount(which, difference - difference.mean())
    return float(1.96 * np.sqrt((totals ** 2).sum()) / len(difference))


def grade(up, guess, usual, day):
    """準確率、固定猜法（永遠猜這檔股票過去比較常見的那邊）、差距與誤差。"""
    right, fixed = guess == up, usual == up
    return {"n": int(len(up)), "days": int(len(np.unique(day))), "accuracy": float(right.mean()), "baseline": float(fixed.mean()),
            "margin": day_margin(right.astype(float) - fixed, day)} if len(up) else None


def pick_threshold(up, chance, usual, day):
    """驗證期間找最寬鬆的門檻：扣掉誤差後準確率仍有 GOAL，而且明顯贏過固定猜法；找不到回傳 None。

    只看準確率不夠：幾乎不動的特別股、REIT 永遠猜「沒有上漲」就有七八成，那不是有把握。
    """
    sure, right = np.abs(chance - 0.5), (chance >= 0.5) == up
    for share in (1, .8, .6, .5, .4, .3, .2, .15, .1, .07, .05, .03, .02, .01):
        threshold = float(np.quantile(sure, 1 - share))
        chosen = sure >= threshold
        s = grade(up[chosen], chance[chosen] >= 0.5, usual[chosen], day[chosen])
        if (s["days"] >= MIN_DAYS and s["accuracy"] - day_margin(right[chosen].astype(float), day[chosen]) >= GOAL
                and s["accuracy"] - s["baseline"] > s["margin"]):
            return threshold
    return None


# ---------- 訓練 ----------

def stack(tables):
    """把很多檔股票接成一張大表。who 是股票編號。"""
    keep = [np.flatnonzero(t["usable"]) for t in tables]
    return {"x": np.concatenate([t["x"].to_numpy("f4")[k] for t, k in zip(tables, keep)]),
            "y": np.concatenate([t["y"][k] for t, k in zip(tables, keep)]),
            "day": np.concatenate([t["day"].to_numpy("datetime64[D]")[k] for t, k in zip(tables, keep)]),
            "who": np.repeat(np.arange(len(tables)), [len(k) for k in keep])}


def usual_side(pool, start, count):
    """每檔股票在 start 以前比較常見的那邊；沒有以前的資料就用整個市場的。"""
    past = pool["day"] < np.datetime64(start)
    ups, total = np.bincount(pool["who"][past], pool["y"][past], count), np.bincount(pool["who"][past], minlength=count)
    overall = pool["y"][past].mean() if past.any() else 0.5
    return np.where(total >= 60, ups / np.maximum(total, 1), overall) > 0.5


def forward(pool, start, end, threads, count, morning=()):
    """只用 start 以前的資料訓練，預測 start 到 end。"""
    past = pool["day"] < np.datetime64(start)
    asked = (pool["day"] >= np.datetime64(start)) & (pool["day"] < np.datetime64(end) if end else True)
    model = fit(pool["x"][past], pool["y"][past], threads, morning)
    who = pool["who"][asked]
    early = pool["x"][asked]
    chance = predict(model, early, threads)
    early[:, list(morning)] = np.nan
    return {"up": pool["y"][asked], "chance": chance, "early": predict(model, early, threads) if len(morning) else chance, "day": pool["day"][asked], "who": who,
            "usual": usual_side(pool, start, count)[who]}


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def pick(result, keep):
    return {k: v[keep] for k, v in result.items()}


def grade_result(result, threshold):
    whole = grade(result["up"], result["chance"] >= 0.5, result["usual"], result["day"])
    sure = pick(result, np.abs(result["chance"] - 0.5) >= threshold) if threshold is not None else None
    return {"all": whole, "sure": grade(sure["up"], sure["chance"] >= 0.5, sure["usual"], sure["day"]) if sure else None}


def show(name, scores):
    def line(s):
        return (f"{s['accuracy']:.1%}（固定猜法 {s['baseline']:.1%}，差距 {(s['accuracy'] - s['baseline']) * 100:+.1f} ±{s['margin'] * 100:.1f}，"
                f"{s['days']} 天、{s['n']:,} 次）")
    print(f"  {name}：{line(scores['all'])}")
    if scores["sure"]:
        print(f"    有把握：{line(scores['sure'])}，佔 {scores['sure']['n'] / scores['all']['n']:.1%}")


def train_market(market, tables, threads=THREADS, folder=RUNS, test=True):
    """tables 是 make_table 的結果；依時間往前驗證，再用全部資料訓練正式的模型。"""
    pool = stack(tables)
    morning = morning_columns(market, tables[0]["x"].columns)
    kinds = np.array([t["kind"] for t in tables])
    print(f"{market}：{len(tables)} 檔、{len(pool['y']):,} 筆，{pool['day'].min()} 到 {pool['day'].max()}", flush=True)
    checked = join([forward(pool, a, b, threads, len(tables), morning) for a, b in FOLDS])
    threshold = {k: pick_threshold(*(pick(checked, kinds[checked["who"]] == k)[n] for n in ("up", "chance", "usual", "day")))
                 for k in dict.fromkeys(kinds) if (kinds[checked["who"]] == k).any()}
    scores = {"驗證": {}, "測試": {}}
    results = {"驗證": checked} | ({"測試": forward(pool, TEST_START, None, threads, len(tables), morning)} if test else {})
    for period, result in results.items():
        print(f" {period}")
        for kind in dict.fromkeys(kinds):
            part = pick(result, kinds[result["who"]] == kind)
            if len(part["up"]):
                scores[period][kind] = grade_result(part, threshold.get(kind))
                show(kind, scores[period][kind])
                if morning:
                    scores[period][kind]["early"] = float(((part["early"] >= 0.5) == part["up"]).mean())
                    print(f"    太早執行、沒有當天早上的開盤價時：{scores[period][kind]['early']:.1%}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    final = fit(pool["x"], pool["y"], threads, morning)
    final["xgb"].save_model(folder / f"{market}.ubj")
    line = final["line"]
    write_json(folder / f"{market}.json", {
        "columns": list(tables[0]["x"].columns), "threshold": threshold, "scores": scores, "until": str(pool["day"].max()),
        "line": {"mean": line.mean.tolist(), "std": line.std.tolist(), "weight": line.weight.tolist(), "bias": line.bias}})
    if test:
        write_stock_scores(folder / f"{market}-每檔成績.csv", tables, results["測試"])
    return results


def write_json(path, content):
    path.with_suffix(".tmp").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    os.replace(path.with_suffix(".tmp"), path)


def write_stock_scores(path, tables, result):
    with open(path.with_suffix(".tmp"), "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["代號", "天數", "準確率", "固定猜法", "誤差"])
        order = np.argsort(result["who"], kind="stable")
        edges = np.searchsorted(result["who"][order], np.arange(len(tables) + 1))
        for i, table in enumerate(tables):
            part = pick(result, order[edges[i]:edges[i + 1]])
            if len(part["up"]) >= MIN_DAYS:
                s = grade(part["up"], part["chance"] >= 0.5, part["usual"], part["day"])
                writer.writerow([table["symbol"], s["n"], f"{s['accuracy']:.4f}", f"{s['baseline']:.4f}", f"{s['margin']:.4f}"])
    os.replace(path.with_suffix(".tmp"), path)


def build_tables(raw, signals):
    tables, bad = [], {}
    for symbol, (data, instrument) in raw.items():
        kind = md.kind_of(symbol, instrument)
        try:
            table = md.make_table(symbol, data, signals, kind)
        except md.NoData as error:
            bad[symbol] = str(error)
            continue
        table["kind"] = kind
        tables.append(table)
    return tables, bad


def train(markets, threads=THREADS, folder=RUNS):
    """每個市場下載完先存檔，中途關機後同一天重跑會接續。"""
    cache = Path(folder) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y%m%d")
    for market in markets:
        saved = cache / f"{market}-{today}.pkl"
        if saved.exists():
            signals, raw = pickle.loads(saved.read_bytes())      # 只讀自己剛剛存的檔案
        else:
            symbols = [s for s, r in md.universe().items() if r["市場"] == market]
            print(f"下載{market} {len(symbols)} 檔…", flush=True)
            signals = md.fetch_signals(market)
            raw, bad = md.fetch_many(symbols, progress=500)
            print(f"  成功 {len(raw)} 檔，沒有資料 {len(bad)} 檔")
            if len(raw) < 0.7 * len(symbols):
                raise SystemExit("太多檔下載失敗，可能是連線被限制，請晚點再試")
            raw = {s: (t.astype("f4"), k) for s, (t, k) in raw.items()}
            saved.with_suffix(".tmp").write_bytes(pickle.dumps((signals, raw)))
            os.replace(saved.with_suffix(".tmp"), saved)
        train_market(market, build_tables(raw, signals)[0], threads, folder)


# ---------- 預測 ----------

@lru_cache
def load(market, folder=RUNS):
    import xgboost
    path = Path(folder) / f"{market}.json"
    if not path.exists():
        raise md.NoData(f"還沒有{market}的模型，請先執行 python tranning/market_models.py --train {market}")
    info = json.loads(path.read_text(encoding="utf-8"))
    booster = xgboost.Booster()
    booster.load_model(Path(folder) / f"{market}.ubj")
    line = info["line"]
    info["model"] = {"xgb": booster, "line": Logistic(np.array(line["mean"]), np.array(line["std"]), np.array(line["weight"]), line["bias"])}
    scores = Path(folder) / f"{market}-每檔成績.csv"
    info["each"] = {}
    if scores.exists():
        with open(scores, encoding="utf-8-sig", newline="") as file:
            info["each"] = {r["代號"]: r for r in csv.DictReader(file)}
    return info


def recent_start():
    return f"{pd.Timestamp(local_time.today()) - pd.DateOffset(months=20):%Y-%m-%d}"     # 夠算一年的比例與均線


def ask(symbols, day=None, workers=6, progress=None, folder=RUNS, now=None):
    """回傳（預測清單, {代號: 原因}）。外部市場的資料每個市場只下載一次。"""
    done, bad, groups = [], {}, {}
    for symbol in dict.fromkeys(symbols):
        market = md.market_of(symbol)
        if market is None:
            bad[symbol] = "目前只支援台灣、日本、美國的市場"
        else:
            groups.setdefault(market, []).append(symbol)
    for market, members in groups.items():
        try:
            info = load(market, folder)
            signals = md.fetch_signals(market, recent_start())
        except (md.NoData, SystemExit) as error:
            bad |= {s: str(error) for s in members}
            continue
        raw, failed = md.fetch_many(members, recent_start(), workers, progress)
        bad |= failed
        for symbol, (data, instrument) in raw.items():
            kind = md.kind_of(symbol, instrument)
            try:
                if symbol not in md.universe() and instrument in ("INDEX", "CURRENCY", "CRYPTOCURRENCY"):
                    raise md.NoData("目前只支援台灣、日本、美國的股票、基金與期貨")
                if symbol in md.TAIFEX:                     # 加權指數有、期貨沒有的日子：漏了資料，均線和漲跌都會算錯
                    traded = signals["^TWII"]["close"].dropna().index
                    lost = traded[(traded > data.index[0]) & (traded < data.index[-1])].difference(data.index)
                    if len(lost):
                        raise md.NoData(f"缺少 {lost[0]:%Y-%m-%d} 的期貨資料，先不預測")
                table = md.make_table(symbol, data, signals, kind, day)
                if md.is_over(table["day"][-1], market, now):
                    raise md.NoData(f"資料只到 {table['last']:%Y-%m-%d}，{table['day'][-1]:%Y-%m-%d} 已經收盤；"
                                    + ("FinMind 連不上或還沒更新，請稍後再試" if symbol in md.TAIFEX else "可能停牌、下市，或 Yahoo 還沒更新"))
                if not table["ready"]:
                    raise md.NoData(f"還不能預測 {table['day'][-1]:%Y-%m-%d}：要等美股 {table['needed']:%Y-%m-%d} 收盤（台北時間隔天清晨 6 點後）")
                if len(table["x"]) < 65:
                    raise md.NoData(f"上市不久，只有 {len(table['x'])} 個交易日，至少需要 65 個")
            except md.NoData as error:
                bad[symbol] = str(error)
                continue
            x = table["x"][info["columns"]].to_numpy("f4")[-1:]
            chance = float(predict(info["model"], x)[0])
            limit = info["threshold"].get(kind)
            done.append({"symbol": symbol, "name": md.universe().get(symbol, {}).get("名稱", ""), "market": market, "kind": kind,
                         "day": table["day"][-1], "last": table["last"], "new": len(table["x"]) < md.WARMUP, "late": table["late"], "close": table["close"], "chance": chance,
                         "sure": limit is not None and abs(chance - 0.5) >= limit, "info": info, "score": info["each"].get(symbol)})
    return done, bad


def beats(score):
    return float(score["準確率"]) - float(score["固定猜法"]) > float(score["誤差"])


def useful(info, kind):
    """這一類整體有沒有明顯贏過固定猜法。整體沒有時，個別幾檔贏多半只是運氣（幾百檔裡總會有）。"""
    whole = info["scores"]["測試"].get(kind)
    return bool(whole) and whole["all"]["accuracy"] - whole["all"]["baseline"] > whole["all"]["margin"]


def describe(p):
    direction = "上漲" if p["chance"] >= 0.5 else "未上漲（下跌或平盤）"
    lines = [f"{p['symbol']} {p['name']}（{p['market']}・{p['kind']}）資料到 {p['last']:%Y-%m-%d}，收盤 {p['close']:g}",
             f"  預測 {p['day']:%Y-%m-%d}：{direction}，{'屬於有把握的日子' if p['sure'] else '沒有把握'}（模型分數 {p['chance']:.3f}，不是實際的上漲機率）"]
    past = (p["info"]["scores"]["測試"].get(p["kind"]) or {}).get("sure")
    if p["sure"] and past:
        lines.append(f"  這類標的有把握的日子，2025 年之後猜對 {past['accuracy']:.0%}（固定猜法 {past['baseline']:.0%}）"
                     + ("" if past["accuracy"] - past["baseline"] > past["margin"] else "，差距不明顯，不能當作依據"))
    if p["symbol"] in md.TAIFEX:
        lines.append("  期貨比的是日盤收盤和前一天的結算價。夜盤已經走掉的部分也算在內，8:45 開盤才進場就賺不到那一段")
    if p["new"]:
        lines.append("  注意：上市不到一年，資料少，沒有經過回測")
    if p["late"]:
        lines.append(f"  注意：還沒有 {'、'.join(p['late'])} 當天的資料（太早執行或那邊休市），會比較不準，上面和下面的成績都是資料齊全時算的。最準的時間是{md.MARKETS[p['market']]['cutoff']}")
    if p["score"]:
        s = p["score"]
        lines.append(f"  這一檔過去的成績（2025 年之後，{s['天數']} 天）：{float(s['準確率']):.1%}，固定猜法 {float(s['固定猜法']):.1%}"
                     + ("" if beats(s) and useful(p["info"], p["kind"]) else "　← 這一檔或這一類沒有明顯贏過固定猜法，不能當作依據"))
    else:
        whole = p["info"]["scores"]["測試"].get(p["kind"])
        lines.append("  這一檔沒有自己的成績" + (f"；同類平均 {whole['all']['accuracy']:.1%}，固定猜法 {whole['all']['baseline']:.1%}" if whole else ""))
    return lines


# 聊天時問「長榮會漲嗎」「NVDA 走勢」：公司名稱常是普通的詞（統一、大同），所以只認句子開頭或「預測、請問」之後的名稱
_ASK_START = r"(?:^|預測|請問|分析|覺得|認為|知道|看|問|明天|明日|今天|下週|美股|日股|台股|[，,。！!？?\s])(?:一下|那)?"
_ASK_END = r"(?:\s|呢|的|股票|股價|明天|明日|今天|下週|下周|下禮拜|之後|未來|接下來|最近|可能|走[向勢]|後市|會|看[漲跌多空]|偏[多空]|漲跌|$)"


@lru_cache
def _name_pattern():
    names = {r["名稱"]: s for s, r in md.universe().items() if r["市場"] == "台股" and len(r["名稱"]) >= 2} | md.ALIASES
    words = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return names, re.compile(_ASK_START + f"({words})" + r"(?=" + _ASK_END + ")")


def asked_symbol(message):
    """從一句話找出在問哪一檔，找不到回傳 None。呼叫前要先確定是在問走向。"""
    if re.search(r"漲價|漲薪|房價|物價|油價|電價|票價|價格|費用?|訂閱|房子|房租|的車|線會|顯[示]?卡|手機|\d\s*萬|[RG]TX\s*\d", message):
        return None
    listed = md.universe()
    for code in re.findall(r"(?<![\dA-Za-z.^=-])(\^?[0-9A-Z][0-9A-Z-]{0,6}(?:\.(?:TWO|TW|T)|=F)?)(?![\dA-Za-z年月日元點塊歲個天%.])", message):
        symbol = md.resolve(code)
        # 一兩個英文字母多半不是在講股票（A、IT、AI）
        if symbol in listed and not re.fullmatch(r"[A-Z]{1,2}", code):
            return symbol
    for code in re.findall(r"(?<![A-Za-z])([A-Za-z]{3,5})(?=\s*(?:明天|明日|今天|會|走[向勢]|後市|股[票價]|看[漲跌]|的走))", message):
        if code.upper() in listed:                    # 小寫的美股代號，後面要緊接著問法
            return code.upper()
    names, pattern = _name_pattern()
    found = pattern.search(message)
    if found:
        return names[found.group(1)]
    whole = re.search(r"(美股|日股)(?!的)(?=" + _ASK_END + ")", message)      # 問整個市場：用最常看的指數
    return {"美股": "^GSPC", "日股": "^N225"}[whole.group(1)] if whole else None


def lines_for(symbol, day=None):
    """給聊天與 lib/stocks_predict.py 用：一檔的預測文字。"""
    done, bad = ask([symbol], day)
    return [line for p in done for line in describe(p)] + [f"{s}：{reason}" for s, reason in bad.items()]


NOTE = "猜的是和前一天收盤價相比，猜對不等於開盤買進會賺。僅供學習，不是投資建議。"


def scan(market, day=None, top=20, out=None):
    symbols = [s for s, r in md.universe().items() if r["市場"] == market]
    # 先用大盤（期貨用第一檔）試一次，還不能預測就不用白白下載幾千檔
    tried, reason = ask([md.MARKETS[market]["index"] if market != "期貨" else symbols[0]], day)
    if not tried:
        raise SystemExit("；".join(reason.values()))
    print(f"掃描{market} {len(symbols)} 檔…", flush=True)
    done, bad = ask(symbols, day, progress=500)
    if not done:
        raise SystemExit(f"沒有任何一檔能預測：{next(iter(bad.values()), '')}")
    newest = max(p["last"] for p in done)
    stale = [p for p in done if p["last"] < newest]                  # 停牌，或 Yahoo 還沒更新
    done = sorted((p for p in done if p["last"] == newest), key=lambda p: -p["chance"])
    path = Path(out) if out else RUNS / "scan" / f"{market}-{done[0]['day']:%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["代號", "名稱", "種類", "資料日期", "收盤", "預測日期", "預測", "模型分數", "有把握", "過去準確率", "固定猜法", "明顯贏過固定猜法"])
        for p in done:
            s = p["score"] or {}
            writer.writerow([p["symbol"], p["name"], p["kind"], f"{p['last']:%Y-%m-%d}", f"{p['close']:g}", f"{p['day']:%Y-%m-%d}",
                             "上漲" if p["chance"] >= 0.5 else "未上漲", f"{p['chance']:.3f}", "是" if p["sure"] else "",
                             s.get("準確率", ""), s.get("固定猜法", ""), "是" if s and beats(s) and useful(p["info"], p["kind"]) else ""])
    ups = sum(p["chance"] >= 0.5 for p in done)
    print(f"預測 {done[0]['day']:%Y-%m-%d}：{ups} 檔上漲、{len(done) - ups} 檔未上漲，有把握 {sum(p['sure'] for p in done)} 檔。"
          f"另有 {len(stale)} 檔最近沒有成交、{len(bad)} 檔沒有資料。")
    # 特別股、REIT 幾乎不動，永遠會排在「最不看漲」；只列過去明顯贏過固定猜法的
    good = [p for p in done if p["score"] and beats(p["score"]) and useful(p["info"], p["kind"])]
    print(f"過去明顯贏過固定猜法、可以參考的有 {len(good)} 檔" + ("：" if good else "，這次沒有可以列的。"))
    for title, part in (("最看漲", [p for p in good if p["chance"] >= 0.5][:top]), ("最不看漲", [p for p in good[::-1] if p["chance"] < 0.5][:top])):
        print(title if part else f"{title}：沒有")
        for p in part:
            print(f"  {p['symbol']:<10}{p['name'][:16]}　{p['chance']:.3f}{'　有把握' if p['sure'] else ''}")
    print(f"完整清單：{path}")
    return done, bad


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="預測台股、日股、美股、基金、期貨下一個交易日會不會上漲（僅供學習，不是投資建議）")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--stock", nargs="+", help="代號或名稱，例如 2603 長榮 7203.T AAPL VFIAX ES=F")
    what.add_argument("--scan", choices=list(md.MARKETS), help="掃描整個市場；期貨是美國掛牌的，台指期在台股裡")
    what.add_argument("--list", metavar="文字", help="查代號，可以打名稱、產業、市場或種類")
    what.add_argument("--train", nargs="*", choices=list(md.MARKETS), help="重新下載並訓練，沒寫市場就是全部")
    parser.add_argument("--day", help="要預測的日子，例如 2027-01-04；沒寫就是下一個平日，連假後請自己指定")
    parser.add_argument("--top", type=int, default=20, help="掃描時列出幾檔")
    parser.add_argument("--threads", type=int, default=THREADS, help="訓練用幾個 CPU 執行緒，預設四分之一")
    args = parser.parse_args()
    try:
        day = pd.to_datetime(args.day, format="%Y-%m-%d") if args.day else None
        if day is pd.NaT:
            raise ValueError
    except ValueError:
        parser.error("--day 要像 2027-01-04")
    if args.list:
        word = args.list.casefold()
        found = [(s, r) for s, r in md.universe().items() if any(word in v.casefold() for v in r.values())]
        for symbol, row in found[:100]:
            print(f"{symbol:<10}{row['名稱']}（{row['市場']}・{row['種類']}）{row['分類']}")
        print(f"共 {len(found)} 檔" + ("，只列前 100 檔" if len(found) > 100 else ""))
    elif args.train is not None:
        train(args.train or list(md.MARKETS), args.threads)
    elif args.scan:
        scan(args.scan, day, args.top)
        print(NOTE)
    else:
        done, bad = ask([md.resolve(s) for s in args.stock], day)
        print("\n".join(line for p in done for line in describe(p)))
        for symbol, reason in bad.items():
            print(f"{symbol}：{reason}")
        print(NOTE)


if __name__ == "__main__":
    main()
