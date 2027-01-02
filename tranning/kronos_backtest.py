"""Kronos（開源 K 線預測模型）對台股的滾動回測。

每 20 個交易日站在當天收盤，只給模型看到那天為止的日 K，讓它模擬接下來 20 天的多條走勢，再和真實價格對答案：
落在模擬範圍內的比例、方向命中率、範圍寬度，並和「只用過去 60 天漲跌隨機重抽」的簡單做法比較。

    python tranning/kronos_backtest.py --download     # 下載 Kronos 程式與權重（約 530MB，MIT 授權）到 lib/kronos_model/
    python tranning/kronos_backtest.py                # 下載股價、回測、輸出 CSV 與圖表報告；中斷後重跑同一行會接續

Kronos 是別人訓練好的模型，屬於 CLAUDE.md Rule 06 的例外（2027-01-02 使用者指定要回測它），只有執行這支程式才會用到。
"""
import argparse
import hashlib
import importlib
import json
import math
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
MODEL_DIR = BASE_DIR / "lib" / "kronos_model"
OUT_DIR = BASE_DIR / "output" / "kronos"
SOURCE = "https://raw.githubusercontent.com/shiyu-coder/Kronos/67b630e67f6a18c9e9be918d9b4337c960db1e9a/model/"
# 固定版本：程式碼對雜湊值，權重對 Hugging Face 的版本編號，之後官方改版也不會影響這份回測
CODE = {"kronos.py": "0a5f90282e2039c2de0771473419715c845def154896dbd0f5747837e6241032",
        "module.py": "a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f"}
WEIGHTS = {"Kronos-Tokenizer-base": "0e0117387f39004a9016484a186a908917e22426",
           "Kronos-small": "901c26c1332695a2a8f243eb2f37243a37bea320",
           "Kronos-base": "2b554741eca47781b64468546e77fef3e85130e6"}

STEP = HORIZON = 20
ROUNDS = 24                      # 24 次 × 20 天 = 480 個交易日，約 2 年
LOOKBACK, MIN_LOOKBACK = 400, 120
PATHS = 100
CHUNK = 16                       # 一次模擬幾檔，越大越吃記憶體
TOP, PICK = 50, 10
CHECK_DAYS = (1, 5, 10, 20)
RANDOM_DAYS = 60
COST = 0.001425 * 2 + 0.003      # 買賣手續費（未打折）＋賣出證交稅
LIMIT = 0.105                    # 台股一天最多漲跌 10%，超過代表資料有誤或新上市
START = "2022-06-01"
COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
# days 是給模型看的歷史天數。論文做日 K 投資模擬時用 90 天；官方 README 的範例用 400 天，
# 但日 K 用 400 天時，漲很多的股票會被模擬成第一天就崩跌甚至變負數（官方程式也一樣），所以結論以 90 天為準。
CONFIGS = {
    "main": {"label": "Kronos-small（看 90 天）", "model": "Kronos-small", "days": 90, "T": 1.0, "top_p": 0.9},
    "paper": {"label": "Kronos-small（論文投資設定，T=0.6）", "model": "Kronos-small", "days": 90, "T": 0.6, "top_p": 0.9},
    "full": {"label": "Kronos-small（不截掉少見走勢）", "model": "Kronos-small", "days": 90, "T": 1.0, "top_p": 1.0},
    "base": {"label": "Kronos-base（大四倍的模型）", "model": "Kronos-base", "days": 90, "T": 1.0, "top_p": 0.9},
    "long": {"label": "Kronos-small（看 400 天，README 範例）", "model": "Kronos-small", "days": 400, "T": 1.0, "top_p": 0.9},
    "random": {"label": "簡單做法：過去 60 天隨機重抽", "days": RANDOM_DAYS + 1},
}


# ---------- 下載模型 ----------

def download():
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")      # 走一般下載；有些網路擋掉 Hugging Face 的 Xet 伺服器
    from huggingface_hub import snapshot_download
    code = MODEL_DIR / "model"
    code.mkdir(parents=True, exist_ok=True)
    for name, digest in CODE.items():
        with urllib.request.urlopen(SOURCE + name, timeout=60) as answer:
            content = answer.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError(f"{name} 的內容和檢查過的版本不同，沒有存檔")
        (code / name).write_bytes(content)
    (code / "__init__.py").touch()
    for name, revision in WEIGHTS.items():
        snapshot_download(f"NeoQuasar/{name}", revision=revision, local_dir=MODEL_DIR / name,
                          allow_patterns=["config.json", "model.safetensors"])
        print(f"已下載 {name}", flush=True)


def load(name, device):
    if not (MODEL_DIR / "model" / "kronos.py").exists() or not (MODEL_DIR / name / "model.safetensors").exists():
        raise SystemExit("還沒有 Kronos 模型，請先執行：python tranning/kronos_backtest.py --download")
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    official = importlib.import_module("model.kronos")
    tokenizer = official.KronosTokenizer.from_pretrained(str(MODEL_DIR / "Kronos-Tokenizer-base")).to(device).eval()
    model = official.Kronos.from_pretrained(str(MODEL_DIR / name)).to(device).eval()
    return tokenizer, model


# ---------- 模擬 ----------
# 官方的 predict() 會把多條走勢平均成一條，而且每多模擬一天就把整段歷史重算一次。
# 這裡保留每一條走勢，並記住歷史算過的部分只算一次；數學和官方相同（test_kronos_backtest.py 有逐項比對）。

def _rotate(x, positions, inv_freq):
    import torch
    angle = torch.outer(positions.to(inv_freq), inv_freq)
    angle = torch.cat((angle, angle), dim=-1)
    a, b = x.chunk(2, dim=-1)
    return (x * angle.cos() + torch.cat((-b, a), dim=-1) * angle.sin()).to(x.dtype)


def _mix(q, shared, own):
    """每條走勢看「共用的歷史」加「自己走過的路」。q: [檔, 頭, 走勢, 維]。"""
    import torch
    scale = 1 / math.sqrt(q.shape[-1])
    score = q @ shared[0].transpose(-1, -2) * scale
    if own is None:
        return score.softmax(-1) @ shared[1]
    keys, values = own[0][:, :, :, :own[2]], own[1][:, :, :, :own[2]]
    mine = (keys @ q.unsqueeze(-1)).squeeze(-1) * scale
    weight = torch.cat((score, mine), -1).softmax(-1)
    length = score.shape[-1]
    return weight[..., :length] @ shared[1] + (weight[..., length:].unsqueeze(3) @ values).squeeze(3)


def _grow(own, k, v):
    """own 是（K, V, 已用幾天）；一次配置好整段預測期的空間，不用每天重新複製。"""
    if own is None:
        space = (*k.shape[:3], HORIZON, k.shape[3])
        own = (k.new_empty(space), v.new_empty(space), 0)
    keys, values, used = own
    keys[:, :, :, used], values[:, :, :, used] = k, v
    return keys, values, used + 1


class _Stack:
    def __init__(self, blocks):
        self.blocks, self.shared, self.own = blocks, [], [None] * len(blocks)

    @staticmethod
    def _qkv(attention, x):
        batch, length, _ = x.shape
        return [p(x).view(batch, length, attention.n_heads, attention.head_dim).transpose(1, 2)
                for p in (attention.q_proj, attention.k_proj, attention.v_proj)]

    def history(self, x):
        import torch
        import torch.nn.functional as F
        self.length = x.shape[1]
        positions = torch.arange(self.length, device=x.device)
        for block in self.blocks:
            at = block.self_attn
            q, k, v = self._qkv(at, block.norm1(x))
            q, k = (_rotate(t, positions, at.rotary.inv_freq) for t in (q, k))
            self.shared.append((k, v))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + at.out_proj(out.transpose(1, 2).reshape(x.shape))
            x = x + block.ffn(block.norm2(x))
        return x

    def step(self, x):
        import torch
        position = torch.tensor([self.length], device=x.device)
        for i, block in enumerate(self.blocks):
            at = block.self_attn
            q, k, v = self._qkv(at, block.norm1(x))
            q, k = (_rotate(t, position, at.rotary.inv_freq) for t in (q, k))
            self.own[i] = _grow(self.own[i], k, v)
            out = _mix(q, self.shared[i], self.own[i])
            x = x + at.out_proj(out.transpose(1, 2).reshape(x.shape))
            x = x + block.ffn(block.norm2(x))
        self.length += 1
        return x


def stamps(dates):
    dates = pd.DatetimeIndex(dates)
    zero = np.zeros(len(dates), dtype=np.int64)
    return np.stack([zero, zero, dates.day_of_week, dates.day, dates.month], axis=1)


def simulate(tokenizer, model, history, past, future, paths, T=1.0, top_p=0.9, top_k=0, seed=0, fast=False):
    """history: [檔, 天, 6]；past: [檔, 天, 5]；future: [預測天數, 5]。回傳收盤價 [檔, 走勢, 預測天數]。"""
    import torch
    official = sys.modules["model.kronos"]
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    history = np.asarray(history, dtype=np.float32)
    mean, std = history.mean(1, keepdims=True), history.std(1, keepdims=True) + 1e-5
    x = torch.from_numpy(np.clip((history - mean) / std, -5, 5)).to(device)
    past, future = torch.as_tensor(past, device=device), torch.as_tensor(future, device=device)
    batch = len(x)

    def sample(logits):
        flat = logits.reshape(batch * paths, -1).float()
        return official.sample_from_logits(flat, temperature=T, top_k=top_k, top_p=top_p).view(batch, paths)

    with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=fast):
        ids = tokenizer.encode(x, half=True)
        body, decoder = _Stack(model.transformer), _Stack(tokenizer.decoder)
        h = model.norm(body.history(model.embedding([ids[0], ids[1]]) + model.time_emb(past)))
        decoder.history(tokenizer.post_quant_embed(tokenizer.indices_to_bits(ids, half=True)))
        cross = model.dep_layer.cross_attn

        def keys(t):
            return [p(t).view(batch, t.shape[1], cross.n_heads, cross.head_dim).transpose(1, 2) for p in (cross.k_proj, cross.v_proj)]

        shared, own = keys(h), None
        h, closes = h[:, -1:].expand(-1, paths, -1), []
        for day in range(len(future)):
            s1 = sample(model.head(h))
            # 官方推論時這一層的查詢只有一個位置，等於沒有套用位置編碼；照樣重現
            q = cross.q_proj(model.embedding.emb_s1(s1)).view(batch, paths, cross.n_heads, cross.head_dim).transpose(1, 2)
            out = cross.out_proj(_mix(q, shared, own).transpose(1, 2).reshape(batch, paths, -1))
            s2 = sample(model.head.cond_forward(model.dep_layer.norm(h + out)))
            z = decoder.step(tokenizer.post_quant_embed(tokenizer.indices_to_bits([s1, s2], half=True)))
            closes.append(tokenizer.head(z)[..., 3].float())
            if day + 1 < len(future):
                x = model.embedding([s1, s2]) + model.time_emb(future[day].view(1, 1, -1))
                h = model.norm(body.step(x))
                own = _grow(own, *keys(h))
        closes = torch.stack(closes, -1).cpu().numpy()
    return closes * std[:, :, 3:4] + mean[:, :, 3:4]


def random_paths(close, paths, horizon, seed):
    """簡單做法：過去 60 天的每日漲跌扣掉平均後隨機重抽，不猜方向，只反映最近的波動大小。"""
    move = np.diff(np.log(close[-RANDOM_DAYS - 1:]))
    draw = np.random.default_rng(seed).choice(move - move.mean(), (paths, horizon))
    return close[-1] * np.exp(draw.cumsum(1))


# ---------- 股價 ----------

def get_prices(path, refresh=False):
    """全部上市櫃普通股的日 K。開高低收都用還原價（同一段歷史等比例縮放，模型標準化後不受影響，不會偷看未來）。"""
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    from market_data import fetch_many, universe
    names = {s: r["名稱"] for s, r in universe().items() if r["市場"] == "台股" and r["種類"] == "股票"}
    print(f"下載 {len(names)} 檔股價…", flush=True)
    good, bad = fetch_many(names, START, progress=300)
    print(f"下載成功 {len(good)} 檔，失敗 {len(bad)} 檔", flush=True)
    tables = {}
    for symbol, (table, _) in good.items():
        table = table.dropna(subset=["open", "high", "low", "close", "volume"])
        factor = table["adjusted"] / table["close"]
        new = table[["open", "high", "low", "close"]].mul(factor, axis=0)
        new["volume"], new["amount"] = table["volume"], table["volume"] * table["close"]
        tables[symbol] = new
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"tables": tables, "names": names, "failed": bad}, path)
    return pd.read_pickle(path)


def plan(tables, rounds=ROUNDS):
    """回傳（交易日曆, 每次的起點位置, 現在的前 50 大, {起點: 當時的前 50 大}）。"""
    amount = pd.DataFrame({s: t["amount"] for s, t in tables.items()}).sort_index()
    traded = (amount > 0).sum(axis=1)
    amount = amount[traded > traded.median() / 2]        # 少數股票才有的日期是資料雜訊，不是交易日
    calendar = amount.index
    average = amount.fillna(0).rolling(20).mean()
    starts = [len(calendar) - 1 - STEP * k for k in range(rounds, 0, -1)]
    if starts[0] < MIN_LOOKBACK:
        raise SystemExit("股價歷史不夠長，請減少 --rounds")
    top = lambda i: list(average.iloc[i].nlargest(TOP).index)
    return calendar, starts, top(-1), {i: top(i) for i in starts}


def window(table, calendar, start):
    """起點（含）以前的歷史，和之後 20 個交易日的真實價格；沒成交的日子沿用前一天收盤。"""
    past = table.loc[:calendar[start]].tail(LOOKBACK)
    days = calendar[start + 1:start + 1 + HORIZON]
    if len(past) < MIN_LOOKBACK or past.index[-1] != calendar[start]:
        return None
    real = table.reindex(days)
    close = real["close"].ffill().fillna(past["close"].iloc[-1])
    move = np.abs(np.diff(np.r_[past["close"].iloc[-1], close]) / np.r_[past["close"].iloc[-1], close[:-1]])
    entry = real["open"].iloc[0]
    return past, close.to_numpy(), entry, bool((move > LIMIT).any())


# ---------- 計分 ----------

def crps(paths, real):
    """模擬分布和真實值的差距，越小越好；同時罰不準和範圍太寬。paths: [走勢]。"""
    x, n = np.sort(paths), len(paths)
    spread = 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2
    return float(np.abs(x - real).mean() - spread / 2)


def score(paths, real, last):
    """一檔股票一次模擬的成績；價格都換成相對起點收盤價的報酬率。"""
    paths, real = paths / last - 1, real / last - 1
    low, high = np.quantile(paths, [0.1, 0.9], axis=0)
    rows = []
    for day in CHECK_DAYS:
        p, r = paths[:, day - 1], real[day - 1]
        q = dict(zip(("p5", "p10", "p25", "p50", "p75", "p90", "p95"), np.quantile(p, [.05, .1, .25, .5, .75, .9, .95])))
        rows.append({"第幾天": day, **q, "最低": p.min(), "最高": p.max(), "真實": r, "上漲機率": (p > 0).mean(),
                     "在50%範圍": q["p25"] <= r <= q["p75"], "在80%範圍": q["p10"] <= r <= q["p90"], "在90%範圍": q["p5"] <= r <= q["p95"],
                     "在最高最低內": p.min() <= r <= p.max(), "80%寬度": q["p90"] - q["p10"],
                     "方向對": np.nan if r == 0 or q["p50"] == 0 else float((q["p50"] > 0) == (r > 0)),
                     "整段在80%比例": ((real[:day] >= low[:day]) & (real[:day] <= high[:day])).mean(), "crps": crps(p, r)})
    return rows


def read_saved(path, shape):
    """讀中途存檔；沒有或壞掉（例如關機時寫到一半）就回傳 None，重新計算。"""
    try:
        out = np.load(path)
    except (OSError, ValueError, EOFError):
        return None
    return out if out.shape == shape and np.isfinite(out).all() else None


def run(prices, work, device, paths=PATHS, rounds=ROUNDS, configs=None, fast=False):
    tables, names = prices["tables"], prices["names"]
    calendar, starts, now, then = plan(tables, rounds)
    rows, samples, skipped = [], {}, set()
    for key in configs or CONFIGS:
        setting, loaded = CONFIGS[key], None
        for n, start in enumerate(starts, 1):
            groups = {}
            for symbol in sorted(set(now) | set(then[start])):
                found = window(tables[symbol], calendar, start)
                if found is None:
                    skipped.add((symbol, f"{calendar[start]:%Y-%m-%d}", "上市太短或當天沒交易"))
                elif found[3]:
                    skipped.add((symbol, f"{calendar[start]:%Y-%m-%d}", "有超過漲跌幅上限的價格"))
                else:
                    groups.setdefault(min(len(found[0]), setting["days"]), []).append((symbol, found))
            future = stamps(calendar[start + 1:start + 1 + HORIZON])
            chunks = [(length, group[i:i + CHUNK]) for length, group in groups.items() for i in range(0, len(group), CHUNK)]
            for length, group in chunks:
                symbols = [s for s, _ in group]
                history = np.stack([f[0][COLUMNS].to_numpy()[-length:] for _, f in group])
                # 存檔名稱帶資料與設定的指紋，換資料或改設定不會誤用舊結果
                mark = hashlib.sha256(json.dumps([[setting.get(x) for x in ("model", "days", "T", "top_p")], paths, symbols, HORIZON, str(calendar[start]), fast]).encode() + history.tobytes()).hexdigest()[:16]
                saved = work / f"{key}-{calendar[start]:%Y%m%d}-{mark}.npy"
                out = read_saved(saved, (len(group), paths, HORIZON))
                if out is None:
                    if key == "random":
                        out = np.stack([random_paths(h[:, 3], paths, HORIZON, zlib.crc32(f"{s}{start}".encode())) for s, h in zip(symbols, history)])
                    else:
                        loaded = loaded or load(setting["model"], device)
                        past = np.stack([stamps(f[0].index[-length:]) for _, f in group])
                        out = simulate(*loaded, history, past, future, paths, setting["T"], setting["top_p"], seed=zlib.crc32(f"{symbols[0]}{start}".encode()), fast=fast)
                    work.mkdir(parents=True, exist_ok=True)
                    part = saved.with_suffix(".part")
                    out = out.astype(np.float32)          # 和重跑時讀回來的一模一樣
                    with open(part, "wb") as file:
                        np.save(file, out)
                    part.replace(saved)
                for symbol, (_, found), made in zip(symbols, group, out):
                    last = found[0]["close"].iloc[-1]
                    base = {"做法": key, "起點": calendar[start], "代號": symbol, "名稱": names[symbol], "現在前50": symbol in now, "當時前50": symbol in then[start],
                            "歷史天數": length, "90天平均": found[0]["close"].iloc[-90:].mean() / last - 1, "隔天開盤進場": found[1][-1] / found[2] - 1 if found[2] > 0 else np.nan}
                    rows += [{**base, **r} for r in score(made, found[1], last)]
                    samples[key, start, symbol] = (made, found[1], found[0]["close"].to_numpy()[-60:])
            print(f"{setting['label']}：{n}／{len(starts)}（{calendar[start]:%Y-%m-%d}）", flush=True)
    return pd.DataFrame(rows), samples, sorted(skipped), (calendar, starts, now, then)


# ---------- 統計 ----------

def interval(by_date, repeats=5000, seed=0):
    """同一天的 50 檔會一起漲跌，不能當成 50 次獨立測試；整天一起重抽，才是誠實的誤差範圍。by_date: 每個起點的（總和, 個數）。"""
    data = np.asarray(by_date, dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(data), (repeats, len(data)))
    total = data[pick].sum(1)
    return tuple(np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975]))


def mean_ci(table, column):
    values = table.dropna(subset=[column]).groupby("起點")[column].agg(["sum", "count"])
    return (values["sum"].sum() / values["count"].sum(), *interval(values))


def summarize(table):
    """每個做法 × 股票名單 × 第幾天一列。"""
    rows = []
    for group in ("現在前50", "當時前50"):
        part = table[table[group]]
        bench = part[part["做法"] == "random"].set_index(["起點", "代號", "第幾天"])["crps"]
        for (key, day), one in part.groupby(["做法", "第幾天"], sort=False):
            up = one[one["真實"] != 0].assign(漲=lambda t: (t["真實"] > 0).astype(float))
            row = {"股票名單": group, "做法": key, "說明": CONFIGS[key]["label"], "第幾天": day, "次數": len(one)}
            for column in ("在50%範圍", "在80%範圍", "在90%範圍", "在最高最低內", "整段在80%比例", "80%寬度", "方向對"):
                row[column], row[column + "_低"], row[column + "_高"] = mean_ci(one.assign(**{column: one[column].astype(float)}), column)
            row["80%寬度中位數"] = one["80%寬度"].median()
            row["真實在範圍上方"], row["真實在範圍下方"] = (one["真實"] > one["p90"]).mean(), (one["真實"] < one["p10"]).mean()
            row["永遠猜漲"] = up["漲"].mean()
            row["猜漲的比例"] = (one["p50"] > 0).mean()
            paired = one.set_index(["起點", "代號", "第幾天"])["crps"].to_frame("crps").join(bench.rename("bench")).reset_index()
            by = paired.groupby("起點")[["crps", "bench"]].sum()
            low, high = interval(by)
            row["誤差比簡單做法少"], row["少_低"], row["少_高"] = 1 - by["crps"].sum() / by["bench"].sum(), 1 - high, 1 - low
            rank = one.groupby("起點")[["p50", "真實"]].apply(lambda t: t["p50"].rank().corr(t["真實"].rank()))
            row["排名相關"], row["排名相關_t"] = rank.mean(), rank.mean() / (rank.std() / math.sqrt(len(rank))) if len(rank) > 1 else np.nan
            size = one.groupby("起點")[["80%寬度", "真實"]].apply(lambda t: t["80%寬度"].rank().corr(t["真實"].abs().rank()))
            row["寬度對波動的相關"] = size.mean()
            rows.append(row)
    return pd.DataFrame(rows)


def trade(table, pick=PICK, repeats=5000):
    """每 20 天從「當時的前 50 大」買模型最看好的 10 檔，隔天開盤買、第 20 天收盤賣。"""
    part = table[table["當時前50"] & (table["第幾天"] == HORIZON)].dropna(subset=["隔天開盤進場"])
    rows, rng = [], np.random.default_rng(0)
    for (key, start), one in part.groupby(["做法", "起點"], sort=False):
        if key == "random":
            continue
        gain, order = one["隔天開盤進場"].to_numpy(), one["p50"].to_numpy().argsort()[::-1]
        luck = np.array([gain[rng.permutation(len(gain))[:pick]].mean() for _ in range(repeats)])
        rows.append({"做法": key, "起點": start, "前10檔": gain[order[:pick]].mean(), "後10檔": gain[order[-pick:]].mean(), "全部50檔": gain.mean(),
                     "扣成本": gain[order[:pick]].mean() - COST, "隨機": luck, "買了": "、".join(one["名稱"].to_numpy()[order[:pick]])})
    rows = pd.DataFrame(rows)
    totals = {}
    for key, one in rows.groupby("做法", sort=False):
        luck = np.prod(1 + np.stack(one["隨機"]) - COST, axis=0) - 1
        extra = one["前10檔"] - one["全部50檔"]
        mine = (1 + one["扣成本"]).prod() - 1
        totals[key] = {"每期平均超額": extra.mean(), "超額_低": interval(np.c_[extra, np.ones(len(extra))])[0], "超額_高": interval(np.c_[extra, np.ones(len(extra))])[1],
                       "贏過全部買的期數": int((extra > 0).sum()), "期數": len(one), "累積_扣成本": mine, "累積_全部50檔扣成本": (1 + one["全部50檔"] - COST).prod() - 1,
                       "累積_全部50檔每期換股未扣成本": (1 + one["全部50檔"]).prod() - 1, "比多少比例的亂選好": float((luck < mine).mean()), "前減後": (one["前10檔"] - one["後10檔"]).mean()}
    return rows.drop(columns="隨機"), pd.DataFrame(totals).T.rename_axis("做法").reset_index()


def main():
    parser = argparse.ArgumentParser(description="Kronos 台股滾動回測")
    parser.add_argument("--download", action="store_true", help="下載 Kronos 程式與權重")
    parser.add_argument("--refresh", action="store_true", help="重新下載股價（預設沿用上次的，中斷後才能接續）")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), help="只跑其中幾種做法（一定要包含 random 才能比較）")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="回測幾次，每次 20 個交易日")
    parser.add_argument("--paths", type=int, default=PATHS, help="每檔模擬幾條走勢")
    parser.add_argument("--device", default=None, help="cuda 或 cpu，預設自動判斷")
    parser.add_argument("--threads", type=int, default=None, help="CPU 最多用幾個核心，預設四成")
    parser.add_argument("--fast", action="store_true", help="用 bfloat16 計算，較快；範圍幾乎不變")
    parser.add_argument("--gpu-memory", type=float, default=0.5, help="最多用多少比例的顯存")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.download:
        return download()
    if args.configs and ("random" not in args.configs or len(set(args.configs)) < 2):
        parser.error("--configs 要包含 random（比較的基準）和至少一種 Kronos 設定")
    if args.rounds < 2 or args.paths < 20:
        parser.error("--rounds 至少 2，--paths 至少 20")
    import os
    import torch
    torch.set_num_threads(args.threads or max(1, int((os.cpu_count() or 1) * 0.4)))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory)
    work = args.out_dir / "work"
    prices = get_prices(work / "prices.pkl", args.refresh)
    table, samples, skipped, planned = run(prices, work, device, args.paths, args.rounds, args.configs, args.fast)
    summary = summarize(table)
    trades, totals = trade(table)
    for name, one in (("明細", table), ("總表", summary), ("選股模擬", trades), ("選股總表", totals),
                      ("沒納入", pd.DataFrame(skipped, columns=["代號", "起點", "原因"]))):
        one.to_csv(args.out_dir / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    from kronos_report import write
    path = write(args.out_dir / "回測報告.html", table, summary, trades, totals, samples, skipped, planned, prices["names"], args.paths)
    print(f"完成：{path}")


if __name__ == "__main__":
    main()
