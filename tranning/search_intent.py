"""search_intent.py — 從零訓練的「這句話要不要上網查」二元分類器。

為什麼需要它：tools.py 原本只靠幾條固定句型（「搜尋 X」「你知道 X 嗎」…）決定
要不要上網，「輝達執行長是誰啊」「黃金價格今天多少」這種自然問法全部比對不到，
直接掉進聊天模型亂答。這裡改用資料學出來的判斷：雜湊字元／單字 n-gram 特徵
＋邏輯回歸，numpy 自己寫梯度更新，沒有預訓練權重、不呼叫任何 API（Rule 06），
CPU 就能訓練與推論（單句不到 1 毫秒），不佔顯示卡。

它只判斷「像不像需要外部事實的問題」，不判斷答案對不對，也不是語言理解。
訓練資料由 search_intent_data.py 產生；人工驗收題在 data/web_search/eval_routing.json。
"""
import json
import logging
import re
import sys
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

if getattr(sys, "frozen", False):
    _ROOT = Path(sys.executable).resolve().parent
else:
    _ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = _ROOT / "tranning" / "search_intent_runs" / "model.npz"
DIM = 1 << 17
MAX_CHARS = 200  # 長文通常是要處理的內容，不是問題；只看開頭與結尾
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"[?!。,、;:~…\"“”「」()]+", " ", text)
    text = re.sub(r"\d+", "0", text)
    text = " ".join(text.split())
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS // 2] + " " + text[-MAX_CHARS // 2:]
    return text


def features(text: str) -> np.ndarray:
    """回傳不重複的雜湊特徵索引。中文一字一個 token、英文一個單字一個 token。"""
    tokens = ["^", *_TOKEN.findall(normalize(text)), "$"]
    grams = set()
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            grams.add(f"{n}|" + " ".join(tokens[i:i + n]))
    return np.fromiter({zlib.crc32(g.encode("utf-8", "replace")) % DIM for g in grams}, dtype=np.int64)


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))


def train(texts, labels, weights=None, epochs: int = 4, lr: float = 0.5, l2: float = 2e-6, seed: int = 0):
    """Adagrad 逐筆更新；類別先加權平衡，避免資料多的一邊決定偏差。"""
    y = np.asarray(labels, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64).copy()
    for c in (0.0, 1.0):
        total = w[y == c].sum()
        if total <= 0:
            raise ValueError("訓練資料必須同時有兩個類別")
        w[y == c] *= len(y) / (2 * total)
    feats = [features(t) for t in texts]
    coef, grad2 = np.zeros(DIM), np.full(DIM, 1e-2)
    bias, bias2 = 0.0, 1e-2
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(feats)):
            idx = feats[i]
            scale = 1.0 / np.sqrt(len(idx))
            err = w[i] * (_sigmoid(coef[idx].sum() * scale + bias) - y[i])
            g = err * scale + l2 * coef[idx]
            grad2[idx] += g * g
            coef[idx] -= lr * g / np.sqrt(grad2[idx])
            bias2 += err * err
            bias -= lr * err / np.sqrt(bias2)
    return coef.astype(np.float32), float(bias)


def score(text: str, coef: np.ndarray, bias: float) -> float:
    idx = features(text)
    return _sigmoid(float(coef[idx].sum()) / np.sqrt(len(idx)) + bias)


def save(coef: np.ndarray, bias: float, threshold: float, path: Path = MODEL_PATH, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, coef=coef.astype(np.float16), bias=bias, threshold=threshold)
    path.with_name("config.json").write_text(
        json.dumps({"dim": DIM, "threshold": threshold, **(meta or {})}, ensure_ascii=False, indent=2), encoding="utf-8")
    load.cache_clear()


@lru_cache(maxsize=2)
def load(path: Path = MODEL_PATH):
    """回傳 (coef, bias, threshold)；檔案不存在或損壞時回傳 None（功能停用，不讓聊天中斷）。"""
    try:
        with np.load(path, allow_pickle=False) as data:
            coef = data["coef"].astype(np.float32)
            bias, threshold = float(data["bias"]), float(data["threshold"])
    except Exception as exc:  # 壞掉的 zip／缺欄位會丟出多種例外
        if Path(path).exists():
            logging.getLogger("sinco.search_intent").warning("模型檔無法讀取，已停用自動上網判斷：%s", exc)
        return None
    return (coef, bias, threshold) if coef.shape == (DIM,) else None


def predict(text: str, path: Path = MODEL_PATH) -> tuple[bool, float]:
    """(要不要上網查, 分數)。沒有模型時一律 (False, 0.0)。"""
    model = load(path)
    if model is None or not text.strip():
        return False, 0.0
    coef, bias, threshold = model
    p = score(text, coef, bias)
    return p >= threshold, p
