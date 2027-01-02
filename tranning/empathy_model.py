"""empathy_model.py — 從零訓練的情緒與需求判斷模型（Rule 06：沒有預訓練權重、不呼叫 API）。

一個小型 Transformer encoder：先用大量求助貼文與聊天句子做「遮字猜字」，學會字詞在
什麼情境出現；再學每句話帶著哪些情緒、需要什麼。每個標籤各自是一個是非題，所以
一句話可以同時是「委屈＋疲累」，不同來源的資料也可以只標自己有把握的那幾題。

輸出是「像不像」的分數，只是推測，不是讀心，也不是心理診斷。CPU 就能跑（單句約幾毫秒）。
訓練見 empathy_data.py；把分數變成回覆見 empathy.py。
"""
import json
import logging
import re
import sys
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn

if getattr(sys, "frozen", False):
    _ROOT = Path(sys.executable).resolve().parent
else:
    _ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = _ROOT / "tranning" / "empathy_runs"
EMOTIONS = ("sad", "anxious", "angry", "lonely", "tired", "hurt", "happy")
# none＝沒有情緒內容；advice＝在問怎麼辦；space＝不想談／不要建議；crisis＝可能有自我傷害的風險
LABELS = (*EMOTIONS, "none", "advice", "space", "crisis")
PAD, MASK, CLS, UNK = 0, 1, 2, 3
HASH_BUCKETS = 512  # 字典外的字與單字
MAX_TOKENS = 96
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\sa-z\d]")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("’", "'")
    text = re.sub(r"(.)\1{3,}", r"\1\1\1", text)  # 啊啊啊啊啊啊 → 啊啊啊
    text = re.sub(r"\d+", "0", text)
    return _TOKEN.findall(text)


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    tokens = tokenize(text)
    if len(tokens) > MAX_TOKENS - 1:  # 長文看開頭與結尾
        half = (MAX_TOKENS - 1) // 2
        tokens = tokens[:half] + tokens[-half:]
    base = 4 + HASH_BUCKETS
    return [CLS] + [base + vocab[t] if t in vocab else 4 + zlib.crc32(t.encode("utf-8", "replace")) % HASH_BUCKETS
                    for t in tokens]


def batch_ids(rows: list[list[int]]) -> torch.Tensor:
    width = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (width - len(r)) for r in rows], dtype=torch.long)


class EmpathyNet(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 192, layers: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(4 + HASH_BUCKETS + vocab_size, dim, padding_idx=PAD)
        self.position = nn.Embedding(MAX_TOKENS, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dim * 2, len(LABELS))
        # 字向量同時當輸出層，預設的 N(0,1) 太大，遮字損失會從 100 起跳、學得很慢
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) + self.position.weight[: ids.shape[1]]
        return self.norm(self.encoder(x, src_key_padding_mask=ids == PAD))

    def words(self, hidden: torch.Tensor) -> torch.Tensor:
        """遮字猜字：與輸入共用同一份字向量。"""
        return hidden @ self.embed.weight.T

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.hidden(ids)
        keep = (ids != PAD).unsqueeze(-1)
        mean = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(self.dropout(torch.cat([h[:, 0], mean], -1)))


def save(model: EmpathyNet, vocab: dict[str, int], out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    torch.save(state, out_dir / "model.pt")
    (out_dir / "vocab.json").write_text(json.dumps(list(vocab), ensure_ascii=False), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    load.cache_clear()


@lru_cache(maxsize=2)
def load(out_dir: Path = MODEL_DIR):
    """回傳 (model, vocab)；沒有或損壞時回傳 None，讓聊天照常進行。"""
    try:
        config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        words = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
        model = EmpathyNet(len(words), **config["model"])
        state = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()})
    except Exception as exc:  # 壞檔、缺欄位、LFS 指標檔會丟出多種例外
        if (Path(out_dir) / "model.pt").exists():
            logging.getLogger("sinco.empathy").warning("模型檔無法讀取，已停用情緒判斷：%s", exc)
        return None
    return model.eval(), {w: i for i, w in enumerate(words)}


def scores(text: str, out_dir: Path = MODEL_DIR) -> dict[str, float] | None:
    """每個標籤 0～1 的分數；沒有模型或沒有內容時回傳 None。"""
    loaded = load(out_dir)
    if loaded is None or not tokenize(text):
        return None
    model, vocab = loaded
    ids = torch.tensor([encode(text, vocab)])
    with torch.inference_mode():
        out = torch.sigmoid(model(ids))[0]
        second = load(out_dir / "second") if (out_dir / "second" / "model.pt").exists() else None
        if second:  # 兩份不同亂數起點的模型取平均，比單獨一份穩
            out = (out + torch.sigmoid(second[0](ids))[0]) / 2
    return dict(zip(LABELS, out.tolist()))
