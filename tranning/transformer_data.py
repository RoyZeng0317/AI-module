"""聊天用 Transformer 的訓練資料：語料切段、問答配對（遮住提問的損失）、複習語料，以及訓練／驗證拆分。"""
import math
import random
from collections.abc import Callable
import torch
from torch.utils.data import Dataset
from bpe_tokenizer import BPETokenizer, EOS, PAD, SEP
from typo_augment import inject_typos


class LMChunkDataset(Dataset):
    """Chops one long token-id stream into non-overlapping
    (block_size -> block_size, shifted by one) windows for next-token
    prediction. The last chunk is right-padded with <pad> if the stream
    doesn't divide evenly — ignore_index=PAD in the loss already means
    those positions contribute nothing.
    """

    def __init__(self, token_ids: list[int], block_size: int):
        self.ids = token_ids
        self.block_size = block_size

    def __len__(self) -> int:
        return max(1, math.ceil(max(len(self.ids) - 1, 1) / self.block_size))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.block_size
        chunk = self.ids[start:start + self.block_size + 1]
        if len(chunk) < self.block_size + 1:
            chunk = chunk + [PAD] * (self.block_size + 1 - len(chunk))
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


class ChatSFTDataset(Dataset):
    """Builds `prompt_tokens + <sep> + reply_tokens + <eos>` sequences from
    data/dialogue/pairs.json's existing {"prompt", "reply"} format, then masks the
    loss over every position that predicts a prompt/<sep> token — only
    "given this prompt, produce this reply" should be scored, not "predict
    the user's own words back" (same masking idea chats.py already used for
    <pad>, extended here to also blank out the prompt span).
    """

    def __init__(self, pairs: list[dict], tokenizer: BPETokenizer, block_size: int,
                 typo_prob: float = 0.0, confusion: Callable[[str], list[str]] | None = None):
        self.block_size = block_size
        # confusion: typo_corrector 的同音／形近字函式（可選），讓訓練噪聲像真實錯字
        self.confusion = confusion
        self.tokenizer = tokenizer
        # typo_prob: chance a prompt gets re-noised on each __getitem__ (so a
        # different typo variant every epoch, same idea as chats.py's
        # ChatPairsDataset); only ever set for the training split.
        self.typo_prob = typo_prob
        self.pairs = pairs
        self.typo_char_pool = sorted({ch for p in pairs for ch in p["prompt"] if not ch.isspace()})
        self._rng = random.Random()
        self.examples: list[tuple[list[int], int]] = []
        for pair in pairs:
            self.examples.append(self._build(pair["prompt"], self.tokenizer.encode(pair["reply"])))

    def _build(self, prompt: str, reply_ids: list[int]) -> tuple[list[int], int]:
        prompt_ids = self.tokenizer.encode(prompt)
        seq = (prompt_ids + [SEP] + reply_ids + [EOS])[: self.block_size + 1]
        prompt_len = min(len(prompt_ids) + 1, len(seq))  # +1 accounts for <sep>
        return seq, prompt_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq, prompt_len = self.examples[idx]
        if self.typo_prob > 0 and self.typo_char_pool and self._rng.random() < self.typo_prob:
            pair = self.pairs[idx]
            noisy = inject_typos(pair["prompt"], _TYPO_CHAR_RATE, self._rng, self.typo_char_pool,
                                 confusion=self.confusion)
            seq, prompt_len = self._build(noisy, self.tokenizer.encode(pair["reply"]))
        seq = seq + [PAD] * (self.block_size + 1 - len(seq))
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        y[: max(prompt_len - 1, 0)] = PAD
        return x, y

_TYPO_CHAR_RATE = 0.15  # 被選中的 prompt 每個字元的變動機率，跟 chats.py 同值


class _RehearsalDataset(Dataset):
    """`size` random pretrain-corpus chunks per epoch (idx is ignored, a new
    random chunk is drawn every call) -- mixed into finetune()'s training set
    via ConcatDataset when lm_corpus is given, see module docstring
    2026-09-30 note. Same (x, y) shapes as ChatSFTDataset, since both pad to
    block_size, so they batch together without a custom collate_fn.
    """

    def __init__(self, lm_dataset: LMChunkDataset, size: int):
        self.lm_dataset = lm_dataset
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.lm_dataset[random.randrange(len(self.lm_dataset))]


def _split_sft_pairs(pairs: list[dict], val_split: float, seed: int, val_pairs: list[dict] | None = None,
                     allow_overlap: bool = False) -> tuple[list[dict], list[dict]]:
    """Keep identical prompts together; never validate on training data."""
    def key(pair: dict) -> str:
        return pair["prompt"].strip().casefold()

    if not pairs:
        raise ValueError("Training pairs must not be empty")
    if val_pairs is not None:
        if not val_pairs:
            raise ValueError("Validation pairs must not be empty")
        if not allow_overlap and {key(p) for p in pairs} & {key(p) for p in val_pairs}:
            raise ValueError("Training and validation contain overlapping prompts")
        return list(pairs), list(val_pairs)
    if not 0 < val_split < 1:
        raise ValueError("val_split must be between 0 and 1")
    groups = {}
    for pair in pairs:
        groups.setdefault(key(pair), []).append(pair)
    if len(groups) < 2:
        raise ValueError("Need at least two distinct prompts for held-out validation")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = min(len(keys) - 1, max(1, round(len(keys) * val_split)))
    val_keys = set(keys[:n_val])
    train = [p for k in keys if k not in val_keys for p in groups[k]]
    val = [p for k in keys if k in val_keys for p in groups[k]]
    return train, val
