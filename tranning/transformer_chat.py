"""transformer_chat.py — decoder-only Transformer (GPT-style) chat model.

Why this file exists next to chats.py's GRU model: chats.py's checkpoint
converged to train loss 0.0001 on 28 hand-written pairs (see CLAUDE.md
修正日誌) — that is essentially perfect memorization of those 28 exact
sentences, not language understanding. Feed it anything even slightly off
from a memorized prompt and it has no real grammar/meaning model to fall
back on, so it stitches together fragments of whatever it *does* remember
and produces garbled, truncated-looking output (e.g. "自建的聊天模型,目前
還在學習中" coming out as "自續學習中") — this is the direct cause of the
"斷斷續續" behaviour reported against chats.py. That is not a bug fixable
by tuning chats.py's hyperparameters; it is the ceiling of "tiny
character-level GRU + 28 examples of straight memorization".

This file is the honest next step toward "more LLM-like": every modern LLM
(GPT/Claude/etc.) is a decoder-only Transformer that learns language in two
stages, and that is what's implemented here —

  1. pretrain() — unsupervised next-token prediction over a plain text
     corpus (no prompt/reply structure at all, just "predict the next
     token"). This is the stage that actually teaches the model grammar,
     common word/phrase shapes, and some world knowledge if the corpus
     contains it. chats.py's GRU never had this stage.
  2. finetune() — supervised fine-tuning on data/dialogue/pairs.json's existing
     {"prompt", "reply"} format, continuing from the pretrained weights,
     with the loss masked over the prompt tokens (see ChatSFTDataset) so
     the model is only scored on producing the reply, not on reproducing
     the user's own words back.

Architecture: token embedding (tied to the output projection, standard GPT
practice) + learned positional embedding + N pre-norm Transformer blocks
(causal multi-head self-attention + GELU feed-forward, both with residual
connections) + final LayerNorm. No pretrained weights are loaded from
anywhere — trained from scratch on whatever corpus/pairs you point it at,
consistent with Rule 06 (self-built only).

Honest scope (told to the user before writing a line of this): on a single
RTX 4060 8GB, from scratch, this project can realistically train a Transformer
in the tens-of-millions-of-parameters range (the defaults below land around
that). That is nowhere near GPT/Claude-class model scale (hundreds of
billions of parameters, trillions of training tokens) — real step-by-step
logical reasoning is not something this will have. What IS a realistic goal:
once there is real pretraining-corpus text to point --corpus at (not yet
provided — see CLAUDE.md to-do), replies should stop being pure
memorization and start generalizing to phrasings the model never saw
verbatim, the way word/character-level statistics generalize in any
n-gram/neural language model, just far better with self-attention over the
full context than chats.py's GRU could ever manage.

Anti-overfitting/underfitting design mirrors the rest of this project's
training scripts (road_sign_train.py / OCR.py / speech_to_text.py):
AdamW + weight decay, ReduceLROnPlateau, early stopping on validation loss
with a restored best checkpoint, and a printed warning when the train/val
gap suggests overfitting or when train loss stays high too long (see
_run_epochs()). Augmentation-by-flipping doesn't apply to text the way it
does to images/signs, so there is no equivalent knob here.

2026-09-10 wired into production: chats.py's smart_reply_traced() general-
chat branch now calls this module's reply() instead of chats.py's own GRU
chat_reply()/mc_chat_reply() — the "swap once actually validated better"
step this docstring used to say hadn't happened yet. Validated by comparing
the same set of emotional-support test messages across both models after
retraining on the expanded data/dialogue/pairs.json (589 pairs, see
data/drafts/pairs_emotion_draft.json) with a repetition_penalty fix, a lower
finetune lr/higher weight_decay, and 3x oversampling the original 297
pairs so identity/capability answers ("你是誰"/"你可以做什麼") didn't get
diluted by the larger emotion-support set. chats.py's GRU functions
(chat_reply()/mc_chat_reply(), including their MC Dropout confidence
mechanism) are unchanged and still callable directly — they're just no
longer smart_reply_traced()'s default path. sinco-code (CODE_OUT_DIR)
still uses the GRU; this swap only covers general chat.

2026-09-30 finetune overfitting fix (ErrorLog #35 / to_do_list.md #44): both
v2 and v3 finetune runs hit their best val_loss within 4-7 epochs and then
climbed while train_loss kept falling (v3: val 4.138 at epoch 4, train
3.32 -> 1.59 by epoch 14) -- ~17M trainable parameters against ~670
training pairs, and dropout 0.2 + weight_decay 0.05 (to_do #42) weren't
enough. Raising those two further hurts the pretrained weights as much as it
helps, so finetune() gained four independent knobs that attack the problem
from different sides instead (all default OFF in the function signature so
existing callers/tests are unchanged; the CLI turns the first three on by
default):
  - freeze_embeddings / freeze_layers: keep the token+position embeddings
    (which are also the output head, via weight tying -- ~3.1M params) and
    the bottom N Transformer blocks exactly as pretrain() left them, and only
    fine-tune the top blocks. The lower layers hold the general grammar/
    wording statistics learned from 4.5M characters of corpus; letting 670
    pairs rewrite them is where most of the memorization capacity came from.
  - label_smoothing: training loss only (val loss is always plain cross-
    entropy so numbers stay comparable with older history.json files) --
    stops the model from pushing reply-token probabilities to ~1.0 on
    memorized pairs.
  - typo_noise_prob: same prompt-only typo augmentation idea as chats.py's
    GRU (2026-09-08), via typo_augment.inject_typos(), re-drawn every epoch
    so the same pair never looks identical twice. Training split only.
  - lm_corpus / lm_mix_ratio: "rehearsal" -- every epoch also mixes in
    ratio x len(train pairs) random next-token chunks of the pretrain corpus,
    so finetuning keeps being pulled back toward general language modelling
    instead of drifting into pure pair memorization (also limits catastrophic
    forgetting of what pretrain() taught). Off unless --lm-corpus is given.
Honest caveat: these are standard small-data finetuning remedies, chosen
from the v2/v3 loss curves; they were only smoke-tested on synthetic data
here, a real run on the 4060 plus side-by-side reply comparison against
gpt_chat_runs is still needed before switching production over.

Usage:
    python transformer_chat.py pretrain --corpus path/to/corpus.txt --epochs 20
    python transformer_chat.py finetune --data ../data/dialogue/pairs.json --epochs 50
    python transformer_chat.py chat                      # REPL against the fine-tuned checkpoint
"""

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bpe_tokenizer import BPETokenizer, EOS, PAD, SEP
from train_utils import save_torch
from typo_augment import inject_typos
from context_format import FORMAT_VERSION, RESPONSE_BUDGET, build_prompt

DEFAULT_PRETRAIN_DIR = Path(__file__).resolve().parent / "gpt_pretrain_runs"
DEFAULT_FINETUNE_DIR = Path(__file__).resolve().parent / "gpt_chat_runs"

# Rule 06 caps this project's compute budget at a single RTX 4060/5060-class
# 8GB card that also has to keep running the desktop/OS -- a training run
# that lets PyTorch's caching allocator claim the *entire* card (observed:
# 7883/8151MB, ~97%, on a real run) leaves almost no headroom for anything
# else on the same GPU and risks the whole system, not just this process,
# destabilizing under an out-of-memory condition. 0.85 still let a real
# pretrain run on this project's own 8GB card hit CUDA OOM (batch_size=32/
# block_size=512's attention + final-head logits tensors alone exceeded the
# 6.8GB it allowed) -- lowered to 0.5 so there is real headroom left over
# for the desktop/OS and other GPU consumers, not just a number that still
# lets PyTorch claim nearly the whole card before anything else notices.
DEFAULT_GPU_MEM_FRACTION = 0.5


def _resolve_device(device: str | None = None) -> str:
    """CUDA (NVIDIA) > XPU (Intel Arc, via PyTorch's native `torch.xpu`
    backend) > CPU. This is what lets a checkpoint trained on today's NVIDIA
    card also pick up an accelerator automatically on a future machine with
    an Intel Arc Pro card instead of silently falling back to CPU-only
    inference there -- `torch.xpu` exists as an attribute on modern PyTorch
    builds even without any Intel GPU present (confirmed: `hasattr`
    succeeds, `is_available()` just returns False), so this check is safe to
    run unconditionally on any machine/build.
    """
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _cap_gpu_memory(device: str, fraction: float | None) -> None:
    # only a CUDA-specific PyTorch API -- no-op on XPU/CPU. Intel's stack
    # has its own separate memory-management knobs (via
    # intel_extension_for_pytorch) that would need to be added here if/when
    # training itself (not just inference) actually runs on Arc hardware;
    # not done yet since this project's training so far has only ever run
    # on the NVIDIA card (見 CLAUDE.md Rule 06).
    if device == "cuda" and fraction is not None:
        torch.cuda.set_per_process_memory_fraction(fraction)


# --- model -------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask (position t can only
    attend to positions <= t) plus a key-padding mask (never attend to
    <pad> positions) — the mechanism that lets every output position see
    the *whole* preceding context directly, instead of chats.py's GRU
    squeezing everything through one recurrent hidden state.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.proj.RESIDUAL_SCALE_INIT = True  # see GPT._init_weights
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", torch.tril(torch.ones(block_size, block_size)).bool())

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, n_head, T, head_dim)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        att = att.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        out = att @ v  # (B, n_head, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))

"""
class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
        self.net[2].RESIDUAL_SCALE_INIT = True  # see GPT._init_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
"""
class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
        self.net[2].RESIDUAL_SCALE_INIT = True  # see GPT._init_weights
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm Transformer block (LayerNorm before, not after, each
    sub-layer) — the standard GPT-2-style arrangement, more stable to train
    than the original post-norm Transformer, which matters here since this
    is trained from scratch with no pretrained initialization to lean on.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_padding_mask)
        x = x + self.mlp(self.ln2(x))
        return x


# --- modern architecture (arch="modern", 2026-12-29) ---------------------
#
# The GPT below defaults to GPT-2 (2019) style. Small language models since
# then (LLaMA, Mistral, Qwen, OLMo, SmolLM ...) converged on the same handful
# of changes, each cheap and most helpful at small scale:
#   - RoPE (rotary position embedding, Su et al. 2021): position is encoded
#     by rotating q/k, so attention depends on *relative* distance and there
#     is no learned position table to overfit.
#   - RMSNorm (Zhang & Sennrich 2019): LayerNorm without mean-centering or
#     bias -- same stability, fewer ops.
#   - SwiGLU MLP (Shazeer 2020): gated activation; hidden width ~8/3*n_embd
#     keeps the parameter count close to the 4*n_embd GELU MLP.
#   - GQA (grouped-query attention, Ainslie et al. 2023): several query heads
#     share one key/value head -> the KV cache is n_head/n_kv_head times
#     smaller. n_kv_head == n_head is plain multi-head attention.
#   - QK-norm (Dehghani et al. 2023, used by OLMo 2 / Gemma 3): RMSNorm on
#     q and k before the dot product keeps attention logits from blowing up,
#     so a higher learning rate stays stable.
#   - No biases in Linear layers, F.scaled_dot_product_attention (fused
#     kernels on CUDA), and a KV cache in generate() so each new token costs
#     one position instead of re-running the whole prompt.
# Layer names are kept (attn.qkv, attn.proj, mlp.net.0, mlp.net.2) so
# lora.py / qlora.py target the same modules. The arch is recorded in
# config.json; old checkpoints without the key load as "gpt2", unchanged.

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def rope_tables(head_dim: int, length: int, base: float = 10000.0):
    """cos/sin for rotary embedding, each (length, head_dim/2)."""
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(length).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D/2). Rotates (first-half, second-half) pairs."""
    x1, x2 = x.float().chunk(2, dim=-1)
    cos, sin = cos[None, None], sin[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).type_as(x)


def _diagonal(T: int, S: int, start: int, device) -> torch.Tensor:
    """(T, S) mask that is True where query i meets its own key (start + i)."""
    eye = torch.zeros(T, S, dtype=torch.bool, device=device)
    rows = torch.arange(T, device=device)
    eye[rows, rows + start] = True
    return eye


class ModernAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, dropout: float, qk_norm: bool = True):
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if n_head % n_kv_head:
            raise ValueError(f"n_head ({n_head}) must be a multiple of n_kv_head ({n_kv_head})")
        self.n_head, self.n_kv_head = n_head, n_kv_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, (n_head + 2 * n_kv_head) * self.head_dim, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.proj.RESIDUAL_SCALE_INIT = True  # see GPT._init_weights
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask, cos, sin, cache: dict | None = None):
        B, T, C = x.shape
        hd = self.head_dim
        q, k, v = self.qkv(x).split([self.n_head * hd, self.n_kv_head * hd, self.n_kv_head * hd], dim=-1)
        q = self.q_norm(q.view(B, T, self.n_head, hd)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_kv_head, hd)).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, hd).transpose(1, 2)
        start = cache["k"].size(2) if cache is not None and "k" in cache else 0
        q = apply_rope(q, cos[start:start + T], sin[start:start + T])
        k = apply_rope(k, cos[start:start + T], sin[start:start + T])
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.size(2)
        groups = self.n_head // self.n_kv_head
        if groups > 1:
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        # True = may attend. Query i sits at absolute position start + i.
        allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=start)
        allowed = allowed[None, None] & ~key_padding_mask[:, None, None, :S]
        # a <pad> query whose every key is masked would give NaN; let it see itself
        allowed = allowed | _diagonal(T, S, start, x.device)[None, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                             dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        hidden = 64 * math.ceil(8 * n_embd / 3 / 64)
        # net.0 = gate+up (fused), net.2 = down: same names as MLP for lora.py
        self.net = nn.ModuleList([nn.Linear(n_embd, 2 * hidden, bias=False), nn.Identity(),
                                  nn.Linear(hidden, n_embd, bias=False), nn.Dropout(dropout)])
        self.net[2].RESIDUAL_SCALE_INIT = True

    def forward(self, x):
        gate, up = self.net[0](x).chunk(2, dim=-1)
        return self.net[3](self.net[2](F.silu(gate) * up))


class ModernBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = ModernAttention(n_embd, n_head, n_kv_head, dropout)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout)

    def forward(self, x, key_padding_mask, cos, sin, cache=None):
        x = x + self.attn(self.ln1(x), key_padding_mask, cos, sin, cache)
        return x + self.mlp(self.ln2(x))


ARCHES = ("gpt2", "modern")


class GPT(nn.Module):

    def __init__(self, vocab_size: int, block_size: int, n_layer: int, n_embd: int,
                 n_head: int, dropout: float, arch: str = "gpt2", n_kv_head: int | None = None):
        super().__init__()
        if arch not in ARCHES:
            raise ValueError(f"arch must be one of {ARCHES}, got {arch!r}")
        self.block_size = block_size
        self.arch = arch
        self.tok_emb = nn.Embedding(vocab_size, n_embd, padding_idx=PAD)
        self.drop = nn.Dropout(dropout)
        if arch == "gpt2":
            self.pos_emb = nn.Embedding(block_size, n_embd)
            self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
        else:
            self.pos_emb = None                      # RoPE inside attention instead
            n_kv_head = n_kv_head or n_head
            self.blocks = nn.ModuleList([ModernBlock(n_embd, n_head, n_kv_head, dropout) for _ in range(n_layer)])
            self.ln_f = RMSNorm(n_embd)
            cos, sin = rope_tables(n_embd // n_head, block_size)
            # not persistent: recomputed from config, never stored in model.pt
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying (standard GPT practice)
        # training-only label smoothing (see module docstring 2026-09-30
        # note); finetune() sets it, 0.0 keeps plain cross-entropy. Not a
        # parameter, so it never ends up in model.pt / state_dict.
        self.label_smoothing = 0.0

        self.apply(self._init_weights)
        # GPT-2-style scaled init on residual-branch output projections
        # (CausalSelfAttention.proj, the second Linear in each MLP): every
        # block ADDS its attention/MLP output onto the residual stream, so
        # with ordinary init the stream's variance compounds across
        # n_layer blocks and the untrained model's logits come out wildly
        # overscaled. Confirmed empirically before this fix existed: a
        # first real pretrain run (8000-token vocab, where an untrained
        # model should start near the random-guess loss ln(8000)=9.0)
        # started at loss 94.9 and was still at 14.5 after 15 epochs --
        # never even reaching the random-guess baseline. Scaling these
        # specific weights by 1/sqrt(2*n_layer) keeps residual-stream
        # variance roughly constant regardless of depth (Radford et al.,
        # "Language Models are Unsupervised Multitask Learners", 2019).
        for module in self.modules():
            if getattr(module, "RESIDUAL_SCALE_INIT", False):
                nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                 return_hidden: bool = False, cache: list[dict] | None = None):
        """cache (arch="modern" only): one dict per block, filled/extended in
        place -- used by generate() so each step only processes new tokens."""
        B, T = idx.shape
        if self.arch == "gpt2":
            if cache is not None:
                raise ValueError("KV cache is only implemented for arch='modern'")
            assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"
            pos = torch.arange(T, device=idx.device).unsqueeze(0)
            x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
            key_padding_mask = idx == PAD
            for block in self.blocks:
                x = block(x, key_padding_mask)
        else:
            past = cache[0]["k"].size(2) if cache and "k" in cache[0] else 0
            assert past + T <= self.block_size, f"sequence length {past + T} exceeds block_size {self.block_size}"
            x = self.drop(self.tok_emb(idx))
            key_padding_mask = idx == PAD
            if past:
                key_padding_mask = torch.cat([cache[0]["pad"], key_padding_mask], dim=1)
            if cache is not None:
                cache[0]["pad"] = key_padding_mask
            for i, block in enumerate(self.blocks):
                x = block(x, key_padding_mask, self.rope_cos, self.rope_sin, None if cache is None else cache[i])
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            # single flattened cross_entropy over the whole (B*T,) target
            # tensor, NOT a per-timestep loop — chats.py hit a 0/0 -> NaN
            # loss (see CLAUDE.md Error log #4) from computing loss
            # per-timestep, where a timestep that happened to be all-<pad>
            # across the batch divided by zero valid tokens. Flattening
            # first means the mean divides by the total valid-token count
            # across the whole batch, which is only zero if an entire batch
            # were nothing but padding — never true here.
            # label smoothing only while training: val loss stays plain
            # cross-entropy; comparisons also require the same held-out data.
            smoothing = self.label_smoothing if self.training else 0.0
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=PAD, label_smoothing=smoothing)
        if return_hidden:
            # pre-head hidden state (B, T, n_embd), for reward_model.py to
            # attach a scalar head on top of instead of the vocab logits.
            return logits, loss, x
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.7,
                 top_k: int | None = 30, top_p: float | None = 0.85,
                 repetition_penalty: float = 1.3, penalty_generated_only: bool = False) -> torch.Tensor:
        """Autoregressive sampling: temperature + top-k + top-p (nucleus),
        not chat_reply()'s pure greedy argmax. Greedy decoding from a
        language model collapses into repetition loops far more readily
        than a seq2seq memorization model does; sampling from a restricted
        candidate set is what lets replies vary and read more naturally,
        which is the whole point of moving off the GRU model.

        repetition_penalty (added 2026-09-10, CTRL-style): logits of any
        token already present in `idx` (prompt + everything generated so
        far this call) are pushed toward zero probability before
        temperature/top-k/top-p -- positive logits divided by the penalty,
        negative logits multiplied by it, so the push is always *away*
        from being picked again regardless of sign. 1.0 disables it
        (previous behaviour). Added after live testing on the finetuned
        checkpoint showed short prompts ("謝謝", "你是誰") degenerating into
        "謝謝謝謝謝謝..."-style loops even at low temperature -- lowering
        temperature alone didn't fix it because the loop-causing token can
        still be the top candidate every step; penalizing tokens already
        used breaks the cycle instead of just narrowing the sampling pool.
        """
        self.eval()
        prompt_length = idx.size(1)
        cache, fed = None, 0      # fed = how many tokens of idx the KV cache already holds
        for _ in range(max_new_tokens):
            if self.arch == "modern":
                full = cache is not None and cache[0]["k"].size(2) + idx.size(1) - fed > self.block_size
                if cache is None or full:
                    # (re)start the cache. The first time, keep as much
                    # prompt as fits; when it fills up, restart on the last
                    # half block so the next block_size/2 steps are cheap
                    # appends again instead of a rebuild every step.
                    keep = self.block_size - 1 if cache is None else self.block_size // 2
                    cache = [{} for _ in self.blocks]
                    logits, _ = self(idx[:, -max(1, keep):], cache=cache)
                else:
                    logits, _ = self(idx[:, fed:], cache=cache)
                fed = idx.size(1)
            else:
                idx_cond = idx[:, -self.block_size:]
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                for b in range(logits.size(0)):
                    seen = idx[b, prompt_length:].unique() if penalty_generated_only else idx[b].unique()
                    seen_logits = logits[b, seen]
                    logits[b, seen] = torch.where(
                        seen_logits > 0, seen_logits / repetition_penalty, seen_logits * repetition_penalty
                    )

            logits = logits / max(temperature, 1e-6)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == EOS:
                break
        return idx


def gpt_from_config(vocab_size: int, config: dict, dropout: float | None = None) -> GPT:
    """Build the GPT a config.json describes; configs written before the
    modern arch existed have no "arch" key and load as gpt2."""
    return GPT(vocab_size, config["block_size"], config["n_layer"], config["n_embd"], config["n_head"],
               config.get("dropout", 0.0) if dropout is None else dropout,
               arch=config.get("arch", "gpt2"), n_kv_head=config.get("n_kv_head"))


# --- pretraining data: plain text -> next-token chunks -----------------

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

    def __getitem__(self, idx: int):
        start = idx * self.block_size
        chunk = self.ids[start:start + self.block_size + 1]
        if len(chunk) < self.block_size + 1:
            chunk = chunk + [PAD] * (self.block_size + 1 - len(chunk))
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


# --- fine-tuning data: data/dialogue/pairs.json -> prompt-masked chunks ---------

class ChatSFTDataset(Dataset):
    """Builds `prompt_tokens + <sep> + reply_tokens + <eos>` sequences from
    data/dialogue/pairs.json's existing {"prompt", "reply"} format, then masks the
    loss over every position that predicts a prompt/<sep> token — only
    "given this prompt, produce this reply" should be scored, not "predict
    the user's own words back" (same masking idea chats.py already used for
    <pad>, extended here to also blank out the prompt span).
    """

    def __init__(self, pairs: list[dict], tokenizer: BPETokenizer, block_size: int,
                 typo_prob: float = 0.0, confusion=None):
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

    def __getitem__(self, idx: int):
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

    def __getitem__(self, idx: int):
        return self.lm_dataset[random.randrange(len(self.lm_dataset))]


def _freeze_for_finetune(model: GPT, freeze_embeddings: bool, freeze_layers: int) -> None:
    """Turn off gradients for the embeddings (tok_emb is also the output
    head through weight tying) and/or the bottom `freeze_layers` blocks."""
    if freeze_layers < 0 or freeze_layers > len(model.blocks):
        raise ValueError(f"freeze_layers must be between 0 and n_layer={len(model.blocks)}, got {freeze_layers}")
    if freeze_embeddings:
        pos = list(model.pos_emb.parameters()) if model.pos_emb is not None else []
        for param in list(model.tok_emb.parameters()) + pos:
            param.requires_grad = False
    for block in model.blocks[:freeze_layers]:
        for param in block.parameters():
            param.requires_grad = False


# --- shared training loop -----------------------------------------------

def _evaluate_loss(model, loader, device):
    """Plain CE per scored token, independent of batch size and padding."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            tokens = int(y.ne(PAD).sum().item())
            if not tokens:
                continue
            _, loss = model(x, y)
            total += loss.item() * tokens
            count += tokens
    if not count:
        raise ValueError("Evaluation dataset has no scored target tokens")
    return total / count


def _split_sft_pairs(pairs, val_split, seed, val_pairs=None, allow_overlap=False):
    """Keep identical prompts together; never validate on training data."""
    def key(pair):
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


def _run_epochs(model: GPT, train_loader: DataLoader, val_loader: DataLoader,
                 optimizer: torch.optim.Optimizer, scheduler, epochs: int, patience: int,
                 device: str, tag: str, baseline_loss: float,
                 checkpoint_every: int = 0, save_checkpoint=None, train_eval_loader=None) -> list[dict]:
    """`baseline_loss` is ln(vocab_size) -- the loss an untrained model
    with a uniform random output distribution would score. Unlike OCR.py's
    CTC loss (where the warning thresholds this loop's structure was copied
    from are fixed absolute numbers), a language model's cross-entropy
    scale is directly a function of vocab_size, so "train loss is still
    high" has to be judged relative to that baseline, not a hardcoded
    constant -- a run with vocab_size=20000 has a ~30% higher baseline than
    one with vocab_size=8000 for reasons that have nothing to do with
    under/overfitting.

    `checkpoint_every`/`save_checkpoint` (both default off, fully backward
    compatible): if set, `save_checkpoint(model, history)` is called every
    `checkpoint_every` epochs using the epoch's CURRENT weights (not
    necessarily the best-val_loss ones -- this is a "don't lose 2 hours of
    progress if the process dies" safety net, see to_do_list.md #37 /
    ErrorLog #32, not a replacement for the final best-weights save that
    already happens after this function returns). The caller (pretrain()/
    finetune()) writes it in the exact same tokenizer/config/model.pt/
    history.json layout the final output uses, to a `checkpoint/`
    subdirectory -- so resuming after an interruption needs no separate
    "resume" code path at all: just point a fresh finetune() call's
    `--pretrain-dir` at that checkpoint directory and run the remaining
    epochs, reusing the loading logic finetune() already has.
    """
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_tokens = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            tokens = int(y.ne(PAD).sum().item())
            if not tokens:
                continue
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * tokens
            train_tokens += tokens
        if not train_tokens:
            raise ValueError("Training dataset has no scored target tokens")
        train_loss = train_loss_sum / train_tokens
        val_loss = _evaluate_loss(model, val_loader, device)
        train_eval_loss = (_evaluate_loss(model, train_eval_loader, device)
                           if train_eval_loader is not None else None)
        gap_loss = train_eval_loss if train_eval_loss is not None else train_loss
        scheduler.step(val_loss)

        warning = ""
        if val_loss > gap_loss * 1.3 and gap_loss < baseline_loss:
            warning = "  [warning: val loss well above train loss -- possible overfitting]"
        elif gap_loss > baseline_loss * 0.7 and epoch >= max(3, epochs // 3):
            warning = "  [warning: train loss still high this far in -- possible underfitting]"

        # flush=True on every print in this loop: a run launched in the
        # background with stdout redirected to a file is block-buffered by
        # default, not line-buffered -- a short run (tens of epochs, each
        # line ~80 chars) can finish entirely before Python's internal
        # buffer ever fills, leaving the output file empty the whole time
        # even though training is actively progressing. Forcing a flush
        # here means progress is visible the moment each epoch finishes,
        # regardless of how the caller invoked the script.
        print(f"[{tag}] epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}{warning}", flush=True)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        if train_eval_loss is not None:
            row["train_eval_loss"] = train_eval_loss
            print(f"[{tag}] clean train_eval_loss={train_eval_loss:.4f}", flush=True)
        history.append(row)

        if save_checkpoint is not None and checkpoint_every > 0 and epoch % checkpoint_every == 0:
            save_checkpoint(model, history)
            print(f"[{tag}] epoch {epoch:3d}  checkpoint saved", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch} (no val improvement for {patience} epochs)", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


# --- stage 1: pretraining ------------------------------------------------

def pretrain(corpus_path: Path, out_dir: Path = DEFAULT_PRETRAIN_DIR, epochs: int = 20,
             batch_size: int = 32, block_size: int = 512, n_layer: int = 8, n_embd: int = 384,
             n_head: int = 6, dropout: float = 0.1, lr: float = 3e-4, weight_decay: float = 0.01,
             vocab_size: int = 8000, val_split: float = 0.1, patience: int = 5,
             device: str | None = None, gpu_mem_fraction: float | None = DEFAULT_GPU_MEM_FRACTION,
             checkpoint_every: int = 0, segmenter_dir: Path | None = None,
             arch: str = "gpt2", n_kv_head: int | None = None):
    """arch="modern"（2026-12-29）：RoPE＋RMSNorm＋SwiGLU＋GQA＋QK-norm，見 ModernAttention 上方說明；
    n_kv_head 是 GQA 的 key/value 頭數（預設與 n_head 相同）。設定會寫進 config.json，
    之後 finetune()/reply()/lora.py 都依 config 自動選對架構。

    segmenter_dir（可選，2026-12-25）：fine_segmenter 的模型資料夾（例如
    tranning/segmenter_runs）。給了就讓 BPE 先依詞斷開再合併（見 bpe_tokenizer
    docstring），斷詞器與錯字統計會一起存進 out_dir/segmenter/，之後 finetune()
    會用它產生「像真實錯字」的訓練噪聲、reply() 會在推論前先糾正錯字。"""
    device = _resolve_device(device)
    _cap_gpu_memory(device, gpu_mem_fraction)
    text = Path(corpus_path).read_text(encoding="utf-8")

    segmenter = None
    if segmenter_dir is not None:
        from fine_segmenter import Segmenter
        segmenter = Segmenter.load(segmenter_dir)
    tokenizer = BPETokenizer.train([text], vocab_size=vocab_size, segmenter=segmenter)
    ids = tokenizer.encode(text)

    split = int(len(ids) * (1 - val_split))
    train_ids, val_ids = ids[:split], ids[split:]
    if len(val_ids) < 2:
        # tiny smoke-test corpus: reuse the training stream for validation
        # rather than crash on an empty split -- there is no real held-out
        # signal at this scale, this is only for exercising the pipeline.
        val_ids = train_ids

    train_loader = DataLoader(LMChunkDataset(train_ids, block_size), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(LMChunkDataset(val_ids, block_size), batch_size=batch_size, shuffle=False)

    model = GPT(tokenizer.vocab_size, block_size, n_layer, n_embd, n_head, dropout,
                arch=arch, n_kv_head=n_kv_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "block_size": block_size, "n_layer": n_layer, "n_embd": n_embd,
        "n_head": n_head, "dropout": dropout, "arch": arch,
    }
    if arch == "modern":
        config["n_kv_head"] = n_kv_head or n_head

    def save_checkpoint(ckpt_model, ckpt_history):
        ckpt_dir = out_dir / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save(ckpt_dir)
        (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        save_torch(ckpt_model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "history.json").write_text(json.dumps(ckpt_history, indent=2), encoding="utf-8")

    history = _run_epochs(model, train_loader, val_loader, optimizer, scheduler,
                           epochs, patience, device, tag="pretrain",
                           baseline_loss=math.log(tokenizer.vocab_size),
                           checkpoint_every=checkpoint_every, save_checkpoint=save_checkpoint)

    # tokenizer/config/weights all written together *after* training finishes
    # (see chats.py train()'s identical fix) — writing the tokenizer first and
    # model.pt last would leave out_dir in a mismatched state (new vocab, old
    # or missing weights) for the entire training run, which crashes any
    # concurrent reader (e.g. a chat REPL pointed at this checkpoint) with a
    # tensor-shape mismatch instead of just seeing the old, still-good model.
    tokenizer.save(out_dir)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_torch(model.state_dict(), out_dir / "model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, tokenizer, history


# --- stage 2: fine-tuning -------------------------------------------------

def finetune(data_path: Path, pretrain_dir: Path = DEFAULT_PRETRAIN_DIR,
             out_dir: Path = DEFAULT_FINETUNE_DIR, epochs: int = 50, batch_size: int = 8,
             lr: float = 1e-4, weight_decay: float = 0.01, dropout: float = 0.1,
             val_split: float = 0.1, patience: int = 8, val_data_path: Path | None = None,
             device: str | None = None, gpu_mem_fraction: float | None = DEFAULT_GPU_MEM_FRACTION,
             checkpoint_every: int = 0, freeze_embeddings: bool = False, freeze_layers: int = 0,
             label_smoothing: float = 0.0, typo_noise_prob: float = 0.0,
             lm_corpus: Path | None = None, lm_mix_ratio: float = 0.5, split_seed: int = 42,
             allow_val_overlap: bool = False):
    """Anti-overfitting knobs (freeze_embeddings/freeze_layers/
    label_smoothing/typo_noise_prob/lm_corpus+lm_mix_ratio) all default
    off here -- see the module docstring's 2026-09-30 note for what each
    one does and why; the CLI enables the first four by default.
    allow_val_overlap: only for runs whose stated goal is memorization
    (schmitt_trigger_train.py); val_loss then says nothing about new prompts."""
    device = _resolve_device(device)
    _cap_gpu_memory(device, gpu_mem_fraction)
    pairs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    explicit_val = (json.loads(Path(val_data_path).read_text(encoding="utf-8"))
                    if val_data_path is not None else None)
    train_pairs, val_pairs = _split_sft_pairs(pairs, val_split, split_seed, explicit_val, allow_val_overlap)

    pretrain_dir = Path(pretrain_dir)
    tokenizer = BPETokenizer.load(pretrain_dir)
    config = json.loads((pretrain_dir / "config.json").read_text(encoding="utf-8"))
    block_size = config["block_size"]

    model = gpt_from_config(tokenizer.vocab_size, config, dropout).to(device)
    model.load_state_dict(torch.load(pretrain_dir / "model.pt", map_location=device))
    model.label_smoothing = label_smoothing
    _freeze_for_finetune(model, freeze_embeddings, freeze_layers)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[finetune] trainable params: {n_trainable:,} / {n_total:,} "
          f"({n_trainable / max(n_total, 1):.0%})", flush=True)

    train_dataset: Dataset = ChatSFTDataset(train_pairs, tokenizer, block_size, typo_prob=typo_noise_prob,
                                            confusion=_typo_confusion(pretrain_dir, tokenizer))
    if lm_corpus is not None and lm_mix_ratio > 0:
        lm_ids = tokenizer.encode(Path(lm_corpus).read_text(encoding="utf-8"))
        rehearsal = _RehearsalDataset(LMChunkDataset(lm_ids, block_size),
                                      max(1, int(len(train_dataset) * lm_mix_ratio)))
        train_dataset = torch.utils.data.ConcatDataset([train_dataset, rehearsal])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ChatSFTDataset(val_pairs, tokenizer, block_size),
                             batch_size=batch_size, shuffle=False)

    train_eval_loader = DataLoader(ChatSFTDataset(train_pairs, tokenizer, block_size),
                                   batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # extra "finetune_regularization" key is bookkeeping only (which knobs
    # produced this checkpoint); _load_gpt() ignores keys it doesn't use.
    saved_config = dict(config, dropout=dropout, validation={
        "split_seed": split_seed, "train_pairs": len(train_pairs), "val_pairs": len(val_pairs),
        "train_prompts": [p["prompt"] for p in train_pairs],
        "val_prompts": [p["prompt"] for p in val_pairs],
        "val_data_path": str(val_data_path) if val_data_path is not None else None,
        "loss_reduction": "scored_token_mean",
    }, finetune_regularization={
        "freeze_embeddings": freeze_embeddings, "freeze_layers": freeze_layers,
        "label_smoothing": label_smoothing, "typo_noise_prob": typo_noise_prob,
        "lm_corpus": str(lm_corpus) if lm_corpus is not None else None,
        "lm_mix_ratio": lm_mix_ratio if lm_corpus is not None else 0.0,
    })

    def save_checkpoint(ckpt_model, ckpt_history):
        ckpt_dir = out_dir / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save(ckpt_dir)
        (ckpt_dir / "config.json").write_text(json.dumps(saved_config, indent=2), encoding="utf-8")
        save_torch(ckpt_model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "history.json").write_text(json.dumps(ckpt_history, indent=2), encoding="utf-8")

    history = _run_epochs(model, train_loader, val_loader, optimizer, scheduler,
                           epochs, patience, device, tag="finetune",
                           baseline_loss=math.log(tokenizer.vocab_size),
                           checkpoint_every=checkpoint_every, save_checkpoint=save_checkpoint,
                           train_eval_loader=train_eval_loader)

    # see pretrain()'s identical comment: tokenizer/config/weights written
    # together after training finishes, not before, so out_dir never sits in
    # a mismatched half-written state for the whole training run.
    tokenizer.save(out_dir)
    (out_dir / "config.json").write_text(json.dumps(saved_config, indent=2), encoding="utf-8")
    save_torch(model.state_dict(), out_dir / "model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, tokenizer, history


# --- inference -------------------------------------------------------------

def finetune_context(*args, **kwargs):
    """獨立多輪SFT入口；詳見context_training.finetune_context。"""
    from context_training import finetune_context as train_context
    return train_context(*args, **kwargs)

_loaded_gpt: dict = {}


def context_enabled(out_dir: Path = DEFAULT_FINETUNE_DIR) -> bool:
    path = Path(out_dir) / "config.json"
    return path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("context_format") == FORMAT_VERSION


def _load_corrector(model_dir: Path, tokenizer: BPETokenizer):
    """model_dir/segmenter/ 有錯字統計時回傳 TypoCorrector，否則 None（舊 checkpoint
    沒有這個資料夾，行為跟以前完全一樣）。"""
    seg_dir = Path(model_dir) / "segmenter"
    key = str(seg_dir.resolve())
    if key not in _loaded_correctors:
        corrector = None
        try:
            from typo_corrector import TypoCorrector
            if TypoCorrector.available(seg_dir):
                corrector = TypoCorrector.load(seg_dir, tokenizer.segmenter)
        except (ImportError, OSError, ValueError, KeyError) as exc:
            # 缺套件或錯字統計檔壞掉（破壞測試：把 typo_stats.json 截斷）時只停用糾錯，
            # 不要讓整個聊天掛掉
            logging.getLogger("sinco.transformer_chat").warning("錯字糾正停用：%r", exc)
            corrector = None
        _loaded_correctors[key] = corrector
    return _loaded_correctors[key]


_loaded_correctors: dict[str, Any] = {}


def _typo_confusion(model_dir: Path, tokenizer: BPETokenizer):
    corrector = _load_corrector(model_dir, tokenizer)
    return corrector.confusion_fn() if corrector is not None else None


def _load_gpt(out_dir: Path, device: str | None = None):
    device = _resolve_device(device)
    key = (str(out_dir), device)
    if key in _loaded_gpt:
        return _loaded_gpt[key]

    out_dir = Path(out_dir)
    model_path, config_path = out_dir / "model.pt", out_dir / "config.json"
    if not (model_path.exists() and config_path.exists() and (out_dir / "bpe_vocab.json").exists()):
        return None

    tokenizer = BPETokenizer.load(out_dir)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = gpt_from_config(tokenizer.vocab_size, config)
    # map_location=device: loads straight onto whatever accelerator this
    # machine has (CUDA/XPU/CPU) instead of always landing on CPU first --
    # a checkpoint trained on one machine's NVIDIA card loads the same way
    # on a future machine's Intel Arc card, no code change needed there.
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    loaded = (model, tokenizer, config["block_size"], device)
    _loaded_gpt[key] = loaded
    return loaded


def reply(message: str, out_dir: Path = DEFAULT_FINETUNE_DIR, max_new_tokens: int = 60,
          temperature: float = 0.7, top_k: int = 30, top_p: float = 0.85,
          repetition_penalty: float = 1.3, device: str | None = None, *,
          history: list[tuple[str, str]] | None = None, context_format: str | None = None,
          correct_typos: bool = True) -> str:
    """Generate a reply from the fine-tuned GPT checkpoint at out_dir (expects
    prompt+<sep>+reply-structured training, i.e. a finetune() output).

    Returns a placeholder message (rather than crashing) if no checkpoint
    has been trained yet -- same contract as chats.py's chat_reply().
    """
    loaded = _load_gpt(Path(out_dir), device)
    if loaded is None:
        return "Transformer 模型尚未訓練，請先執行 `python transformer_chat.py pretrain --corpus ...`，再執行 `finetune`。"

    model, tokenizer, block_size, device = loaded
    if correct_typos:
        corrector = _load_corrector(Path(out_dir), tokenizer)
        if corrector is not None:
            message = corrector.correct(message).text
    config = json.loads((Path(out_dir) / "config.json").read_text(encoding="utf-8"))
    formatting = context_format or config.get("context_format")
    if formatting not in (None, "legacy", FORMAT_VERSION):
        raise ValueError(f"不支援的對話格式：{formatting}")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
        raise ValueError("max_new_tokens必須為正整數。")
    contextual = formatting == FORMAT_VERSION
    if contextual:
        budget = config.get("response_budget", RESPONSE_BUDGET)
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1 or budget >= block_size or max_new_tokens > budget:
            raise ValueError("回答長度超過模型設定的response_budget。")
        prompt_ids = build_prompt(tokenizer, message, history, block_size-budget)
    else:
        prompt_ids = (tokenizer.encode(message) + [SEP])[-block_size:]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                          top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
                          **({"penalty_generated_only": True} if contextual else {}))
    generated = out[0, len(prompt_ids):].tolist()
    return tokenizer.decode(generated) or "..."


def complete(prompt: str, out_dir: Path = DEFAULT_PRETRAIN_DIR, max_new_tokens: int = 60,
             temperature: float = 0.7, top_k: int = 30, top_p: float = 0.85,
             repetition_penalty: float = 1.3, device: str | None = None) -> str:
    """Raw next-token continuation from a pretrain()-only checkpoint -- no
    <sep>/reply structure, because pretrain() never saw one (that structure
    is only taught in finetune(), see ChatSFTDataset). This is the right
    entry point for a checkpoint like gpt_code_pretrain_runs/ that has been
    pretrained on a code corpus but not yet fine-tuned on prompt/reply pairs:
    give it the start of some code and it continues it, the same way the
    manual generation checks in this project's session notes were run.
    """
    loaded = _load_gpt(Path(out_dir), device)
    if loaded is None:
        return "Transformer 模型尚未訓練，請先執行 `python transformer_chat.py pretrain --corpus ...`。"

    model, tokenizer, block_size, device = loaded
    prompt_ids = tokenizer.encode(prompt)[-block_size:]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                          top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty)
    return tokenizer.decode(out[0].tolist()) or "..."


# --- CLI -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="From-scratch decoder-only Transformer chat model (pretrain + fine-tune)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("pretrain", help="unsupervised next-token pretraining on a plain text corpus")
    p_pre.add_argument("--corpus", type=Path, required=True, help="plain UTF-8 .txt file of training text")
    p_pre.add_argument("--out-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    p_pre.add_argument("--epochs", type=int, default=20)
    p_pre.add_argument("--batch-size", type=int, default=32)
    p_pre.add_argument("--block-size", type=int, default=512)
    p_pre.add_argument("--n-layer", type=int, default=8)
    p_pre.add_argument("--n-embd", type=int, default=384)
    p_pre.add_argument("--n-head", type=int, default=6)
    p_pre.add_argument("--dropout", type=float, default=0.1)
    p_pre.add_argument("--arch", choices=ARCHES, default="gpt2",
                       help="modern: RoPE + RMSNorm + SwiGLU + GQA + QK-norm + KV cache (2026-12-29)")
    p_pre.add_argument("--n-kv-head", type=int, default=None,
                       help="--arch modern only: key/value heads for GQA (must divide --n-head; default = n_head)")
    p_pre.add_argument("--lr", type=float, default=3e-4)
    p_pre.add_argument("--weight-decay", type=float, default=0.01)
    p_pre.add_argument("--vocab-size", type=int, default=8000)
    p_pre.add_argument("--val-split", type=float, default=0.1)
    p_pre.add_argument("--patience", type=int, default=5)
    p_pre.add_argument("--gpu-mem-fraction", type=float, default=DEFAULT_GPU_MEM_FRACTION,
                        help="cap this process to this fraction of total VRAM on CUDA devices "
                             "(see DEFAULT_GPU_MEM_FRACTION docstring); pass 0/negative to disable the cap")
    p_pre.add_argument("--segmenter-dir", type=Path, default=None,
                        help="fine_segmenter 模型資料夾（例如 tranning/segmenter_runs）：BPE 依詞斷開再合併，"
                             "並啟用 finetune 的真實錯字噪聲與 reply 的推論前糾錯")
    p_pre.add_argument("--checkpoint-every", type=int, default=0,
                        help="also save weights to <out-dir>/checkpoint/ every N epochs (0 = off); "
                             "resume an interrupted run with --pretrain-dir/--out-dir pointed at it")

    p_fin = sub.add_parser("finetune", help="supervised fine-tuning on a pairs.json-format dataset")
    p_fin.add_argument("--data", type=Path, required=True)
    p_fin.add_argument("--val-data", type=Path, default=None,
                        help="optional separate validation pairs.json; when given, --data is used "
                             "entirely for training instead of being split by --val-split")
    p_fin.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    p_fin.add_argument("--out-dir", type=Path, default=DEFAULT_FINETUNE_DIR)
    p_fin.add_argument("--epochs", type=int, default=50)
    p_fin.add_argument("--batch-size", type=int, default=8)
    p_fin.add_argument("--dropout", type=float, default=0.1)
    p_fin.add_argument("--lr", type=float, default=1e-4)
    p_fin.add_argument("--weight-decay", type=float, default=0.01)
    p_fin.add_argument("--val-split", type=float, default=0.1)
    p_fin.add_argument("--split-seed", type=int, default=42, help="fixed prompt-group validation split")
    p_fin.add_argument("--patience", type=int, default=8)
    p_fin.add_argument("--gpu-mem-fraction", type=float, default=DEFAULT_GPU_MEM_FRACTION,
                        help="cap this process to this fraction of total VRAM on CUDA devices "
                             "(see DEFAULT_GPU_MEM_FRACTION docstring); pass 0/negative to disable the cap")
    p_fin.add_argument("--checkpoint-every", type=int, default=0,
                        help="also save weights to <out-dir>/checkpoint/ every N epochs (0 = off); "
                             "resume an interrupted run with --pretrain-dir pointed at it")
    # anti-overfitting defaults (2026-09-30, ErrorLog #35): on by default in
    # the CLI; pass --no-freeze-embeddings / --freeze-layers 0 /
    # --label-smoothing 0 / --typo-noise-prob 0 to get the old behaviour.
    p_fin.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True,
                        help="keep token/position embeddings (= tied output head) frozen at pretrain values")
    p_fin.add_argument("--freeze-layers", type=int, default=4,
                        help="freeze the bottom N Transformer blocks; only the blocks above are fine-tuned")
    p_fin.add_argument("--label-smoothing", type=float, default=0.1,
                        help="label smoothing on the training loss only (val loss stays plain cross-entropy)")
    p_fin.add_argument("--typo-noise-prob", type=float, default=0.3,
                        help="chance each training prompt gets random typo noise, re-drawn every epoch")
    p_fin.add_argument("--lm-corpus", type=Path, default=None,
                        help="optional pretrain corpus .txt to mix in as rehearsal (off when omitted)")
    p_fin.add_argument("--lm-mix-ratio", type=float, default=0.5,
                        help="with --lm-corpus: corpus chunks per epoch as a fraction of the training pairs")

    p_chat = sub.add_parser("chat", help="REPL against a fine-tuned checkpoint")
    p_chat.add_argument("--out-dir", type=Path, default=DEFAULT_FINETUNE_DIR)
    p_chat.add_argument("--max-new-tokens", type=int, default=60)
    p_chat.add_argument("--temperature", type=float, default=0.7)
    p_chat.add_argument("--top-k", type=int, default=30)
    p_chat.add_argument("--top-p", type=float, default=0.85)
    p_chat.add_argument("--repetition-penalty", type=float, default=1.3)

    p_comp = sub.add_parser("complete", help="raw next-token continuation from a pretrain()-only checkpoint "
                                              "(no prompt/reply structure -- use this for a code checkpoint "
                                              "that hasn't been finetune()'d yet)")
    p_comp.add_argument("--prompt", required=True, help="start of the code/text to continue")
    p_comp.add_argument("--out-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    p_comp.add_argument("--max-new-tokens", type=int, default=60)
    p_comp.add_argument("--temperature", type=float, default=0.7)
    p_comp.add_argument("--top-k", type=int, default=30)
    p_comp.add_argument("--top-p", type=float, default=0.85)
    p_comp.add_argument("--repetition-penalty", type=float, default=1.3)

    args = parser.parse_args()

    if args.command == "pretrain":
        gpu_mem_fraction = args.gpu_mem_fraction if args.gpu_mem_fraction > 0 else None
        pretrain(args.corpus, args.out_dir, args.epochs, args.batch_size, args.block_size,
                  args.n_layer, args.n_embd, args.n_head, args.dropout, args.lr,
                  args.weight_decay, args.vocab_size, args.val_split, args.patience,
                  gpu_mem_fraction=gpu_mem_fraction, checkpoint_every=args.checkpoint_every,
                  segmenter_dir=args.segmenter_dir, arch=args.arch, n_kv_head=args.n_kv_head)
    elif args.command == "finetune":
        gpu_mem_fraction = args.gpu_mem_fraction if args.gpu_mem_fraction > 0 else None
        finetune(args.data, args.pretrain_dir, args.out_dir, args.epochs, args.batch_size,
                  args.lr, args.weight_decay, args.dropout, args.val_split, args.patience,
                  val_data_path=args.val_data, gpu_mem_fraction=gpu_mem_fraction,
                  checkpoint_every=args.checkpoint_every, freeze_embeddings=args.freeze_embeddings,
                  freeze_layers=args.freeze_layers, label_smoothing=args.label_smoothing,
                  typo_noise_prob=args.typo_noise_prob, lm_corpus=args.lm_corpus,
                  lm_mix_ratio=args.lm_mix_ratio, split_seed=args.split_seed)
    elif args.command == "chat":
        print("Chat with the fine-tuned Transformer model (type 'exit' to quit)")
        history = []
        while True:
            text = input("You: ")
            if text.strip().lower() in {"exit", "quit"}:
                break
            try:
                answer = reply(text, out_dir=args.out_dir, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                               top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.repetition_penalty, history=history)
            except ValueError as exc:
                print(f"上下文輸入錯誤：{exc}")
                continue
            print(f"Model: {answer}")
            history.append((text, answer))
            del history[:-6]
    elif args.command == "complete":
        print(complete(args.prompt, out_dir=args.out_dir, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty))


if __name__ == "__main__":
    main()
