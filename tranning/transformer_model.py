"""聊天用 Transformer 的模型結構：舊版 GPT 與 --arch modern 兩種。

只有網路本身；資料、訓練、讀寫權重與指令列在 transformer_chat.py。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from bpe_tokenizer import EOS, PAD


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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def rope_tables(head_dim: int, length: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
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


def _diagonal(T: int, S: int, start: int, device: torch.device) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: dict | None = None) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.net[0](x).chunk(2, dim=-1)
        return self.net[3](self.net[2](F.silu(gate) * up))


class ModernBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = ModernAttention(n_embd, n_head, n_kv_head, dropout)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: dict | None = None) -> torch.Tensor:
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
                 return_hidden: bool = False, cache: list[dict] | None = None) -> tuple[torch.Tensor | None, ...]:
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
