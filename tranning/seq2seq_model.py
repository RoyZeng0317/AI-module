"""從零訓練的字元級 seq2seq（GRU＋Luong attention）：斷字、資料集、網路、訓練與產生文字。

程式碼請求與角色聊天仍使用這個模型；一般聊天用 transformer_chat.py。指令列與回答流程在 chats.py。
"""
import json
import random
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from train_utils import save_torch


PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = {"<pad>": PAD, "<sos>": SOS, "<eos>": EOS, "<unk>": UNK}
# Rule 06 的算力上限（RTX 4060 8G）：訓練用量不得超過半張卡，用
# torch.cuda.set_per_process_memory_fraction 在程式碼裡直接鎖死，超用時
# CUDA 會直接丟 OutOfMemoryError，而不是只能靠訓練前後跑 nvidia-smi 人工
# 觀察（to-do #24 那次的做法）才發現有沒有超量。
DEFAULT_GPU_MEM_FRACTION = 0.5


def tokenize(text: str) -> list[str]:
    return list(text.strip())


def truncation_warning(pairs: list[dict], max_len: int) -> str:
    """encode() 只保留前 max_len-1 個字（最後一格給 <eos>），超過的尾巴會被靜默截斷；
    訓練前把被截斷的筆數印出來（to-do #43-1b），回傳空字串代表沒有截斷。"""
    limit = max_len - 1
    long_prompts = sum(len(tokenize(p["prompt"])) > limit for p in pairs)
    long_replies = [len(tokenize(p["reply"])) for p in pairs if len(tokenize(p["reply"])) > limit]
    if not long_prompts and not long_replies:
        return ""
    longest = max([len(tokenize(p["prompt"])) for p in pairs] + [len(tokenize(p["reply"])) for p in pairs])
    return (f"⚠️ --max-len {max_len} 會截斷 {len(long_replies)}/{len(pairs)} 筆 reply、"
            f"{long_prompts} 筆 prompt（最長 {longest} 字，需要 --max-len {longest + 1} 才不截斷）")


def build_vocab(pairs: list[dict]) -> dict[str, int]:
    vocab = dict(SPECIAL_TOKENS)
    for pair in pairs:
        for text in (pair["prompt"], pair["reply"]):
            for token in tokenize(text):
                if token not in vocab:
                    vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict, max_len: int) -> list[int]:
    ids = [vocab.get(t, UNK) for t in tokenize(text)][: max_len - 1]
    ids.append(EOS)
    ids += [PAD] * (max_len - len(ids))
    return ids

# 2026-09-08 錯字容忍度：使用者實際打字會漏字/多字/選錯同位鍵/選錯注音候選字，
# 但這個字元級模型本來就是逐字比對，訓練資料只有「乾淨」的句子，稍微打錯字
# 就等於變成沒看過的全新輸入（跟 to-do #12/#14 記錄的「沒背過就答錯」是同一個
# 根因）。修法不是換架構，是資料增強：訓練時把 prompt（只有 prompt，reply
# 維持原文）隨機做字元級增刪換位，讓模型看過同一句話的多種錯字版本仍要對應同一
# 個正確回覆。char_pool 直接從這批訓練資料自己的 vocab 取字（排除特殊
# token），不是任意 unicode 字元，錯字換出來的字才會落在中英文混雜語料本來
# 就會出現的字元範圍內，也不會讓 vocab 變大、不吃額外 GPU 顯存。
_TYPO_OPS = ("substitute", "delete", "insert", "swap")
_TYPO_CHAR_RATE = 0.15  # 一句話被選中做增強時，每個字元的變動機率


def inject_typos(text: str, char_rate: float, char_pool: list[str]) -> str:
    """Return `text` with random per-character typos (substitute/delete/
    insert/adjacent-swap), each character mutated independently with
    probability `char_rate`. `char_pool` supplies the replacement characters
    for substitute/insert — pass characters drawn from the training vocab so
    injected noise stays inside the language mix the model already knows.
    """
    if char_rate <= 0 or not char_pool:
        return text
    chars = list(text)
    out = []
    i = 0
    while i < len(chars):
        if random.random() >= char_rate:
            out.append(chars[i])
            i += 1
            continue
        op = random.choice(_TYPO_OPS)
        if op == "delete":
            i += 1
        elif op == "substitute":
            out.append(random.choice(char_pool))
            i += 1
        elif op == "insert":
            out.append(chars[i])
            out.append(random.choice(char_pool))
            i += 1
        elif op == "swap" and i + 1 < len(chars):
            out.append(chars[i + 1])
            out.append(chars[i])
            i += 2
        else:  # 選到 swap 但已經是最後一個字，沒有下一個字可換
            out.append(chars[i])
            i += 1
    return "".join(out)


class ChatPairsDataset(Dataset):
    def __init__(self, pairs: list[dict], vocab: dict, max_len: int,
                 typo_prob: float = 0.0, typo_char_pool: list[str] | None = None):
        self.pairs = pairs
        self.vocab = vocab
        self.max_len = max_len
        # typo_prob：整句話（而非每個字）被選中做錯字增強的機率。刻意兩層
        # 機率（先整句抽籤，抽中才逐字用 _TYPO_CHAR_RATE 變動）而不是單一
        # 逐字機率，是為了讓「乾淨、一字不差」的原始句子仍佔多數訓練樣本，
        # 保留既有精準重現能力（to-do #14 驗證過的行為），不會因為每個 epoch
        # 都在跟雜訊版本學習而反過來讓精準比對變差。__getitem__ 每次被
        # DataLoader 呼叫都重新抽籤/重新產生雜訊，同一筆資料在不同 epoch
        # 會看到不同的錯字版本，等於免費做資料擴增，不用把 pairs.json 實際
        # 膨脹成好幾倍、也不用因此多訓練好幾輪。
        self.typo_prob = typo_prob
        self.typo_char_pool = typo_char_pool or []

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[idx]
        prompt = pair["prompt"]
        if self.typo_prob > 0 and random.random() < self.typo_prob:
            prompt = inject_typos(prompt, _TYPO_CHAR_RATE, self.typo_char_pool)
        src = encode(prompt, self.vocab, self.max_len)
        tgt = encode(pair["reply"], self.vocab, self.max_len)
        return torch.tensor(src), torch.tensor(tgt)


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        # dropout defaults to 0.0 so existing callers that construct Encoder
        # positionally without it (voice_clone.py reuses this class) are
        # unaffected; chats.py's own train()/load path passes a real value.
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.gru(embedded)
        outputs = self.dropout(outputs)
        return outputs, hidden  # outputs: (batch, src_len, hidden_size); hidden: (1, batch, hidden_size)


class Attention(nn.Module):
    """Luong-style ("general") attention: score each encoder position against
    the current decoder hidden state via a learned bilinear map, softmax over
    non-PAD positions, then take the weighted sum as the context vector.

    Plain GRU seq2seq squeezes the *whole* source sentence through one fixed
    hidden_size vector, which falls apart once targets run past ~50-100
    characters (exactly what broke the code-snippet checkpoint — it kept
    collapsing to the same memorized answer no matter the prompt). Attention
    lets the decoder look back at specific source positions at every step
    instead of relying on that single bottleneck, which is the standard fix
    for long-sequence seq2seq — still trained from scratch, no external model.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        # decoder_hidden: (batch, hidden_size); encoder_outputs: (batch, src_len, hidden_size)
        # src_mask: (batch, src_len) bool, True where the source position is PAD
        energy = torch.bmm(self.attn(encoder_outputs), decoder_hidden.unsqueeze(2)).squeeze(2)
        energy = energy.masked_fill(src_mask, float("-inf"))
        weights = torch.softmax(energy, dim=1)  # (batch, src_len)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (batch, hidden_size)
        return context


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD)
        self.attention = Attention(hidden_size)
        self.gru = nn.GRU(embed_size + hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, input_step: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor,
                src_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # input_step: (batch, 1)
        embedded = self.dropout(self.embedding(input_step))  # (batch, 1, embed_size)
        context = self.attention(hidden.squeeze(0), encoder_outputs, src_mask)  # (batch, hidden_size)
        gru_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        output, hidden = self.gru(gru_input, hidden)
        # dropout right before the output projection is where MC Dropout
        # inference (bayesian_utils.mc_dropout_mode) does the most good: it
        # directly perturbs the logits each stochastic pass, which is what
        # mc_chat_reply()'s majority vote needs to actually see disagreement.
        combined = self.dropout(torch.cat([output.squeeze(1), context], dim=1))
        return self.out(combined), hidden


def train(data_path: Path, out_dir: Path, epochs: int, batch_size: int,
          embed_size: int, hidden_size: int, lr: float, max_len: int,
          teacher_forcing_ratio: float, dropout: float = 0.3, weight_decay: float = 1e-4,
          device: str | None = None, gpu_mem_fraction: float = DEFAULT_GPU_MEM_FRACTION,
          typo_noise_prob: float = 0.4) -> tuple[Encoder, Decoder, dict[str, int], list[dict]]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_mem_fraction, torch.cuda.current_device())
    pairs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    print(truncation_warning(pairs, max_len) or f"所有 prompt/reply 都在 --max-len {max_len} 以內")
    vocab = build_vocab(pairs)
    typo_char_pool = [tok for tok in vocab if tok not in SPECIAL_TOKENS]

    dataset = ChatPairsDataset(pairs, vocab, max_len, typo_prob=typo_noise_prob, typo_char_pool=typo_char_pool)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    encoder = Encoder(len(vocab), embed_size, hidden_size, dropout).to(device)
    decoder = Decoder(len(vocab), embed_size, hidden_size, dropout).to(device)
    # AdamW rather than plain Adam: its decoupled weight decay is a Gaussian
    # prior on the weights, which paired with the dropout above is this
    # model's (cheap, MC-Dropout-based) approximation to a Bayesian network
    # — see the module docstring's 2026-07-28 note.
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()), lr=lr, weight_decay=weight_decay
    )
    # sum reduction + manual normalization by valid-token count: with mean
    # reduction, a batch whose targets are all PAD at some timestep (short
    # replies fully padded past their length) divides 0/0 -> NaN loss.
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # vocab.json/config.json 跟權重檔永遠一起寫（而非分開）：如果只先寫
    # vocab.json、權重檔晚點才存，中途任何人（CLI、GUI）讀取這個 checkpoint
    # 都會因為 embedding 維度對不上而直接 Error(s) in loading state_dict。
    # 四個檔案綁在同一個函式裡一次寫完，讓 out_dir 隨時只會是「完整的舊
    # checkpoint」或「完整的新 checkpoint」兩種狀態之一。
    def save_checkpoint() -> None:
        (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "config.json").write_text(
            json.dumps({"embed_size": embed_size, "hidden_size": hidden_size, "max_len": max_len}, indent=2), encoding="utf-8"
        )
        save_torch(encoder.state_dict(), out_dir / "encoder.pt")
        save_torch(decoder.state_dict(), out_dir / "decoder.pt")

    # progress.json 每個 epoch 覆寫一次（跟 history.json 不同，這份只放
    # "現在跑到哪" 的單一快照，不用整份讀完再自己找最後一筆），訓練跑到一半
    # 也能隨時打開看目前 epoch/loss/預估剩餘時間，不用等 epochs 全部跑完
    # （原本 history.json 只在迴圈結束後才寫一次，訓練中途完全看不到進度）。
    def save_progress(epoch: int, avg_loss: float | None, elapsed: float, eta: float, done: bool) -> None:
        (out_dir / "progress.json").write_text(json.dumps({
            "epoch": epoch,
            "epochs": epochs,
            "percent": round(epoch / epochs * 100, 1),
            "loss": avg_loss,
            "best_loss": None if best_loss == float("inf") else best_loss,
            "elapsed_seconds": round(elapsed, 1),
            "eta_seconds": round(eta, 1),
            "done": done,
        }, indent=2), encoding="utf-8")

    history = []
    start_time = time.time()
    best_loss = float("inf")
    params = list(encoder.parameters()) + list(decoder.parameters())
    for epoch in range(1, epochs + 1):
        total_loss, total_tokens = 0.0, 0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()

            encoder_outputs, hidden = encoder(src)
            src_mask = src == PAD
            decoder_input = torch.full((src.size(0), 1), SOS, dtype=torch.long, device=device)

            step_loss = torch.tensor(0.0, device=device)
            teacher_forcing = random.random() < teacher_forcing_ratio
            for t in range(max_len):
                logits, hidden = decoder(decoder_input, hidden, encoder_outputs, src_mask)
                step_loss = step_loss + criterion(logits, tgt[:, t])
                decoder_input = tgt[:, t].unsqueeze(1) if teacher_forcing else logits.argmax(1, keepdim=True)

            valid_tokens = int((tgt != PAD).sum().item())
            loss = step_loss / max(valid_tokens, 1)
            loss.backward()
            # 沒有裁剪時，長時間訓練偶爾會在某個 epoch 梯度暴衝，把已經收斂
            # 好的權重瞬間打壞，且後面的 epoch 回不去（3000 epochs 那次從
            # loss 0.65 一路發散到 4.1 就是這樣）——clip 到 max_norm=5 是
            # RNN 訓練的標準做法，擋掉單步暴衝但不影響正常梯度下降。
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()
            total_loss += step_loss.item()
            total_tokens += valid_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        elapsed = time.time() - start_time
        eta = elapsed / epoch * (epochs - epoch)
        # flush=True: 沒有這個，被導向檔案/pipe 時 print 會整批緩衝，
        # 中途讀檔看到的永遠是空的，要等訓練完全跑完才會一次冒出來
        # （這次重訓 chat_runs 就是這樣才看不到進度）。
        is_best = avg_loss < best_loss
        print(f"epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s"
              f"{'  (best)' if is_best else ''}", flush=True)
        history.append({"epoch": epoch, "loss": avg_loss})
        if is_best:
            # 每個 epoch 都存最佳狀態，而不是只存訓練跑完當下那個 epoch：
            # 上面的梯度裁剪能降低暴衝機率，但沒辦法保證整個訓練過程都不會
            # 有比較差的尾段——與其事後才發現最後一個 epoch 比中間差，不如
            # 全程都保留看過的最佳結果。
            best_loss = avg_loss
            save_checkpoint()
        # history.json/progress.json 每個 epoch 都寫（跟 vocab/config/權重的
        # 「訓練跑完才一次寫」不同）：這兩份只是進度紀錄，不會被拿去
        # load_state_dict，中途寫壞或被強制中止時最多只是進度數字停在中途，
        # 不會像權重檔那樣造成 size mismatch，所以可以放心即時更新，讓外部
        # 隨時打開 progress.json 就能看到目前 epoch/loss/預估剩餘時間。
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_progress(epoch, avg_loss, elapsed, eta, done=False)

    save_progress(epochs, history[-1]["loss"] if history else None, time.time() - start_time, 0.0, done=True)
    return encoder, decoder, vocab, history

_loaded_models: dict = {}


def _load(out_dir: Path) -> tuple[Encoder, Decoder, dict[str, int], dict[int, str], int] | None:
    key = str(out_dir)
    if key in _loaded_models:
        return _loaded_models[key]

    vocab_path, config_path = out_dir / "vocab.json", out_dir / "config.json"
    encoder_path, decoder_path = out_dir / "encoder.pt", out_dir / "decoder.pt"
    if not (vocab_path.exists() and config_path.exists() and encoder_path.exists() and decoder_path.exists()):
        return None

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    idx2word = {i: w for w, i in vocab.items()}

    # dropout has no learned parameters, so it doesn't affect
    # load_state_dict — reading it back from config.json is just for
    # architecture bookkeeping and so mc_dropout_mode() has a real dropout
    # probability (not the 0.0 default) to make stochastic at MC time.
    dropout = config.get("dropout", 0.0)
    encoder = Encoder(len(vocab), config["embed_size"], config["hidden_size"], dropout)
    decoder = Decoder(len(vocab), config["embed_size"], config["hidden_size"], dropout)
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu"))
    decoder.load_state_dict(torch.load(decoder_path, map_location="cpu"))
    encoder.eval()
    decoder.eval()

    loaded = (encoder, decoder, vocab, idx2word, config["max_len"])
    _loaded_models[key] = loaded
    return loaded

_REPEAT_MAX_PERIOD, _REPEAT_MIN_CYCLES = 6, 3


def _is_repeating(ids: list[int]) -> bool:
    """True once the tail of `ids` is some short cycle (period 1..6, e.g. a
    single repeated character or a repeated multi-char unit like ", AI")
    repeated _REPEAT_MIN_CYCLES times in a row. An undertrained checkpoint's
    greedy decode has no built-in reason to ever stop repeating itself once
    it locks onto such a cycle (this is exactly how "我是 AI, AI, AI, AI..."
    happens) — this is an inference-time safety net, not a fix for the
    underlying undertraining, so it only fires on genuine loops, not on a
    legitimately short repeated word.
    """
    for period in range(1, _REPEAT_MAX_PERIOD + 1):
        needed = period * _REPEAT_MIN_CYCLES
        if len(ids) < needed:
            continue
        tail = ids[-needed:]
        if all(tail[i] == tail[i % period] for i in range(needed)):
            return True
    return False


def _greedy_decode(encoder: Encoder, decoder: Decoder, src: torch.Tensor,
                    max_len: int, idx2word: dict, temperature: float = 0.0) -> str:
    """One deterministic-shaped decode pass. Not actually deterministic when
    dropout is left stochastic by the caller (mc_dropout_mode) — that's the
    point: mc_chat_reply() calls this DEFAULT_MC_SAMPLES times and the
    dropout masks make each call a different sample from the approximate
    posterior.

    temperature=0.0 (default) keeps this a true greedy decode (argmax, same
    as before). temperature>0 instead scales logits by 1/temperature, softmax,
    and samples (torch.multinomial) — low values (<1) stay close to greedy,
    high values (>1) pick lower-probability characters more often. This is a
    second, independent source of variety on top of MC Dropout: dropout
    perturbs *which* posterior sample is decoded, temperature perturbs *how
    committed* that decode is to its own top choice at each character.
    """
    output_ids = []
    with torch.no_grad():
        encoder_outputs, hidden = encoder(src)
        src_mask = src == PAD
        decoder_input = torch.tensor([[SOS]])
        for _ in range(max_len):
            logits, hidden = decoder(decoder_input, hidden, encoder_outputs, src_mask)
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, 1).item()
            else:
                next_id = logits.argmax(1).item()
            if next_id == EOS:
                break
            output_ids.append(next_id)
            if _is_repeating(output_ids):
                break
            decoder_input = torch.tensor([[next_id]])
    return "".join(idx2word.get(i, "<unk>") for i in output_ids)
