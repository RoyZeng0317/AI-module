"""直接生圖（非擴散、不使用躁點）：文字 → 圖塊編號 → 圖片，全部從零訓練。

擴散模型（SDXL 那一類）從一張純躁點開始反覆去躁；這支程式完全沒有加躁點或
去躁的步驟，做法跟寫字一樣，由左上到右下一塊一塊把圖「寫」出來：

  1. ImageTokenizer（VQ-VAE）：把圖片壓成一格一格的「圖塊編號」（離散 codebook），
     並學會從編號還原圖片。離散編號不會像 VAE 那樣把兩種答案平均成模糊邊緣。
  2. PromptPainter（GPT）：讀完提示詞的每一個字（保留字序，不是平均池化），
     逐格預測下一個圖塊編號。
  3. 編號交給 ImageTokenizer 的解碼器，一次輸出成圖。

為什麼不是 GAN：對抗訓練容易模式崩潰（見 draw.py 開頭的說明）。這裡兩個階段都是
單純往下降的 loss，在 RTX 4060 8GB 上可以分開訓練，不會同時佔用顯示記憶體。

隨機性只出現在「從機率最高的幾個圖塊裡挑一個」，同 seed、同提示詞結果相同。

資料格式沿用 lib/Image/img.py 的 manifest：[{"image": 相對路徑, "caption": 文字}]。

用法（專案根目錄；正式訓練依 to_do_list #43 逐次確認）：
    python -m tranning.imagegen.direct_draw --train data/imagegen_shapes/v1/train.json \\
        --val data/imagegen_shapes/v1/dev.json --out-dir tranning/imagegen/direct_runs/pilot_v1
    python -m tranning.imagegen.direct_draw --generate "紅色圓形" --seed 42 \\
        --out-dir tranning/imagegen/direct_runs/pilot_v1
"""

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "direct_runs" / "default"  # 驗收通過的模型才放這裡
PAD, UNK = 0, 1
DEFAULTS = {"image_size": 64, "downsample": 4, "codebook_size": 256, "code_dim": 64, "channels": 64,
            "max_text": 32, "dim": 256, "layers": 6, "heads": 8, "dropout": 0.1,
            "grid_pos": False, "token_noise": 0.0,  # 這兩項第四輪加入、split_color 第六輪加入，舊模型的設定檔沒有
            "split_color": False}


# ── 第一階段：圖片 <-> 圖塊編號 ──────────────────────────────────────────────

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
                                 nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class Codebook(nn.Module):
    """EMA 更新的向量量化；長期沒被用到的編號會改放目前 batch 的特徵，避免 codebook 塌縮。"""

    def __init__(self, size, dim, decay=0.95):
        super().__init__()
        self.decay = decay
        self.register_buffer("weight", torch.randn(size, dim))
        self.register_buffer("count", torch.ones(size))
        self.register_buffer("total", self.weight.clone())
        self.register_buffer("ready", torch.tensor(False))

    def nearest(self, flat):
        return torch.cdist(flat, self.weight).argmin(1)

    @torch.no_grad()
    def _update(self, flat):
        def pick(n):
            return flat[torch.randint(len(flat), (n,), device=flat.device)]

        if not self.ready:  # 第一批直接用真實特徵當起點
            self.weight.copy_(pick(len(self.weight)))
            self.total.copy_(self.weight)
            self.ready.fill_(True)
        ids = self.nearest(flat)
        self.count.lerp_(torch.bincount(ids, minlength=len(self.weight)).type_as(flat), 1 - self.decay)
        self.total.lerp_(torch.zeros_like(self.total).index_add_(0, ids, flat), 1 - self.decay)
        dead = self.count < 0.03
        if dead.any():
            self.total[dead] = pick(int(dead.sum()))
            self.count[dead] = 1.0
        self.weight.copy_(self.total / self.count[:, None])

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, z):
        z = z.float()  # 混合精度訓練時特徵是 bfloat16；統計量必須用 float32 累加
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c)
        if self.training:
            self._update(flat.detach())
        ids = self.nearest(flat)
        q = self.weight[ids].view(b, h, w, c).permute(0, 3, 1, 2)
        commit = F.mse_loss(z, q)
        return z + (q - z).detach(), ids.view(b, h, w), commit


class ImageTokenizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ch, steps = cfg["channels"], cfg["downsample"].bit_length() - 1
        down = [nn.Conv2d(3, ch, 3, padding=1)]
        up = [nn.Conv2d(cfg["code_dim"], ch, 3, padding=1), ResBlock(ch)]
        for _ in range(steps):
            down += [ResBlock(ch), nn.Conv2d(ch, ch, 4, stride=2, padding=1)]
            up += [ResBlock(ch), nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, padding=1)]
        self.encoder = nn.Sequential(*down, ResBlock(ch), nn.GroupNorm(8, ch), nn.SiLU(),
                                     nn.Conv2d(ch, cfg["code_dim"], 1))
        self.codebook = Codebook(cfg["codebook_size"], cfg["code_dim"])
        self.decoder = nn.Sequential(*up, ResBlock(ch), nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x):
        q, ids, commit = self.codebook(self.encoder(x * 2 - 1))
        return self.decoder(q), ids, commit

    def loss(self, x):
        recon, _, commit = self(x)
        # 整張平均會被大片純色稀釋，邊緣差一點也幾乎沒有懲罰；所以另外盯住每張圖最差的 2% 像素
        worst = (recon - x).abs().amax(1).flatten(1)
        worst = worst.topk(max(1, worst.size(1) // 50), dim=1).values.mean()
        return F.l1_loss(recon, x) + F.mse_loss(recon, x) + 0.1 * worst + 0.25 * commit

    @torch.no_grad()
    def encode(self, x):
        return self(x)[1].flatten(1)

    @torch.no_grad()
    def decode(self, ids):
        side = int(ids.size(1) ** 0.5)
        q = self.codebook.weight[ids].view(len(ids), side, side, -1).permute(0, 3, 1, 2)
        return self.decoder(q).clamp(0, 1)


# ── 第二階段：提示詞 → 圖塊編號 ──────────────────────────────────────────────

class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x, past=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        # 有 past 時一次只送一格，可以看到前面全部內容，不需要遮罩
        h = F.scaled_dot_product_attention(q, k, v, is_causal=past is None,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(h.transpose(1, 2).reshape(b, n, d)), self.dropout, self.training)
        return x + self.mlp(self.ln2(x)), (k, v)


class PromptPainter(nn.Module):
    """[提示詞 max_text 格][起始格][圖塊 0..N-1]，只在圖塊位置計算 loss。"""

    def __init__(self, cfg, vocab_size):
        super().__init__()
        dim = cfg["dim"]
        self.max_text = cfg["max_text"]
        self.n_image = (cfg["image_size"] // cfg["downsample"]) ** 2
        self.text_emb = nn.Embedding(vocab_size, dim)
        self.image_emb = nn.Embedding(cfg["codebook_size"] + 1, dim)  # 最後一個編號是「開始畫」
        self.start = cfg["codebook_size"]
        self.pos = nn.Parameter(torch.randn(self.max_text + self.n_image, dim) * 0.02)
        self.token_noise = cfg.get("token_noise", 0.0)
        if cfg.get("grid_pos"):  # 分開學「第幾列」與「第幾行」，上下對齊與長寬比較容易學
            side = cfg["image_size"] // cfg["downsample"]
            self.row = nn.Parameter(torch.randn(side, 1, dim) * 0.02)
            self.col = nn.Parameter(torch.randn(1, side, dim) * 0.02)
        else:
            self.row = self.col = None
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, cfg["codebook_size"])

    def _positions(self):
        if self.row is None:
            return self.pos
        return self.pos + F.pad((self.row + self.col).flatten(0, 1), (0, 0, self.max_text, 0))

    def _run(self, x, pasts=None):
        new = []
        for i, block in enumerate(self.blocks):
            x, past = block(x, pasts[i] if pasts else None)
            new.append(past)
        return self.ln(x), new

    def forward(self, text, ids):
        start = torch.full_like(ids[:, :1], self.start)
        x = torch.cat([self.text_emb(text), self.image_emb(torch.cat([start, ids[:, :-1]], 1))], 1)
        h, _ = self._run(x + self._positions())
        return self.head(h[:, self.max_text:])

    def loss(self, text, ids):
        if self.training:  # 10% 不給提示詞，生圖時才能放大「有提示詞」與「沒提示詞」的差異
            text = text.masked_fill(torch.rand(len(text), 1, device=text.device) < 0.1, PAD)
        shown = ids
        if self.training and self.token_noise:  # 看到的前文偶爾是錯的，生圖時前面畫歪才拉得回來
            wrong = torch.rand(ids.shape, device=ids.device) < self.token_noise
            shown = torch.where(wrong, torch.randint_like(ids, self.start), ids)
        return F.cross_entropy(self(text, shown).flatten(0, 1), ids.flatten())

    @torch.no_grad()
    def paint(self, text, seeds, temperature=0.85, top_k=8, guidance=1.5):
        """逐格產生圖塊編號。每張圖用自己的 seed，結果不受同批其他提示詞影響。"""
        n = len(text)
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        both = torch.cat([text, torch.full_like(text, PAD)])
        start = torch.full((2 * n, 1), self.start, device=text.device)
        pos = self._positions()
        x = torch.cat([self.text_emb(both), self.image_emb(start)], 1) + pos[:self.max_text + 1]
        pasts, out = None, []
        for step in range(self.n_image):
            h, pasts = self._run(x, pasts)
            cond, free = self.head(h[:, -1]).float().chunk(2)
            logits = (free + guidance * (cond - free)).cpu()
            if temperature <= 0:
                pick = logits.argmax(1, keepdim=True)
            else:
                values, index = logits.topk(min(top_k, logits.size(1)))
                probs = (values / temperature).softmax(1)
                pick = index.gather(1, torch.stack([torch.multinomial(p, 1, generator=g) for p, g in zip(probs, gens)]))
            pick = pick.to(text.device)
            out.append(pick)
            if step + 1 < self.n_image:
                x = self.image_emb(pick.repeat(2, 1)) + pos[self.max_text + 1 + step]
        return torch.cat(out, 1)


# ── 形狀與顏色分開（split_color，只適用白底單色圖形） ─────────────────────────

INK = 25  # 形狀一律先畫成深灰色，第一階段本來就會還原這種圖


def split_colors(images):
    """把白底單色圖拆成 (深灰色的形狀圖, 每張的顏色)；不是單色就報錯，不會默默弄丟顏色。"""
    if len(images) > 1024:  # 分批算，整份教材一次轉浮點數要多用約 3GB 記憶體
        parts = [split_colors(part) for part in images.split(1024)]
        return torch.cat([ink for ink, _ in parts]), torch.cat([colors for _, colors in parts])
    pixels = images.float()
    depth = 255 - pixels
    flat = depth.flatten(2)
    colors = flat.gather(2, flat.square().sum(1).argmax(1)[:, None, None].expand(-1, 3, 1))[..., 0]  # 離白色最遠的像素
    if (colors.square().sum(1) == 0).any():
        raise ValueError("split_color 的教材有空白圖")
    alpha = ((depth * colors[..., None, None]).sum(1) / colors.square().sum(1)[:, None, None]).clamp(0, 1)
    if (depth - alpha[:, None] * colors[..., None, None]).abs().max() > 8:
        raise ValueError("split_color 只支援白底單色圖形，教材裡有多色的圖")
    ink = (255 - alpha * (255 - INK)).round().to(torch.uint8)
    return ink[:, None].expand(-1, 3, -1, -1).contiguous(), (255 - colors).to(torch.uint8)


def tint(images, colors):
    """split_colors 的反向：把深灰色的形狀圖（0～1）換成指定顏色（0～255）。"""
    alpha = ((1 - images.mean(1, keepdim=True)) / (1 - INK / 255)).clamp(0, 1)
    return 1 - alpha * (1 - colors.to(images)[..., None, None] / 255)


class ColorPicker(nn.Module):
    """看文字挑顏色：每個字對每種顏色各投一票再相加，所以顏色只由提到顏色的字決定，跟搭配無關。"""

    def __init__(self, vocab_size, n_colors):
        super().__init__()
        self.votes = nn.Embedding(vocab_size, n_colors, padding_idx=PAD)
        nn.init.zeros_(self.votes.weight)
        self.bias = nn.Parameter(torch.zeros(n_colors))

    def forward(self, text):
        return self.votes(text).sum(1) + self.bias

    def fit(self, text, target, steps=400, decay=1e-4):
        """decay 讓票數不要無限變大，否則會學成「星形不可能是藍色」這種只是沒教過的規則。"""
        opt = torch.optim.Adam(self.parameters(), lr=0.1)
        for _ in range(steps):
            loss = F.cross_entropy(self(text), target)
            opt.zero_grad()
            (loss + decay * self.votes.weight.square().sum()).backward()
            opt.step()
        return loss.item()

    def color_ids(self):
        """哪些字在講顏色：特別支持某一種顏色的字（實測顏色字約 6，其他字不到 1）。"""
        votes = self.votes.weight.detach()
        return ((votes.max(1).values - votes.median(1).values) > 3).nonzero().flatten().tolist()

    @torch.no_grad()
    def pick(self, text, seeds):
        """有說顏色就選那個顏色；沒說時依 seed 隨機選一種。"""
        probs = (self(text) / 0.25).softmax(1).cpu()
        return torch.cat([torch.multinomial(p, 1, generator=torch.Generator().manual_seed(s)) for p, s in zip(probs, seeds)])


def hide(text, ids):
    """把指定的字換成空白，字的位置不變。"""
    return text.masked_fill(torch.isin(text, torch.tensor(ids, dtype=text.dtype)), PAD)


# ── 資料與訓練 ───────────────────────────────────────────────────────────────

def build_vocab(captions):
    return {ch: i + 2 for i, ch in enumerate(sorted({c for text in captions for c in text}))}


def encode_text(texts, vocab, max_text):
    rows = [[vocab.get(c, UNK) for c in text[:max_text]] for text in texts]
    return torch.tensor([row + [PAD] * (max_text - len(row)) for row in rows])


def load_manifest(path, image_size):
    path = Path(path)
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"manifest 沒有任何資料：{path}")
    images, captions = [], []
    for i, entry in enumerate(entries):
        if not str(entry.get("caption", "")).strip() or not entry.get("image"):
            raise ValueError(f"第 {i} 筆缺少 image 或 caption：{path}")
        with Image.open(path.parent / entry["image"]) as image:
            rgb = image.convert("RGB")
            if rgb.size != (image_size, image_size):
                rgb = rgb.resize((image_size, image_size), Image.Resampling.LANCZOS)
            images.append(pil_to_tensor(rgb))
        captions.append(entry["caption"].strip())
    return torch.stack(images), captions  # uint8，用到時才轉 float，省記憶體


def _rest(started, pace, device):
    """依 pace 休息，讓顯示卡工作時間約為設定的比例。"""
    if pace < 1:
        if device == "cuda":
            torch.cuda.synchronize()  # 等這一步真的算完，才知道要休息多久
        time.sleep((time.monotonic() - started) * (1 / pace - 1))


def _save(data, path):
    """先寫暫存檔再換名，寫到一半關機也不會留下壞檔。"""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def _load_progress(path, signature, device):
    """讀回中斷時的進度；沒有、讀不了或設定不同都回傳 None（從頭訓練）。"""
    if not path.exists():
        return None
    try:
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved["signature"] == signature:
            return saved
        print("設定跟上次中斷時不同，從頭訓練", flush=True)
    except Exception as exc:  # 檔案損壞時 torch 會丟出多種例外
        print(f"進度檔讀不了（{type(exc).__name__}），從頭訓練", flush=True)
    return None


def _fit(name, model, step, train_set, val_set, path, epochs, batch_size, lr, patience, deadline, device, half=False,
         pace=1.0, refresh=None, inputs=""):
    """共用訓練迴圈：只保留驗證 loss 最低的權重，連續 patience 輪沒進步就停。

    half：在 GPU 上用 bfloat16 省時間與記憶體。只給第二階段用；第一階段要把顏色與邊緣還原到
    很準，bfloat16 在接近 1 的地方每格約差 0.004，所以維持 float32。
    pace：顯示卡工作時間的比例；0.6 表示每一步算完後休息，讓使用率約為六成，溫度與風扇聲較低。
    refresh：refresh(輪數) 回傳那一輪的新教材，張數必須固定；第一輪用 train_set。
    每輪結束都存進度，中斷後用相同設定再呼叫就會接續；inputs 是其他會影響訓練的內容（例如第一階段權重）。
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    train_loader = DataLoader(train_set, batch_size, shuffle=True)
    # 學習率慢慢降到接近 0：後期不再來回跳動，邊緣才會收斂到清楚
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(train_loader))
    val_loader = DataLoader(val_set, batch_size)
    best, stale, history, reason = float("inf"), 0, [], "epochs"
    progress = path.with_name(path.stem + "_progress.pt")
    signature = json.dumps([epochs, batch_size, lr, len(train_set), inputs, [[k, *v.shape] for k, v in model.state_dict().items()]])
    saved = _load_progress(progress, signature, device) if path.exists() else None
    if saved:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        best, stale, history = saved["best"], saved["stale"], saved["history"]
        print(f"[{name}] 從第 {len(history) + 1} 輪接續", flush=True)

    def run(batch):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=half and device == "cuda"):
            return step(*(t.to(device) for t in batch))

    for epoch in range(len(history) + 1, epochs + 1):
        if stale >= patience:
            break
        if refresh and epoch > 1:
            fresh = refresh(epoch)
            if len(fresh) != len(train_set):
                raise ValueError(f"每輪教材張數必須相同：{len(train_set)} → {len(fresh)}")
            train_loader = DataLoader(fresh, batch_size, shuffle=True)
        model.train()
        total = 0.0
        for batch in train_loader:
            started = time.monotonic()
            loss = run(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name} 第 {epoch} 輪 loss 變成 {loss.item()}，已停止；請降低學習率（--lr）")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.item() * len(batch[0])
            _rest(started, pace, device)
        model.eval()
        with torch.no_grad():
            val = sum(run(b).item() * len(b[0]) for b in val_loader) / len(val_set)
        history.append({"epoch": epoch, "train_loss": total / len(train_set), "val_loss": val})
        print(f"[{name}] epoch {epoch:3d}  train={total / len(train_set):.4f}  val={val:.4f}", flush=True)
        if val < best:
            best, stale = val, 0
            _save(model.state_dict(), path)
        else:
            stale += 1
        _save({"signature": signature, "model": model.state_dict(), "optimizer": opt.state_dict(),
               "schedule": schedule.state_dict(), "best": best, "stale": stale, "history": history}, progress)
        if stale >= patience:
            reason = "early_stopping"
            break
        if deadline and time.monotonic() > deadline:
            reason = "time_budget"
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return {"best_val": best, "epochs_run": len(history), "stop_reason": reason, "history": history}


def train(manifest, val_manifest, out_dir=DEFAULT_OUT_DIR, tokenizer_epochs=60, painter_epochs=60, batch_size=16,
          lr=3e-4, patience=10, max_seconds=0, seed=42, device=None,
          tokenizer_from=None, pace=1.0, redraw=None, painter_from=None, **overrides):
    """painter_epochs=0 只訓練第一階段；tokenizer_from 沿用驗收過的第一階段（設定也一併沿用）。

    redraw(輪數) 回傳 (uint8 圖片 tensor, 說明清單)：第二階段每輪改用新畫的圖，manifest 則是第一輪的教材。
    painter_from：從另一個完成的模型的第二階段權重開始練；文字表與第一階段必須相同。
    """
    if not 0 < pace <= 1:
        raise ValueError("pace 必須大於 0、不超過 1")
    cfg = {**DEFAULTS, **overrides}
    if tokenizer_from:
        kept = json.loads((Path(tokenizer_from) / "tokenizer.json").read_text(encoding="utf-8"))
        cfg.update({k: kept[k] for k in ("image_size", "downsample", "codebook_size", "code_dim", "channels")})
    if cfg["downsample"] not in (2, 4, 8, 16) or cfg["image_size"] % cfg["downsample"]:
        raise ValueError("downsample 必須是 2／4／8／16，且能整除 image_size")
    if cfg["dim"] % cfg["heads"] or cfg["channels"] % 8:
        raise ValueError("dim 必須能被 heads 整除，channels 必須是 8 的倍數")
    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists():
        raise FileExistsError(f"{out_dir} 已有模型，不覆蓋；請換一個 --out-dir")
    images, captions = load_manifest(manifest, cfg["image_size"])
    val_images, val_captions = load_manifest(val_manifest, cfg["image_size"])
    longest = max(map(len, captions + val_captions))
    if longest > cfg["max_text"]:
        raise ValueError(f"最長的說明有 {longest} 字，超過 max_text={cfg['max_text']}，請用 --max-text 調高")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    began = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    deadline = began + max_seconds if max_seconds else 0
    vocab = build_vocab(captions)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ImageTokenizer(cfg).to(device)
    if tokenizer_from:
        weights = (Path(tokenizer_from) / "tokenizer.pt").read_bytes()
        (out_dir / "tokenizer.pt").write_bytes(weights)
        tokenizer.load_state_dict(torch.load(out_dir / "tokenizer.pt", map_location=device, weights_only=True))
        tokenizer.eval()
        stage1 = {"reused_from": str(tokenizer_from)}
    else:
        stage1 = _fit("圖塊編碼", tokenizer, lambda x: tokenizer.loss(x.float() / 255), TensorDataset(images),
                      TensorDataset(val_images), out_dir / "tokenizer.pt", tokenizer_epochs, batch_size, lr, patience,
                      deadline, device, pace=pace)
    (out_dir / "tokenizer.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not painter_epochs:
        (out_dir / "tokenizer_progress.pt").unlink(missing_ok=True)
        return {"seconds": round(time.monotonic() - began, 1), "tokenizer": stage1}

    text, color_ids = encode_text(captions, vocab, cfg["max_text"]), []  # color_ids：畫形狀時看不到的字
    if cfg["split_color"]:
        images, colors = split_colors(images)
        val_images, _ = split_colors(val_images)
        palette, target = colors.unique(dim=0, return_inverse=True)
        if len(palette) > 64:
            raise ValueError(f"split_color 最多 64 種顏色，教材有 {len(palette)} 種")
        picker = ColorPicker(len(vocab) + 2, len(palette))
        color_loss = picker.fit(text, target)
        _save(picker.state_dict(), out_dir / "colors.pt")
        color_ids = picker.color_ids()
        print("講顏色的字（畫形狀時不看）：" + "".join(c for c, i in vocab.items() if i in color_ids), flush=True)

    def to_ids(batch):
        ids = []
        for part in batch.split(batch_size):
            started = time.monotonic()
            ids.append(tokenizer.encode(part.to(device).float() / 255).cpu())
            _rest(started, pace, device)
        return torch.cat(ids)

    def refresh(epoch):
        new_images, new_captions = redraw(epoch)
        if cfg["split_color"]:
            new_images, _ = split_colors(new_images)
        unknown = set("".join(new_captions)) - set(vocab)
        if unknown:
            raise ValueError(f"新教材有第一輪沒出現過的字：{'、'.join(sorted(unknown))}")
        return TensorDataset(hide(encode_text(new_captions, vocab, cfg["max_text"]), color_ids), to_ids(new_images))

    train_set = TensorDataset(hide(text, color_ids), to_ids(images))
    val_set = TensorDataset(hide(encode_text(val_captions, vocab, cfg["max_text"]), color_ids), to_ids(val_images))
    painter = PromptPainter(cfg, len(vocab) + 2).to(device)
    inputs = [hashlib.sha256((out_dir / "tokenizer.pt").read_bytes()).hexdigest()]
    if painter_from:
        painter_from = Path(painter_from)
        if json.loads((painter_from / "config.json").read_text(encoding="utf-8"))["vocab"] != vocab:
            raise ValueError(f"{painter_from} 的文字表跟這次的教材不同，不能接著練")
        if (painter_from / "tokenizer.pt").read_bytes() != (out_dir / "tokenizer.pt").read_bytes():
            raise ValueError(f"{painter_from} 的第一階段跟這次不同，圖塊編號對不上，不能接著練")
        painter.load_state_dict(torch.load(painter_from / "painter.pt", map_location=device, weights_only=True))
        inputs.append(hashlib.sha256((painter_from / "painter.pt").read_bytes()).hexdigest())
    stage2 = _fit("逐塊作畫", painter, painter.loss, train_set, val_set, out_dir / "painter.pt",
                  painter_epochs, batch_size, lr, patience, deadline, device, half=True,
                  pace=pace, refresh=refresh if redraw else None,
                  inputs=inputs)

    summary = {"device": device, "seconds": round(time.monotonic() - began, 1), "seed": seed,
               "parameters": sum(p.numel() for m in (tokenizer, painter) for p in m.parameters()),
               "codes_used": int(train_set.tensors[1].unique().numel()),
               "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
               "tokenizer": stage1, "painter": stage2}
    config = {"version": 1, "model": cfg, "vocab": vocab}
    if cfg["split_color"]:
        summary["color_loss"] = color_loss
        config["palette"], config["color_ids"] = palette.tolist(), color_ids
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # config 最後才寫：中途失敗的資料夾不會被當成可用模型
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("tokenizer", "painter"):  # 確定可用之後才刪進度檔，收尾時關機也不用重練
        (out_dir / f"{name}_progress.pt").unlink(missing_ok=True)
    return summary


def reconstruct(out_dir, manifest, save_to, limit=0, device=None):
    """驗收第一階段：把真圖編碼再還原存檔；還原不好就不必訓練第二階段。回傳給評分器用的 manifest。"""
    out_dir, save_to = Path(out_dir), Path(save_to)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer = ImageTokenizer(cfg)
    tokenizer.load_state_dict(torch.load(out_dir / "tokenizer.pt", map_location="cpu", weights_only=True))
    tokenizer.to(device).eval()
    images, captions = load_manifest(manifest, cfg["image_size"])
    step = max(1, len(images) // limit) if limit else 1
    images, captions = images[::step], captions[::step]
    save_to.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(images), 32):
        batch = images[start:start + 32].to(device).float() / 255
        for i, image in enumerate(tokenizer.decode(tokenizer.encode(batch)).cpu(), start):
            to_pil_image(image).save(save_to / f"{i:04d}.png")
            rows.append({"image": f"{i:04d}.png", "prompt": captions[i]})
    path = save_to / "samples.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ── 生圖 ─────────────────────────────────────────────────────────────────────

def is_trained(out_dir=DEFAULT_OUT_DIR):
    return all((Path(out_dir) / name).is_file() for name in ("config.json", "tokenizer.pt", "painter.pt"))


def load(out_dir=DEFAULT_OUT_DIR, device=None):
    out_dir = Path(out_dir)
    if not is_trained(out_dir):
        raise FileNotFoundError(f"直接生圖模型尚未訓練：{out_dir}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError(f"不支援的模型版本：{config.get('version')}")
    cfg, vocab = config["model"], config["vocab"]
    models = ImageTokenizer(cfg), PromptPainter(cfg, len(vocab) + 2)
    for model, name in zip(models, ("tokenizer.pt", "painter.pt")):
        model.load_state_dict(torch.load(out_dir / name, map_location="cpu", weights_only=True))
        model.to(device).eval()
    return *models, cfg, vocab


def generate(prompts, out_dir=DEFAULT_OUT_DIR, save_to=None, seed=42, temperature=0.85, top_k=8, guidance=1.5,
             device=None):
    """每個提示詞各生一張圖。沒看過的字會直接報錯，不會假裝看懂後亂畫。"""
    prompts = [p.strip() for p in prompts]
    if not prompts or not all(prompts):
        raise ValueError("提示詞不可空白")
    if top_k < 1:
        raise ValueError("top_k 至少要 1")
    tokenizer, painter, cfg, vocab = load(out_dir, device)
    for prompt in prompts:
        unknown = sorted(set(prompt) - set(vocab))
        if unknown:
            raise ValueError(f"模型沒學過這些字：{'、'.join(unknown)}（提示詞：{prompt}）")
        if len(prompt) > cfg["max_text"]:
            raise ValueError(f"提示詞超過 {cfg['max_text']} 字：{prompt}")
    text = encode_text(prompts, vocab, cfg["max_text"]).to(painter.pos.device)
    config = json.loads((Path(out_dir) / "config.json").read_text(encoding="utf-8"))
    seen = hide(text.cpu(), config.get("color_ids", [])).to(text.device)
    images = tokenizer.decode(painter.paint(seen, [seed] * len(prompts), temperature, top_k, guidance)).cpu()
    files = ["tokenizer.pt", "painter.pt"]
    if cfg.get("split_color"):
        palette = torch.tensor(config["palette"])
        picker = ColorPicker(len(vocab) + 2, len(palette))
        picker.load_state_dict(torch.load(Path(out_dir) / "colors.pt", map_location="cpu", weights_only=True))
        images = tint(images, palette[picker.pick(text.cpu(), [seed] * len(prompts))])
        files.append("colors.pt")

    save_to = Path(save_to) if save_to else Path(out_dir) / "samples" / uuid.uuid4().hex[:12]
    save_to.mkdir(parents=True, exist_ok=True)
    paths, samples = [], []
    for i, (prompt, image) in enumerate(zip(prompts, images)):
        path = save_to / f"sample_{i:03d}.png"
        to_pil_image(image).save(path)
        paths.append(path)
        samples.append({"image": path.name, "prompt": prompt, "seed": seed})
    weights = {n: hashlib.sha256((Path(out_dir) / n).read_bytes()).hexdigest() for n in files}
    # 格式可直接交給 shapes_score.py 評分
    (save_to / "samples.json").write_text(json.dumps(
        {"method": "autoregressive image tokens (no diffusion)", "temperature": temperature, "top_k": top_k,
         "guidance": guidance, "weights_sha256": weights, "samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return paths


def main():
    parser = argparse.ArgumentParser(description="直接生圖（非擴散）：訓練或生圖")
    parser.add_argument("--train", type=Path, metavar="MANIFEST")
    parser.add_argument("--val", type=Path, metavar="MANIFEST")
    parser.add_argument("--generate", nargs="+", metavar="提示詞")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--save-to", type=Path)
    parser.add_argument("--reconstruct", type=Path, metavar="MANIFEST", help="驗收第一階段：還原真圖到 --save-to")
    parser.add_argument("--limit", type=int, default=0, help="--reconstruct 最多抽幾張，0＝全部")
    parser.add_argument("--tokenizer-from", type=Path, metavar="DIR", help="沿用已驗收的第一階段")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=1.5)
    parser.add_argument("--tokenizer-epochs", type=int, default=60)
    parser.add_argument("--painter-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=0, help="兩階段合計的時間上限，0＝不限")
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", **({"action": argparse.BooleanOptionalAction} if isinstance(value, bool) else {"type": type(value)}), default=value)
    args = parser.parse_args()
    if sum(map(bool, (args.train, args.generate, args.reconstruct))) != 1:
        parser.error("請在 --train、--reconstruct 與 --generate 之中選一個")
    try:
        if args.reconstruct:
            if not args.save_to:
                parser.error("--reconstruct 需要搭配 --save-to")
            print(f"寫入：{reconstruct(args.out_dir, args.reconstruct, args.save_to, args.limit)}")
            return
        if args.generate:
            for path in generate(args.generate, args.out_dir, args.save_to, args.seed, args.temperature, args.top_k,
                                 args.guidance):
                print(f"寫入：{path}")
            return
        if not args.val:
            parser.error("--train 需要搭配 --val（驗證用 manifest）")
        summary = train(args.train, args.val, args.out_dir, args.tokenizer_epochs, args.painter_epochs,
                        args.batch_size, args.lr, args.patience, args.max_seconds, args.seed,
                        tokenizer_from=args.tokenizer_from,
                        **{name: getattr(args, name) for name in DEFAULTS})
        print(f"完成：{summary['seconds']} 秒" + (
            f"，{summary['parameters']:,} 個參數，用到 {summary['codes_used']} 種圖塊" if "painter" in summary else "（只有第一階段）"))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"錯誤：{exc}\n")


if __name__ == "__main__":
    main()
