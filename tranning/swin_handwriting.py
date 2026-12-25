"""中英文手寫辨識：把一張手寫段落照片讀成文字。全部從零訓練，不載入預訓練權重（Rule 06）。

流程：照片 → 去陰影、轉正 → 切成一行一行 → Swin Transformer 逐行辨識（CTC）→ 接回段落。

跟 OCR.py（CRNN，固定 32x128，適合招牌短字）的差別：
- 圖片寬度不固定，整行長句不會被壓扁或裁掉。
- 骨幹是 Swin，寬度方向保留 1/4 解析度，英文連寫的窄字母也有足夠的時間步。
- 訓練時會把兩行接成一行（--mix），讓模型看過中英混寫的句子。
- 輸出除了文字，還有每個字的信心分數與候選字，讓後面的錯字修正／語意理解可以使用。

用法（資料準備見 handwriting_data.py）：
    python tranning/swin_handwriting.py \
        --train data/handwriting/iam/train.json data/handwriting/casia/train.json data/handwriting/tc/train.json \
        --val data/handwriting/iam/val.json data/handwriting/casia/val.json data/handwriting/tc/val.json
    # 比較 CNN＋Swin：同樣的資料與參數，只多 --stem conv，並換一個 --out-dir
    python tranning/swin_handwriting.py --resume            # 中斷後接續
    python tranning/swin_handwriting.py --evaluate data/handwriting/iam/test.json
    python tranning/swin_handwriting.py --read page.jpg     # 讀整頁；--json 輸出候選字
"""

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler

from OCR import BLANK, _edit_distance
from swin_detect import warmup_cosine
from swin_transformer import SwinBackbone, SwinConfig

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "swin_handwriting_runs"
HEIGHT = 64          # 每一行縮放後的高度
MAX_WIDTH = 1600     # 訓練時超過就水平壓縮，避免單張圖吃光顯存
READ_MAX_WIDTH = 8000  # 推論一次只有一行，放寬上限，長句才不會被壓扁
PRESETS = {
    "tiny": dict(embed_dim=32, depths=(2, 2, 2, 2), num_heads=(2, 4, 8, 8)),
    "small": dict(embed_dim=64, depths=(2, 2, 6, 2), num_heads=(2, 4, 8, 16)),
}
# 高 64 的圖在四個 stage 的特徵高度是 16、8、4、2；寬度一直保持 1/4
LINE_LAYOUT = dict(in_channels=1, windows=((8, 8), (8, 8), (4, 16), (2, 32)), merges=((2, 1),) * 3)


# ---------------------------------------------------------------- 影像前處理

def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:   # 透明背景當作白紙
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return np.array(image.convert("L"))


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """除以估計出來的紙張亮度，去掉陰影；深底淺字會先反相成白底黑字。"""
    if np.median(gray) < 110:
        gray = 255 - gray
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) if min(gray.shape) > 200 else gray
    size = max(3, min(small.shape) // 8) | 1
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((size, size), np.uint8)), min(size, 255))
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(paper, 1), scale=255)


def normalize_line(gray: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """拉開對比並縮放到固定高度，寬度照比例。訓練與推論共用同一個函式。"""
    low, high = np.percentile(gray, (1, 95))
    if high - low > 20:
        gray = np.clip((gray.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    return cv2.resize(gray, (scaled_width(*gray.shape[::-1], max_width), HEIGHT), interpolation=cv2.INTER_AREA)


def scaled_width(w: int, h: int, max_width: int = MAX_WIDTH) -> int:
    return min(max_width, max(8, round(w * HEIGHT / h)))


def augment(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """筆畫粗細、傾斜、深淺、模糊、雜訊。不翻轉：文字有方向性。"""
    if rng.random() < 0.3:
        kernel = np.ones((2, 2), np.uint8)
        image = cv2.erode(image, kernel) if rng.random() < 0.5 else cv2.dilate(image, kernel)
    if rng.random() < 0.5:
        h, w = image.shape
        shear, scale = rng.uniform(-0.25, 0.25), rng.uniform(0.85, 1.0)
        matrix = np.float32([[1, shear, -shear * h / 2],
                             [rng.uniform(-3, 3) / w, scale, h * (1 - scale) * rng.random()]])
        image = cv2.warpAffine(image, matrix, (w, h), borderValue=255)
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    contrast = rng.uniform(0.6, 1.0)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 8), image.shape)
    return np.clip(255 - (255 - image.astype(np.float32)) * contrast + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 資料集

def load_manifests(paths: list[Path]) -> list[dict]:
    """合併多份 manifest，圖片路徑各自以 manifest 所在資料夾為準。"""
    records = []
    for path in map(Path, paths):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if not row.get("text", "").strip():
                raise ValueError(f"{path} 有一筆沒有文字：{row}")
            image = path.parent / row["image"]
            with Image.open(image) as opened:        # 只讀檔頭，順便確認檔案存在
                width = scaled_width(*opened.size)
            records.append({"image": image, "text": row["text"], "width": width,
                            "source": row.get("source", path.parent.name)})
    if not records:
        raise ValueError(f"manifest 是空的：{paths}")
    return records


def _plain(text: str) -> str:
    """比對用：忽略空白與大小寫。"""
    return re.sub(r"\s+", "", text).lower()


class SeenText:
    """判斷一行文字在訓練集裡有沒有看過，避免把「背過的句子」當成辨識能力。

    只比整行不夠：CASIA 是很多人抄同一批文章，換行位置不同，整行就不相等。
    所以只要有一段連續文字（中文 10 字、英文 20 個字母）出現過就算看過；更短的行則比對整行內容。
    """

    def __init__(self, texts):
        self.texts = sorted({_plain(t) for t in texts})
        self.joined = "\n".join(self.texts)
        self.pieces = {t[i:i + n] for t in self.texts for n in (10, 20) for i in range(len(t) - n + 1)}

    def __contains__(self, text: str) -> bool:
        text = _plain(text)
        size = 20 if text.isascii() else 10
        if len(text) < size:
            return text in self.joined
        return any(text[i:i + size] in self.pieces for i in range(len(text) - size + 1))


def held_out_texts(val_manifests: list[Path]) -> set[str]:
    """驗證集的文字，加上同資料夾的 test.json（有的話）。"""
    paths = {Path(p) for p in val_manifests}
    paths |= {p.parent / "test.json" for p in paths if (p.parent / "test.json").exists()}
    return {_plain(row["text"]) for p in paths for row in json.loads(p.read_text(encoding="utf-8"))}


def needed_steps(text: str) -> int:
    """CTC 至少需要的時間步：每個字一步，連續相同的字中間還要一個空白。"""
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


class LineDataset(Dataset):
    """索引是 (i, j)：j 不是 None 時把第 j 行接在第 i 行後面。"""

    def __init__(self, records: list[dict], charset: list[str], train: bool):
        self.records, self.train = records, train
        self.index = {c: i + 1 for i, c in enumerate(charset)}

    def _line(self, i):
        return normalize_line(load_gray(self.records[i]["image"]))

    def __getitem__(self, pair):
        i, j = pair
        image, text = self._line(i), self.records[i]["text"]
        if j is not None:
            gap = np.full((HEIGHT, 16), 255, np.uint8)
            image, text = np.concatenate([image, gap, self._line(j)], 1), f"{text} {self.records[j]['text']}"
        if self.train:
            image = augment(image, random.Random(int(torch.randint(2 ** 31, (1,)))))
        # 訓練集沒出現過的字無法輸出，只從 CTC 標籤移除；計算錯誤率時仍用完整文字，會算成錯
        label = [self.index[c] for c in text if c in self.index]
        return image, label, text, self.records[i]["source"]


def to_batch(images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """右側補白到同寬，回傳 (B,1,H,W) 與每張實際寬度。值域 0（紙）~1（墨水）。"""
    widths = [im.shape[1] for im in images]
    batch = np.full((len(images), HEIGHT, max(widths)), 255, np.uint8)
    for row, im in zip(batch, images):
        row[:, :im.shape[1]] = im
    return 1 - torch.from_numpy(batch).float().unsqueeze(1) / 255, torch.tensor(widths)


def collate(batch):
    images, labels, texts, sources = zip(*batch)
    x, widths = to_batch(images)
    return (x, widths, torch.tensor([c for l in labels for c in l], dtype=torch.long),
            torch.tensor([len(l) for l in labels]), texts, sources)


class WidthBatches(Sampler):
    """寬度相近的放同一批，並限制每批「張數 x 最寬」的像素總寬，顯存用量才穩定。"""

    def __init__(self, records, max_batch: int, budget: int, train: bool, mix: float = 0.0):
        self.records, self.max_batch, self.budget = records, max_batch, budget
        self.train, self.mix = train, mix
        self.batches = self._plan()

    def _plan(self):
        n = len(self.records)
        width = [r["width"] for r in self.records]
        items = []
        for i in range(n):
            j = random.randrange(n) if self.train and random.random() < self.mix else None
            total = width[i] + (16 + width[j] if j is not None else 0)
            items.append((total, i, j) if total <= MAX_WIDTH else (width[i], i, None))
        # 排序時加一點亂數，讓每個 epoch 的分組不同
        items.sort(key=lambda t: t[0] * (random.uniform(0.9, 1.1) if self.train else 1))
        batches, current, widest = [], [], 0
        for total, i, j in items:
            widest_next = max(widest, total)
            if current and (len(current) == self.max_batch or widest_next * (len(current) + 1) > self.budget):
                batches.append(current)
                current, widest_next = [], total
            current.append((i, j))
            widest = widest_next
        batches.append(current)
        if self.train:
            random.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self.batches
        if self.train:
            self.batches = self._plan()

    def __len__(self):
        return len(self.batches)


# ---------------------------------------------------------------- 模型

class SwinLineRecognizer(nn.Module):
    def __init__(self, num_chars: int, cfg: SwinConfig, dropout: float = 0.1):
        super().__init__()
        self.backbone = SwinBackbone(cfg)
        dim = cfg.out_dims[-1]
        rows = HEIGHT // cfg.patch_size
        for stride, _ in cfg.merges:
            rows //= stride
        self.neck = nn.Sequential(nn.Linear(dim * rows, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.head = nn.Linear(dim, num_chars + 1)      # +1 是 CTC 的空白

    def forward(self, images, widths):
        """回傳 (N, T, 類別) 的 log 機率與每張圖有效的時間步。"""
        x = self.backbone(images, widths)[-1]           # (N, C, 2, T)
        logits = self.head(self.neck(x.flatten(1, 2).transpose(1, 2)))
        lengths = torch.div(widths + self.backbone.cfg.patch_size - 1, self.backbone.cfg.patch_size,
                            rounding_mode="floor")
        return logits.float().log_softmax(-1), lengths


def decode(log_probs: torch.Tensor, charset: list[str], alternatives: int = 3) -> list[dict]:
    """CTC greedy 解碼一行，附每個字的信心與候選字。"""
    probs = log_probs.exp()
    best, ids = probs.max(-1)
    best, ids = best.tolist(), ids.tolist()
    chars, start = [], 0
    while start < len(ids):
        end = start
        while end < len(ids) and ids[end] == ids[start]:
            end += 1
        if ids[start] != BLANK:
            peak = max(range(start, end), key=best.__getitem__)
            ranked = probs[peak].topk(min(alternatives + 2, probs.shape[-1]))
            options = [[charset[i - 1], round(p, 4)] for p, i in zip(ranked.values.tolist(), ranked.indices.tolist())
                       if i not in (BLANK, ids[start])]
            chars.append({"char": charset[ids[start] - 1], "confidence": round(best[peak], 4),
                          "alternatives": options[:alternatives]})
        start = end
    return chars


# ---------------------------------------------------------------- 訓練／評估

@torch.no_grad()
def evaluate(model, records, charset, batch_size: int, budget: int, device: str,
             seen: SeenText | None = None) -> dict:
    """字元錯誤率（總編輯距離 / 總字數），依資料來源分開統計，中英文互不掩蓋。
    給 seen 時，再分成訓練時看過（seen）與沒看過（unseen）的文字。
    """
    model.eval()
    loader = DataLoader(LineDataset(records, charset, False), collate_fn=collate,
                        batch_sampler=WidthBatches(records, batch_size, budget, False))
    errors, totals, lines, examples = defaultdict(int), defaultdict(int), defaultdict(int), []
    for images, widths, _, _, texts, sources in loader:
        with torch.autocast("cuda", enabled=device.startswith("cuda")):
            log_probs, lengths = model(images.to(device), widths.to(device))
        for row, length, text, source in zip(log_probs.cpu(), lengths.tolist(), texts, sources):
            predicted = "".join(c["char"] for c in decode(row[:length], charset, 0))
            distance = _edit_distance(predicted, text)
            groups = [(source,)]
            if seen is not None:
                groups.append((source, "seen" if text in seen else "unseen"))
            for group in groups:
                errors[group] += distance
                totals[group] += len(text)
                lines[group] += 1
            if len(examples) < 3:
                examples.append((text, predicted))
    sources = [g for g in totals if len(g) == 1]
    result = {"cer": sum(errors[g] for g in sources) / sum(totals[g] for g in sources),
              "by_source": {g[0]: errors[g] / totals[g] for g in sources}, "examples": examples}
    if seen is not None:
        result["by_seen"] = {source: {k: {"cer": errors[source, k] / totals[source, k], "lines": lines[source, k]}
                                      for k in ("seen", "unseen") if (source, k) in totals}
                             for (source,) in sources}
    return result


def describe(result: dict) -> str:
    """`iam=0.120（看過 0.050／30 行，沒看過 0.150／900 行）`"""
    parts = []
    for source, cer in sorted(result["by_source"].items()):
        groups = result.get("by_seen", {}).get(source, {})
        detail = "，".join(f"{'看過' if k == 'seen' else '沒看過'} {v['cer']:.3f}／{v['lines']} 行"
                          for k, v in groups.items())
        parts.append(f"{source}={cer:.3f}" + (f"（{detail}）" if detail else ""))
    return "  ".join(parts)


def _save(path: Path, data: dict) -> None:
    """先寫暫存檔再取代，存檔途中當機不會毀掉上一份 checkpoint。"""
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def train(train_manifests: list[Path], val_manifests: list[Path], out_dir: Path = DEFAULT_OUT_DIR,
          preset: str = "small", epochs: int = 60, batch_size: int = 32, budget: int = 16000, lr: float = 5e-4,
          mix: float = 0.2, workers: int = 0, grad_checkpoint: bool = False, resume: bool = False,
          init_from: Path | None = None, device: str | None = None, stem: str = "patch") -> list[dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    last = None
    if resume:
        last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
        settings = last["settings"]          # 接續時一律沿用原本的設定
    else:
        settings = {"train": [str(Path(p).resolve()) for p in train_manifests],
                    "val": [str(Path(p).resolve()) for p in val_manifests],
                    "preset": preset, "stem": stem, "epochs": epochs, "batch_size": batch_size, "budget": budget, "lr": lr,
                    "mix": mix, "grad_checkpoint": grad_checkpoint}
    s = settings
    records, val_records = load_manifests(s["train"]), load_manifests(s["val"])
    held = held_out_texts(s["val"])
    kept = [r for r in records if _plain(r["text"]) not in held]
    if len(kept) < len(records):
        print(f"移除 {len(records) - len(kept)}/{len(records)} 行訓練資料：文字與驗證／測試集完全相同")
    if not kept:
        raise ValueError("訓練資料的文字全部都出現在驗證／測試集，移除後沒有資料可以訓練")
    records = kept
    fits = [r for r in records if needed_steps(r["text"]) <= -(-r["width"] // 4)]
    if len(fits) < len(records):
        print(f"略過 {len(records) - len(fits)} 行：文字太長，圖片寬度不夠 CTC 對齊")
    if not fits:
        raise ValueError("沒有可以訓練的資料")
    records = fits
    seen = SeenText(r["text"] for r in records)
    charset = last["charset"] if last else sorted({c for r in records for c in r["text"]} | {" "})
    unseen = {c for r in val_records for c in r["text"]} - set(charset)
    if unseen:
        print(f"驗證集有 {len(unseen)} 個字沒在訓練集出現，一定會認錯：{''.join(sorted(unseen))[:40]}")

    cfg = SwinConfig(**PRESETS[s["preset"]], **LINE_LAYOUT, stem=s.get("stem", "patch"),
                     grad_checkpoint=s["grad_checkpoint"])
    model = SwinLineRecognizer(len(charset), cfg).to(device)
    if init_from and not resume:
        load_partial(model, charset, Path(init_from))
    batches = WidthBatches(records, s["batch_size"], s["budget"], True, s["mix"])
    loader = DataLoader(LineDataset(records, charset, True), batch_sampler=batches, collate_fn=collate,
                        num_workers=workers, pin_memory=device.startswith("cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=0.05)
    scheduler = warmup_cosine(optimizer, s["epochs"] * len(batches))
    amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best = [], float("inf")
    if last:
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        scaler.load_state_dict(last["scaler"])
        history = last["history"]
        best = min(h["val_cer"] for h in history)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 留給 --evaluate 判斷測試句子有沒有在訓練時看過
    (out_dir / "train_texts.json").write_text(json.dumps(seen.texts, ensure_ascii=False), encoding="utf-8")
    print(f"{device}｜{len(records)} 行訓練／{len(val_records)} 行驗證｜{len(charset)} 個字｜"
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M 參數", flush=True)

    for epoch in range(len(history) + 1, s["epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        for images, widths, targets, target_lengths, _, _ in loader:
            with torch.autocast("cuda", enabled=amp):
                log_probs, lengths = model(images.to(device), widths.to(device))
            loss = criterion(log_probs.transpose(0, 1), targets.to(device), lengths, target_lengths.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"epoch {epoch} 的 loss 變成 {loss.item()}，請降低 --lr 後用 --resume 接續")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(images)
            count += len(images)
        result = evaluate(model, val_records, charset, s["batch_size"], s["budget"], device, seen)
        history.append({"epoch": epoch, "train_loss": total / count, "val_cer": result["cer"],
                        "by_source": result["by_source"], "by_seen": result["by_seen"]})
        print(f"epoch {epoch:3d}  train_loss={total / count:.4f}  val_CER={result['cer']:.3f}  {describe(result)}", flush=True)
        if epoch == 1 or epoch % 5 == 0:
            for text, predicted in result["examples"][:2]:
                print(f"    正確：{text}\n    辨識：{predicted}", flush=True)
        core = {"model": model.state_dict(), "config": asdict(cfg), "charset": charset}
        if result["cer"] < best:
            best = result["cer"]
            _save(out_dir / "best_model.pt", core)
        _save(out_dir / "last.pt", {**core, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                    "scaler": scaler.state_dict(), "history": history, "settings": settings})
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return history


def load_partial(model: SwinLineRecognizer, charset: list[str], checkpoint: Path) -> None:
    """從另一個自己訓練的 checkpoint 起步（例如先練合成字、再練真實手寫），字表可以不同。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if SwinConfig(**saved["config"]) != model.backbone.cfg:
        raise ValueError(f"{checkpoint} 的模型架構不同（--preset 或 --stem），不能拿來起步")
    state, own = saved["model"], model.state_dict()
    old = {c: i + 1 for i, c in enumerate(saved["charset"])}
    pairs = [(0, 0)] + [(i + 1, old[c]) for i, c in enumerate(charset) if c in old]
    new_rows, old_rows = map(list, zip(*pairs))
    for key in ("head.weight", "head.bias"):
        merged = own[key].cpu().clone()
        merged[new_rows] = state[key][old_rows]
        state[key] = merged
    model.load_state_dict(state)
    print(f"沿用 {checkpoint}，{len(pairs) - 1}/{len(charset)} 個字已學過")


# ---------------------------------------------------------------- 整頁

def _rotate(image: np.ndarray, angle: float, fill: int, flags=cv2.INTER_LINEAR) -> np.ndarray:
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[:, 2] += (nw - w) / 2, (nh - h) / 2
    return cv2.warpAffine(image, matrix, (nw, nh), flags=flags, borderValue=fill)


def _ink(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """二值化成墨水遮罩，並移除作業紙的格線與孤立雜點。
    回傳 (擦掉格線的灰階圖, 墨水遮罩)；空白頁回傳 None。
    """
    paper = float(np.median(gray))
    noise = 1.4826 * float(np.median(np.abs(gray - paper)))
    # 跟紙張本身的雜訊比，而不是用固定的深淺，淡鉛筆字才不會被當成白紙
    if paper - np.percentile(gray, 0.05) < max(20, 6 * noise):
        return None
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cutoff = min(threshold + 1, paper - max(12, 3 * noise))
    ink = (gray < cutoff).astype(np.uint8)
    # 橫線直線要先一起找出來再擦掉：先擦橫線會把直線切成短段，就認不出是格線了
    rules = [cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
             for shape in ((1, max(40, ink.shape[1] // 4)), (max(40, ink.shape[0] // 4), 1))]
    rule = rules[0] | rules[1]
    if rule.any():
        # 明顯比格線深的是跨過格線的筆畫，要留著，否則一行字會被格線切成兩行
        stroke = gray < np.median(gray[rule > 0]) - 40
        rule = cv2.dilate(rule, np.ones((3, 3), np.uint8)) & ~stroke
        gray = cv2.inpaint(gray, rule, 3, cv2.INPAINT_TELEA)
        ink = (gray < cutoff).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 6
    keep[0] = False
    return gray, keep[labels].astype(np.uint8)


def _skew(ink: np.ndarray) -> float:
    """在 ±10 度內找出讓「列投影」起伏最大的角度，也就是文字行最水平的角度。"""
    scale = min(1.0, 600 / max(ink.shape))
    small = cv2.resize(ink * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def score(angle):
        rows = _rotate(small, angle, 0).sum(1, dtype=np.float64)
        return float((np.diff(rows) ** 2).sum())

    coarse = max(np.arange(-10, 10.5, 1.0), key=score)
    angle = max(np.arange(coarse - 1, coarse + 1.01, 0.25), key=score)
    return float(angle) if abs(angle) >= 0.5 and score(angle) > 1.1 * score(0) else 0.0


def _runs(flags: np.ndarray) -> list[list[int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return edges.reshape(-1, 2).tolist()


def segment_lines(gray: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """整頁 → (轉正後的灰階圖, 每一行的 (x1, y1, x2, y2))，由上到下。空白頁回傳空清單。"""
    if min(gray.shape) < 8:
        raise ValueError(f"圖片太小：{gray.shape[1]}x{gray.shape[0]}")
    # 手機照片常有 1200 萬像素，切行用不到，先縮小
    scale = min(1.0, 2400 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = flatten_background(gray)
    found = _ink(gray)
    if found is None:
        return gray, []
    gray, ink = found
    if angle := _skew(ink):
        gray, ink = _rotate(gray, angle, 255), _rotate(ink, angle, 0, cv2.INTER_NEAREST)
    profile = ink.sum(1).astype(np.float32)
    if profile.max() < 3:
        return gray, []
    runs = _runs(profile > max(1.0, 0.04 * np.percentile(profile[profile > 0], 90)))
    height = float(np.median([b - a for a, b in runs if b - a >= 0.4 * max(b - a for a, b in runs)]))
    # 所有行都黏在一起時，區塊高度不等於行高，改用單一筆畫連通塊的高度當上限
    parts = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:, cv2.CC_STAT_HEIGHT]
    height = min(height, 1.3 * float(np.percentile(parts, 90)))

    # 上下行的筆畫相連時投影不會歸零，過高的區塊從最稀疏的地方切開
    pieces = []
    while runs:
        a, b = runs.pop()
        smooth = cv2.GaussianBlur(profile[a:b, None], (1, max(3, int(height * 0.3) | 1)), 0)[:, 0]
        margin = int(height * 0.5)
        if b - a > 1.7 * height and b - a > 2 * margin:
            cut = margin + int(smooth[margin:b - a - margin].argmin())
            if smooth[cut] < 0.5 * smooth.max():
                runs += [[a, a + cut], [a + cut, b]]
                continue
        pieces.append([a, b])
    pieces.sort()

    # 太矮的碎片（i 的點、標點、筆畫）併入距離最近的行
    lines = [p for p in pieces if p[1] - p[0] >= 0.4 * height]
    for a, b in pieces:
        if b - a >= 0.4 * height:
            continue
        near = min(lines, key=lambda l: max(l[0] - b, a - l[1]))
        distance = max(near[0] - b, a - near[1])
        widest = max(r - l for row in ink[a:b] for l, r in _runs(row))
        if distance >= 0.4 * height and widest >= 0.5 * height:
            # 離其他行夠遠、又有一筆夠寬的橫畫：是只有「一」這類扁字的一行
            middle = (a + b) / 2
            lines.append([max(0, int(middle - height / 2)), min(len(profile), int(middle + height / 2))])
        elif distance < 0.8 * height:                 # g、y 的尾巴等
            near[0], near[1] = min(near[0], a), max(near[1], b)
    lines.sort()

    boxes = []
    for a, b in lines:
        columns = np.flatnonzero(ink[a:b].any(0))
        if len(columns):
            pad = max(3, round((b - a) * 0.12))
            boxes.append((max(0, int(columns[0]) - pad), max(0, a - pad),
                          min(gray.shape[1], int(columns[-1]) + 1 + pad), min(gray.shape[0], b + pad)))
    return gray, boxes


def join_lines(lines: list[str]) -> str:
    """把換行接回段落：中文直接相連，英文補空格，行尾連字號的英文單字接起來。"""
    text = ""
    for line in filter(None, (l.strip() for l in lines)):
        if re.search(r"[A-Za-z]-$", text) and re.match(r"[a-z]", line):
            text = text[:-1] + line
        elif text and text[-1].isascii() and line[0].isascii():
            text += " " + line
        else:
            text += line
    return text


_loaded: dict = {}


def load(out_dir: Path = DEFAULT_OUT_DIR, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(out_dir) / "best_model.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，請先執行 swin_handwriting.py --train 訓練")
    key = (str(path.resolve()), path.stat().st_mtime_ns, device)      # 重新訓練後會自動換新模型
    if key not in _loaded:
        saved = torch.load(path, map_location=device, weights_only=True)
        model = SwinLineRecognizer(len(saved["charset"]), SwinConfig(**saved["config"])).to(device).eval()
        model.load_state_dict(saved["model"])
        _loaded.clear()
        _loaded[key] = model, saved["charset"]
    return _loaded[key]


def read_page(image: Path | np.ndarray, out_dir: Path = DEFAULT_OUT_DIR, device: str | None = None,
              single_line: bool = False) -> dict:
    """讀整頁手寫。回傳：
    {"text": 段落文字,
     "lines": [{"text", "confidence", "box": [x1,y1,x2,y2]（轉正後的頁面座標）,
                "chars": [{"char", "confidence", "alternatives": [[字, 機率], ...]}]}]}
    chars 是給錯字修正／語意理解用的介面：信心低的位置可以從候選字裡挑通順的。
    """
    model, charset = load(out_dir, device)
    gray = load_gray(image) if not isinstance(image, np.ndarray) else image
    if single_line:
        gray, boxes = flatten_background(gray), [(0, 0, gray.shape[1], gray.shape[0])]
    else:
        gray, boxes = segment_lines(gray)
    lines = []
    target = next(model.parameters()).device
    for x1, y1, x2, y2 in boxes:
        images, widths = to_batch([normalize_line(gray[y1:y2, x1:x2], READ_MAX_WIDTH)])
        with torch.no_grad():
            log_probs, _ = model(images.to(target), widths.to(target))
        chars = decode(log_probs[0].cpu(), charset)
        if chars:
            lines.append({"text": "".join(c["char"] for c in chars), "box": [x1, y1, x2, y2],
                          "confidence": round(sum(c["confidence"] for c in chars) / len(chars), 4), "chars": chars})
    return {"text": join_lines([l["text"] for l in lines]), "lines": lines}


def main():
    parser = argparse.ArgumentParser(description="中英文手寫辨識（Swin Transformer + CTC，從零訓練）")
    parser.add_argument("--train", type=Path, nargs="+", metavar="MANIFEST")
    parser.add_argument("--val", type=Path, nargs="+", metavar="MANIFEST")
    parser.add_argument("--resume", action="store_true", help="從 --out-dir 的 last.pt 接續，沿用原設定")
    parser.add_argument("--init-from", type=Path, help="從自己訓練過的 best_model.pt 起步，字表可以不同")
    parser.add_argument("--evaluate", type=Path, nargs="+", metavar="MANIFEST")
    parser.add_argument("--read", type=Path, metavar="IMAGE")
    parser.add_argument("--single-line", action="store_true", help="圖片只有一行，不做切行")
    parser.add_argument("--json", action="store_true", help="輸出每個字的信心與候選字")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preset", choices=PRESETS, default="small")
    parser.add_argument("--stem", choices=("patch", "conv"), default="patch",
                        help="patch = 原版 Swin；conv = CNN 前端＋Swin")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--budget", type=int, default=16000, help="每批像素總寬上限；顯存不足就調小")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mix", type=float, default=0.2, help="把兩行接成一行的機率（中英混寫）")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--grad-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.resume or args.train:
        if args.train and not args.val:
            parser.error("--train 需要搭配 --val")
        train(args.train, args.val, args.out_dir, args.preset, args.epochs, args.batch_size, args.budget, args.lr,
              args.mix, args.workers, args.grad_checkpoint, args.resume, args.init_from, stem=args.stem)
    elif args.evaluate:
        model, charset = load(args.out_dir)
        texts = args.out_dir / "train_texts.json"
        seen = SeenText(json.loads(texts.read_text(encoding="utf-8"))) if texts.exists() else None
        result = evaluate(model, load_manifests(args.evaluate), charset, args.batch_size, args.budget,
                          str(next(model.parameters()).device), seen)
        print(f"CER={result['cer']:.4f}  {describe(result)}")
        if seen is None:
            print(f"找不到 {texts}，無法區分訓練時看過與沒看過的文字")
        for text, predicted in result["examples"]:
            print(f"正確：{text}\n辨識：{predicted}")
    elif args.read:
        result = read_page(args.read, args.out_dir, single_line=args.single_line)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["text"])
    else:
        parser.error("請指定 --train、--resume、--evaluate 或 --read")


if __name__ == "__main__":
    main()
