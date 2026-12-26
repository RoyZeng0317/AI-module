"""Swin Transformer 物件偵測：Swin 骨幹 + FPN + anchor-free（FCOS 式）偵測頭，全部從零訓練。

回答「圖裡有什麼、在哪裡」。資料格式沿用專案既有的 YOLO data.yaml
（images/ 與 labels/ 平行放，label 每行 `class cx cy w h`，皆為 0~1），
所以 yolo_custom.py、pcb_dataset_prep.py 等產生的資料集可以直接拿來訓練。

用法：
    python tranning/yolo_custom.py --make-data tranning/yolo_data --n 200
    python tranning/swin_detect.py --train tranning/yolo_data/data.yaml --img-size 320 --epochs 50
    python tranning/swin_detect.py --detect photo.jpg

沒有預訓練權重，所以真實照片需要比 YOLO 微調多很多的資料與 epoch。
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms, box_iou, generalized_box_iou_loss, nms, sigmoid_focal_loss

from train_utils import Progress, open_image, positive_int, run_cli
from swin_transformer import SwinBackbone, SwinConfig

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "swin_detect_runs"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STRIDES = (8, 16, 32)
# 每一層負責的物件大小（框中心到最遠邊的距離，像素）
SIZE_RANGES = ((0, 64), (64, 128), (128, math.inf))
PRESETS = {
    "tiny": dict(embed_dim=48, depths=(2, 2, 4, 2), num_heads=(2, 4, 8, 16)),
    "small": dict(embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24)),
}


# ---------------------------------------------------------------- 資料

def read_data_yaml(path: Path) -> tuple[Path, dict, list[str]]:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"{path} 不是有效的 YOLO data.yaml（缺少 names）")
    missing = [key for key in ("train", "val") if not data.get(key)]
    if missing:
        raise ValueError(f"{path} 缺少 {'、'.join(missing)}，請指定圖片資料夾")
    names = data["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    root = Path(data.get("path") or ".")
    if not root.is_absolute():
        root = path.parent / root
    # yaml 裡常是另一台電腦的絕對路徑（C:/Users/...），找不到就改用 yaml 所在的資料夾
    if not root.exists():
        root = path.parent
    return root, data, names


def list_images(root: Path, entry: str | list[str]) -> list[Path]:
    """entry 可以是資料夾、一行一個路徑的 .txt，或兩者的清單（跟 YOLO 相同）。"""
    if isinstance(entry, list):
        return sorted({image for item in entry for image in list_images(root, item)})
    source = root / entry
    if source.is_dir():
        images = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    elif source.is_file() and source.suffix.lower() == ".txt":
        lines = source.read_text(encoding="utf-8-sig").splitlines()
        images = sorted(root / line.strip() for line in lines if line.strip())
        lost = [p for p in images if not p.is_file()]
        if lost:
            raise FileNotFoundError(f"{source} 列出的圖片有 {len(lost)} 張不存在，例如 {lost[0]}")
    else:
        raise FileNotFoundError(f"找不到圖片資料夾或清單：{source}")
    if not images:
        raise ValueError(f"{source} 裡沒有圖片")
    return images


def read_labels(image_path: Path, num_classes: int) -> np.ndarray:
    """回傳 (N, 5)：class, x1, y1, x2, y2（0~1）。沒有 label 檔代表圖裡沒有物件。"""
    parts = list(image_path.parts)
    if "images" in parts[:-1]:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    label_path = Path(*parts).with_suffix(".txt")      # 路徑裡沒有 images 時，標註檔跟圖片放一起
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            c, cx, cy, w, h = map(float, line.split())
        except ValueError:
            raise ValueError(f"{label_path} 第 {number} 行格式錯誤：{line!r}") from None
        if not (0 <= c < num_classes and c == int(c)):
            raise ValueError(f"{label_path} 第 {number} 行類別 {c} 超出範圍（共 {num_classes} 類）")
        if not all(map(math.isfinite, (cx, cy, w, h))):
            raise ValueError(f"{label_path} 第 {number} 行含有 NaN 或無限大")
        box = np.clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 0, 1)
        if box[2] > box[0] and box[3] > box[1]:
            rows.append([c, *box])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def letterbox(image: Image.Image, size: int) -> tuple[Image.Image, float]:
    """等比縮放後貼在左上角，其餘補灰。回傳縮放倍率，用來把框還原到原圖座標。"""
    scale = size / max(image.size)
    new = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize(new, Image.Resampling.BILINEAR))
    return canvas, scale


def to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(array).permute(2, 0, 1)


class DetectionDataset(Dataset):
    def __init__(self, images: list[Path], num_classes: int, size: int, train: bool, hflip: float = 0.5):
        self.images, self.size, self.train, self.hflip = images, size, train, hflip
        self.labels = [read_labels(p, num_classes) for p in images]   # 標註錯誤在訓練前就報出來

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, labels = open_image(self.images[i]).convert("RGB"), self.labels[i].copy()
        if self.train:
            if torch.rand(1).item() < self.hflip:
                image = ImageOps.mirror(image)
                labels[:, [1, 3]] = 1 - labels[:, [3, 1]]
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                image = enhancer(image).enhance(0.7 + 0.6 * torch.rand(1).item())
        w, h = image.size
        image, scale = letterbox(image, self.size)
        boxes = torch.from_numpy(labels[:, 1:] * np.array([w, h, w, h], dtype=np.float32) * scale)
        return to_tensor(image), boxes, torch.from_numpy(labels[:, 0]).long()


def collate(batch):
    images, boxes, classes = zip(*batch)
    return torch.stack(images), list(boxes), list(classes)


# ---------------------------------------------------------------- 模型

class SwinDetector(nn.Module):
    def __init__(self, num_classes: int, cfg: SwinConfig, channels: int = 128, head_depth: int = 2):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = SwinBackbone(cfg)
        self.lateral = nn.ModuleList(nn.Conv2d(d, channels, 1) for d in cfg.out_dims[1:])
        self.smooth = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1) for _ in STRIDES)

        def tower():
            layers = []
            for _ in range(head_depth):
                layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(16, channels), nn.GELU()]
            return nn.Sequential(*layers)

        self.cls_tower, self.box_tower = tower(), tower()
        self.cls_out = nn.Conv2d(channels, num_classes, 3, padding=1)
        self.box_out = nn.Conv2d(channels, 4, 3, padding=1)
        self.center_out = nn.Conv2d(channels, 1, 3, padding=1)
        self.scales = nn.Parameter(torch.ones(len(STRIDES)))
        nn.init.constant_(self.cls_out.bias, -math.log(99))   # focal loss 的先驗：一開始都猜背景

    def forward(self, images):
        features = self.backbone(images)[1:]
        levels = [lateral(f) for lateral, f in zip(self.lateral, features)]
        for i in range(len(levels) - 2, -1, -1):
            levels[i] = levels[i] + F.interpolate(levels[i + 1], size=levels[i].shape[-2:], mode="nearest")
        cls, box, center, points, strides = [], [], [], [], []
        for i, (level, stride) in enumerate(zip(levels, STRIDES)):
            level = self.smooth[i](level)
            c, b = self.cls_tower(level), self.box_tower(level)
            h, w = level.shape[-2:]
            cls.append(self.cls_out(c).flatten(2).transpose(1, 2))
            # 預測中心偏移與寬高，再換算成到四邊的距離。距離可以是負的，
            # 所以比一格還小、格點落在框外的物件也表示得出來。exp 用 float32 並限制範圍以免溢位
            raw = self.box_out(b).float() * self.scales[i]
            offset, half = raw[:, :2], raw[:, 2:].clamp(max=8).exp()
            distance = torch.cat([half - offset, half + offset], 1) * stride
            box.append(distance.flatten(2).transpose(1, 2))
            center.append(self.center_out(b).flatten(2).transpose(1, 2))
            ys, xs = torch.meshgrid(torch.arange(h, device=images.device),
                                    torch.arange(w, device=images.device), indexing="ij")
            points.append((torch.stack([xs, ys], -1).reshape(-1, 2) + 0.5) * stride)
            strides.append(torch.full((h * w,), i, device=images.device))
        return (torch.cat(cls, 1).float(), torch.cat(box, 1), torch.cat(center, 1).squeeze(-1).float(),
                torch.cat(points), torch.cat(strides))


def assign_targets(points, levels, boxes, classes):
    """每個格點分配到一個框（或背景 -1）：格點要在框中心附近，且框大小屬於這一層。"""
    n = len(points)
    if len(boxes) == 0:
        return points.new_full((n,), -1, dtype=torch.long), points.new_zeros((n, 4))
    x, y = points[:, 0:1], points[:, 1:2]
    ltrb = torch.stack([x - boxes[:, 0], y - boxes[:, 1], boxes[:, 2] - x, boxes[:, 3] - y], -1)   # (P, G, 4)
    stride = points.new_tensor(STRIDES)[levels][:, None]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    near = ((points[:, None] - centers).abs().amax(-1) < 1.5 * stride) & (ltrb.amin(-1) > 0)
    low, high = points.new_tensor(SIZE_RANGES)[levels].unbind(1)
    reach = ltrb.amax(-1)
    ok = near & (reach >= low[:, None]) & (reach < high[:, None])
    # 比一格還小的框可能沒有任何格點落在裡面，直接指派給最近的 stride 8 格點
    for g in (~ok.any(0)).nonzero().flatten().tolist():
        distance = (points - centers[g]).norm(dim=1).masked_fill(levels != 0, math.inf)
        ok[distance.argmin(), g] = True
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[None].expand(n, -1)
    best_area, index = area.masked_fill(~ok, math.inf).min(1)   # 重疊時優先學小物件
    target = torch.where(best_area.isinf(), -1, classes[index])
    return target, boxes[index]


def detection_loss(outputs, boxes, classes):
    cls, distance, center, points, levels = outputs
    assigned = [assign_targets(points, levels, b, c) for b, c in zip(boxes, classes)]
    target = torch.stack([a[0] for a in assigned])
    target_box = torch.stack([a[1] for a in assigned])
    positive = target >= 0
    count = max(1, int(positive.sum()))
    one_hot = torch.zeros_like(cls)
    one_hot[positive, target[positive]] = 1
    loss = sigmoid_focal_loss(cls, one_hot, reduction="sum") / count
    if positive.any():
        grid = points[None].expand(len(target), -1, -1)[positive]
        d, t = distance[positive], target_box[positive]
        predicted = torch.cat([grid - d[:, :2], grid + d[:, 2:]], 1)
        loss = loss + generalized_box_iou_loss(predicted, t, reduction="sum") / count
        # 預測框遠大於小物件時 GIoU 幾乎沒有梯度，會一路發散；補上相對於物件大小的誤差
        size, t_size = d[:, :2] + d[:, 2:], (t[:, 2:] - t[:, :2]).clamp(min=1e-3)
        shift = (predicted[:, :2] + predicted[:, 2:] - t[:, :2] - t[:, 2:]) / 2 / t_size
        loss = loss + (F.smooth_l1_loss((size / t_size).log(), torch.zeros_like(size), reduction="sum")
                       + F.smooth_l1_loss(shift, torch.zeros_like(shift), reduction="sum")) / count
        goal = torch.cat([grid - t[:, :2], t[:, 2:] - grid], 1)
        outside = goal.amin(1) <= 0       # 極小物件只有這一個格點負責，不能因為在框外就壓低分數
        goal = goal.clamp(min=1e-3)
        lr, tb = goal[:, [0, 2]], goal[:, [1, 3]]
        centerness = (lr.amin(1) / lr.amax(1) * tb.amin(1) / tb.amax(1)).sqrt().masked_fill(outside, 1.0)
        loss = loss + F.binary_cross_entropy_with_logits(center[positive], centerness, reduction="sum") / count
    return loss


@torch.no_grad()
def decode(outputs, conf: float, iou: float = 0.6, max_det: int = 100) -> list[dict]:
    cls, distance, center, points, _ = outputs
    results = []
    for c, d, q in zip(cls, distance, center):
        scores = (c.sigmoid() * q.sigmoid()[:, None]).sqrt()
        point, label = (scores > conf).nonzero(as_tuple=True)
        score = scores[point, label]
        if len(score) > 1000:
            score, top = score.topk(1000)
            point, label = point[top], label[top]
        box = torch.cat([points[point] - d[point, :2], points[point] + d[point, 2:]], 1)
        keep = batched_nms(box, score, label, iou)[:max_det]
        results.append({"boxes": box[keep], "scores": score[keep], "labels": label[keep]})
    return results


# ---------------------------------------------------------------- 評估／訓練

def mean_ap50(predictions: list[dict], truths: list[tuple], num_classes: int) -> float:
    """mAP@0.5（precision-recall 曲線下面積），只平均驗證集裡真的有出現的類別。"""
    aps = []
    for c in range(num_classes):
        total = sum(int((classes == c).sum()) for _, classes in truths)
        if total == 0:
            continue
        rows = []
        for prediction, (boxes, classes) in zip(predictions, truths):
            mask = prediction["labels"] == c
            gt, used = boxes[classes == c], set()
            order = prediction["scores"][mask].argsort(descending=True)
            for box, score in zip(prediction["boxes"][mask][order], prediction["scores"][mask][order]):
                hit = False
                if len(gt):
                    overlaps = box_iou(box[None], gt)[0]
                    for g in overlaps.argsort(descending=True).tolist():
                        if overlaps[g] < 0.5:
                            break
                        if g not in used:
                            used.add(g)
                            hit = True
                            break
                rows.append((float(score), hit))
        rows.sort(key=lambda r: -r[0])
        hits = np.cumsum([r[1] for r in rows]) if rows else np.zeros(0)
        recall = hits / total
        precision = hits / np.arange(1, len(rows) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        aps.append(float(np.sum(np.diff(np.concatenate([[0], recall])) * precision)))
    return float(np.mean(aps)) if aps else 0.0


def warmup_cosine(optimizer, total_steps: int):
    warmup = max(1, min(500, total_steps // 10))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(data_yaml: Path, out_dir: Path = DEFAULT_OUT_DIR, preset: str = "tiny", img_size: int = 640,
          epochs: int = 100, batch_size: int = 4, lr: float = 3e-4, hflip: float = 0.5, workers: int = 0,
          grad_checkpoint: bool = False, device: str | None = None, stem: str = "patch",
          overwrite: bool = False) -> list[dict]:
    if (Path(out_dir) / "best_model.pt").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} 已經有訓練好的模型。請換一個 --out-dir，確定要蓋掉才加 --overwrite")
    if img_size % 32:
        raise ValueError("--img-size 必須是 32 的倍數")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    root, data, names = read_data_yaml(data_yaml)
    train_set = DetectionDataset(list_images(root, data["train"]), len(names), img_size, True, hflip)
    val_set = DetectionDataset(list_images(root, data["val"]), len(names), img_size, False)
    if not any(len(l) for l in train_set.labels):
        raise ValueError("訓練集裡沒有任何標註框，請檢查 labels/ 是否跟 images/ 平行放置")
    train_loader = DataLoader(train_set, batch_size, shuffle=True, collate_fn=collate, num_workers=workers)
    val_loader = DataLoader(val_set, batch_size, collate_fn=collate, num_workers=workers)

    cfg = SwinConfig(**PRESETS[preset], stem=stem, grad_checkpoint=grad_checkpoint)
    model = SwinDetector(len(names), cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = warmup_cosine(optimizer, epochs * len(train_loader))
    amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{device}｜{len(train_set)} 張訓練／{len(val_set)} 張驗證｜"
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M 參數")

    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        progress = Progress(epoch, len(train_loader))
        for step, (images, boxes, classes) in enumerate(train_loader, 1):
            boxes, classes = [b.to(device) for b in boxes], [c.to(device) for c in classes]
            with torch.autocast("cuda", enabled=amp):
                outputs = model(images.to(device))
            loss = detection_loss(outputs, boxes, classes)
            if not torch.isfinite(loss):
                raise RuntimeError(f"epoch {epoch} 的 loss 變成 {loss.item()}，請降低 --lr")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(images)
            progress.update(step, loss.item())

        model.eval()
        predictions, truths = [], []
        with torch.no_grad():
            for images, boxes, classes in val_loader:
                for result in decode(model(images.to(device)), conf=0.05):
                    predictions.append({k: v.cpu() for k, v in result.items()})
                truths += list(zip(boxes, classes))
        row = {"epoch": epoch, "train_loss": total / len(train_set),
               "val_map50": mean_ap50(predictions, truths, len(names))}
        history.append(row)
        print(f"epoch {epoch:3d}  train_loss={row['train_loss']:.4f}  val_mAP50={row['val_map50']:.3f}", flush=True)
        if row["val_map50"] > best:
            best = row["val_map50"]
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "names": names,
                        "img_size": img_size}, out_dir / "best_model.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


# ---------------------------------------------------------------- 推論

def load(out_dir: Path = DEFAULT_OUT_DIR, device: str = "cpu"):
    path = Path(out_dir) / "best_model.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，請先執行 swin_detect.py --train 訓練")
    saved = torch.load(path, map_location=device, weights_only=True)
    model = SwinDetector(len(saved["names"]), SwinConfig(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["model"])
    return model, saved["names"], saved["img_size"]


def detect(image_path: Path, out_dir: Path = DEFAULT_OUT_DIR, conf: float = 0.3, loaded=None) -> list[dict]:
    """回傳 [{"label", "confidence", "box": [x1, y1, x2, y2]}]，座標是原圖像素。"""
    model, names, size = loaded or load(out_dir)
    image = open_image(image_path).convert("RGB")
    boxed, scale = letterbox(image, size)
    tensor = to_tensor(boxed)[None].to(next(model.parameters()).device)
    with torch.no_grad():
        result = decode(model(tensor), conf)[0]
    # 幾乎完全重疊的框是同一個物件被猜成兩類，只留信心最高的
    keep = nms(result["boxes"], result["scores"], 0.8)
    result = {k: v[keep] for k, v in result.items()}
    limit = result["boxes"].new_tensor([image.width, image.height] * 2)
    boxes = (result["boxes"] / scale).clamp(min=0).minimum(limit)
    return [{"label": names[c], "confidence": round(s, 4), "box": [round(v, 1) for v in b]}
            for b, s, c in zip(boxes.tolist(), result["scores"].tolist(), result["labels"].tolist())]


def main():
    parser = argparse.ArgumentParser(description="Swin Transformer 物件偵測（從零訓練）")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path, metavar="DATA_YAML")
    action.add_argument("--detect", type=Path, metavar="IMAGE")
    parser.add_argument("--overwrite", action="store_true", help="允許蓋掉 --out-dir 裡已有的模型")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preset", choices=PRESETS, default="tiny")
    parser.add_argument("--stem", choices=("patch", "conv"), default="patch", help="conv = CNN 前端")
    parser.add_argument("--img-size", type=positive_int, default=640)
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hflip", type=float, default=0.5, help="左右翻轉機率；有方向性的物件請設 0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--grad-checkpoint", action="store_true", help="顯存不足時打開，較慢")
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.out_dir, args.preset, args.img_size, args.epochs, args.batch_size, args.lr,
              args.hflip, args.workers, args.grad_checkpoint, stem=args.stem, overwrite=args.overwrite)
    else:
        print(json.dumps(detect(args.detect, args.out_dir, args.conf), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_cli(main)
