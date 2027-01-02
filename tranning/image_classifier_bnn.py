"""Generic Bayesian image classifier — custom CNN trained from scratch +
Monte Carlo Dropout, for any "one subfolder per class" image dataset (not
tied to road signs specifically; see road_sign_train.py for that dedicated
pipeline, which this deliberately does not replace or modify).

Point this at the output of data_split.py (a folder containing train/,
val/, test/ subfolders, each in ImageFolder layout) once real images are
available. Right now, with no data provided yet, this only defines the
architecture and training loop; it is smoke-tested against a tiny synthetic
dataset in test_image_classifier_bnn.py (no accuracy claims — just "the
pipeline runs").

Architecture and anti-overfitting/underfitting choices mirror
road_sign_train.py (transfer learning so a small classifier head can
converge with few images per class, ReduceLROnPlateau, --unfreeze-backbone,
dropout + weight decay via AdamW, label smoothing, early stopping restoring
the best checkpoint, per-epoch train/val accuracy gap warning) — see that
module's docstring for the full rationale. Two differences, because this
script is meant for generic photos rather than direction-sensitive signs:

  - Random horizontal flip is ON by default (most everyday object classes
    are left/right-symmetric in meaning). Pass --no-hflip for datasets where
    orientation IS the class (arrows, text, handedness, road signs, etc.).

  - Bayesian inference via Monte Carlo Dropout (see bayesian_utils.py):
    classify_image() runs the trained Dropout layer stochastically
    (mc_dropout_mode) across `mc_samples` forward passes instead of one
    deterministic pass, and reports a confidence (mean top-class
    probability) and predictive entropy alongside the predicted label —
    an honest "how sure is the model" signal rather than a single greedy
    guess that looks equally confident whether it's right or not. This is
    the same trick used by chats.py's mc_chat_reply(); see
    bayesian_utils.py's module docstring for why MC Dropout rather than a
    full variational (Bayes by Backprop) network was chosen — same
    RTX 4060 8GB budget reasoning applies here.

Usage:
    python image_classifier_bnn.py --data-dir path/to/split_output --grayscale
    python image_classifier_bnn.py --data-dir path/to/split_output --epochs 30
    python image_classifier_bnn.py --data-dir path/to/split_output --no-hflip --epochs 30
    python image_classifier_bnn.py --classify path/to/image.jpg --out-dir image_classifier_runs
    python image_classifier_bnn.py --data-dir path/to/unsplit_dataset --kfold 5 --out-dir image_classifier_kfold_runs

一般訓練前會自動用 leakage_check.py 檢查 train/val/test 之間的重複／近似重複
圖片（只警告不中止，--skip-leakage-check 可關閉）。--kfold 使用 kfold.py 的分層
＋分組分配，近似重複圖片整組放在同一 fold。Normalize 用固定的 ImageNet 常數，
不從資料集估計，所以前處理本身不會把驗證集統計量洩漏進訓練。
"""

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

from kfold import fold_split, make_folds
from leakage_check import DEFAULT_THRESHOLD, check_split_leakage
from bayesian_utils import low_confidence_warning, mc_predict_classification, predictive_entropy
from train_utils import EarlyStopper, accuracy_gap_warning, plateau_scheduler, save_checkpoint
from vision_models import ResNetSE, SmallViT, attention_rollout, default_patch, gradcam

ARCHITECTURES = ("feature_cnn", "resnet_se", "vit", "vit_plain")

# --recipe strong：小資料從零訓練時最常用、彼此疊加有效的一組做法（DeiT、timm 的訓練配方都包含這些）
#   TrivialAugment：每張圖隨機選一種強度隨機的增強（亮度、旋轉、色調…），不用調參數
#   RandomErasing：隨機挖掉一塊，逼模型不要只看單一區域
#   Mixup／CutMix：兩張圖混在一起、標籤也照比例混，減少死背與過度自信
#   warmup + cosine：前幾輪慢慢加速再平滑降低學習率，從零訓練 ViT 時特別重要
#   EMA：驗證與存檔用「最近權重的移動平均」，比最後一步的權重穩定
RECIPES = {
    # basic 與這次修改前的訓練完全相同（驗證也用 label smoothing），舊紀錄才比得起來
    "basic": {"augment": "basic", "mixup": 0.0, "cutmix": 0.0, "mix_prob": 0.0,
              "schedule": "plateau", "warmup": 0, "ema": 0.0, "clip": 0.0, "decay_groups": False,
              "smooth_val": True},
    # medium：strong 拿掉 Mixup/CutMix。資料少、輪數少（幾十輪）時，混圖會讓模型學不完（CIFAR-10 實測見報告）
    "medium": {"augment": "strong", "mixup": 0.0, "cutmix": 0.0, "mix_prob": 0.0,
               "schedule": "cosine", "warmup": 3, "ema": 0.999, "clip": 5.0, "decay_groups": True,
               "smooth_val": False},
    "strong": {"augment": "strong", "mixup": 0.8, "cutmix": 1.0, "mix_prob": 0.8,
               "schedule": "cosine", "warmup": 3, "ema": 0.999, "clip": 5.0, "decay_groups": True,
               "smooth_val": False},
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "image_classifier_runs"
DEFAULT_MC_SAMPLES = 20


def build_transforms(image_size: int = 224, hflip: bool = True, grayscale: bool = False,
                     augment: str = "basic"):
    """augment="basic"：舊有的輕度增強。"strong"：裁切位移＋TrivialAugment＋RandomErasing。"""
    if augment not in ("basic", "strong"):
        raise ValueError(f"augment 只能是 basic 或 strong，收到 {augment}")
    train_ops = [transforms.Resize((image_size, image_size))]
    if hflip:
        train_ops.append(transforms.RandomHorizontalFlip())
    if augment == "basic":
        train_ops += [
            transforms.RandomRotation(12),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        ]
    else:
        train_ops += [transforms.RandomCrop(image_size, padding=max(1, image_size // 8), padding_mode="reflect"),
                      transforms.TrivialAugmentWide()]
    # 保留三通道架構；灰階時在 ToTensor 前將亮度複製到三通道。
    if grayscale:
        train_ops.append(transforms.Grayscale(num_output_channels=3))
    train_ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if augment == "strong":
        train_ops.append(transforms.RandomErasing(p=0.25, value="random"))
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if grayscale:
        eval_tf.transforms.insert(1, transforms.Grayscale(num_output_channels=3))
    return train_tf, eval_tf


def build_dataloaders(data_dir: Path, image_size: int, batch_size: int, hflip: bool, grayscale: bool = False,
                      augment: str = "basic"):
    train_tf, eval_tf = build_transforms(image_size, hflip, grayscale, augment)
    data_dir = Path(data_dir)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)

    if train_ds.classes != val_ds.classes:
        raise ValueError("train/ and val/ do not have the same set of class subfolders")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes


class FeatureCNN(nn.Module):
    """自建卷積特徵提取器；所有權重從隨機初始化開始學習。"""

    def __init__(self, num_classes: int, dropout: float):
        super().__init__()
        blocks, channels = [], 3
        for width in (16, 32, 64):
            blocks.append(nn.Sequential(nn.Conv2d(channels, width, 3, padding=1),
                          nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)))
            channels = width
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, images):
        return self.classifier(self.features(images))


def build_model(num_classes: int, freeze_backbone: bool = False, dropout: float = 0.3,
                architecture: str = "feature_cnn", image_size: int = 224, patch: int | None = None):
    """feature_cnn：三層卷積（最快）。resnet_se：殘差＋SE 卷積網路。vit：SPT＋LSA 的小型 ViT。
    全部從隨機初始化開始；ViT 的 patch 預設是 image_size/8（切成 8×8=64 個 patch）。"""
    if architecture == "feature_cnn":
        # 舊呼叫即使傳 freeze_backbone=True，自建模型仍必須訓練特徵層。
        return FeatureCNN(num_classes, dropout)
    if architecture == "resnet_se":
        return ResNetSE(num_classes, dropout=dropout)
    if architecture in ("vit", "vit_plain"):
        # vit_plain：原版 ViT（一般切 patch、一般注意力），只用來比較 SPT＋LSA 有沒有幫助
        patch = patch or default_patch(image_size)
        plain = architecture == "vit_plain"
        return SmallViT(num_classes, image_size=image_size, patch=patch, head_dropout=dropout,
                        spt=not plain, locality=not plain)
    if architecture != "mobilenet_v2":
        raise ValueError(f"Unknown architecture: {architecture}")
    # 僅供舊 checkpoint 載入；不下載或載入外部預訓練權重。
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.last_channel, num_classes))
    return model


def mix_batch(images, labels, mixup: float, cutmix: float, prob: float):
    """Mixup／CutMix：回傳 (混合後的圖, 標籤 a, 標籤 b, a 的比例)。不混時 b == a、比例 1。"""
    if prob <= 0 or random.random() >= prob or (mixup <= 0 and cutmix <= 0):
        return images, labels, labels, 1.0
    order = torch.randperm(images.size(0), device=images.device)
    use_cutmix = cutmix > 0 and (mixup <= 0 or random.random() < 0.5)
    lam = float(torch.distributions.Beta(cutmix if use_cutmix else mixup, cutmix if use_cutmix else mixup).sample())
    if use_cutmix:
        h, w = images.shape[-2:]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = random.randrange(h), random.randrange(w)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[order, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)        # 依實際貼上的面積修正比例
    else:
        images = lam * images + (1 - lam) * images[order]
    return images, labels, labels[order], lam


class ModelEMA:
    """權重的指數移動平均。前面幾步用較小的 decay，否則平均值會被初始的亂數權重拖住很久。"""

    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for ema_v, v in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_v.dtype.is_floating_point:
                ema_v.lerp_(v.detach(), 1 - d)
            else:
                ema_v.copy_(v)


def run_epoch(model, loader, criterion, optimizer, device, train: bool, recipe: dict | None = None,
              step_scheduler=None, ema: ModelEMA | None = None):
    recipe = recipe or RECIPES["basic"]
    model.train(mode=train)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
                images, labels_a, labels_b, lam = mix_batch(images, labels, recipe["mixup"],
                                                            recipe["cutmix"], recipe["mix_prob"])
                outputs = model(images)
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
                loss.backward()
                if recipe["clip"] > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), recipe["clip"])
                optimizer.step()
                if step_scheduler is not None:
                    step_scheduler.step()
                if ema is not None:
                    ema.update(model)
                # 混合過的圖只算「比例較大的那個標籤」猜對沒有，所以 strong 配方的訓練準確率會偏低
                hits = (outputs.argmax(1) == (labels_a if lam >= 0.5 else labels_b)).sum().item()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                hits = (outputs.argmax(1) == labels).sum().item()
            total_loss += loss.item() * images.size(0)
            correct += hits
            total += images.size(0)
    return total_loss / total, correct / total


def warmup_cosine(optimizer, total_steps: int, warmup_steps: int, floor: float = 0.01):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)



def plot_history(out_dir: Path) -> Path:
    """Render recorded training/validation metrics without a GUI or retraining."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter

    out_dir = Path(out_dir)
    history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    if not history:
        raise ValueError("history.json contains no training epochs")
    fig = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    for ax, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history],
                    label="Training" if split == "train" else "Validation", marker=".")
        ax.set(title=title, xlabel="Epoch", ylabel=title)
        ax.grid(alpha=0.25)
        ax.legend()
    axes[1].set_ylim(0, 1.05)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    path = out_dir / "training_curves.png"
    fig.savefig(path, dpi=160)
    return path


def _fit(model, train_loader, val_loader, epochs: int, lr: float, weight_decay: float,
         patience: int, device: str, log_prefix: str = "", recipe: dict | None = None):
    """共用的訓練迴圈：AdamW + 學習率排程 + early stopping，結束時還原最佳權重。

    recipe 見 RECIPES；有 EMA 時用 EMA 權重驗證，early stopping 與存檔也都是 EMA 權重。
    """
    recipe = recipe or RECIPES["basic"]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # basic 驗證也用 label smoothing（和舊紀錄一致）；strong 驗證用一般 cross-entropy
    eval_criterion = criterion if recipe["smooth_val"] else nn.CrossEntropyLoss()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if recipe["decay_groups"]:
        # 偏差、Norm、ViT 的 [CLS] 與位置向量不做 weight decay，否則會被一直拉向 0
        skip = set(getattr(model, "NO_DECAY", ()))
        no_decay = [p for n, p in named if p.ndim <= 1 or n in skip]
        groups = [{"params": [p for n, p in named if not (p.ndim <= 1 or n in skip)], "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=lr)
    else:
        optimizer = torch.optim.AdamW((p for _, p in named), lr=lr, weight_decay=weight_decay)
    step_scheduler = None
    if recipe["schedule"] == "cosine":
        steps = max(1, len(train_loader))
        step_scheduler = warmup_cosine(optimizer, epochs * steps, recipe["warmup"] * steps)
        scheduler = None
    else:
        scheduler = plateau_scheduler(optimizer)
    ema = ModelEMA(model, recipe["ema"]) if recipe["ema"] > 0 else None
    stopper = EarlyStopper(patience)
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True,
                                          recipe=recipe, step_scheduler=step_scheduler, ema=ema)
        judged = ema.module if ema is not None else model
        val_loss, val_acc = run_epoch(judged, val_loader, eval_criterion, optimizer, device, train=False)
        if scheduler is not None:
            scheduler.step(val_loss)

        warning = "" if recipe["mix_prob"] > 0 else accuracy_gap_warning(
            train_acc, val_acc, epoch, epochs, underfit_hint="a larger --epochs or a lighter --recipe")

        print(f"{log_prefix}epoch {epoch:3d}  train_loss={train_loss:.4f} train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}{warning}", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                         "val_loss": val_loss, "val_acc": val_acc})

        if stopper.step(val_loss, judged, epoch):
            break

    stopper.restore_best(model)
    return history


def _warn_split_leakage(data_dir: Path) -> dict | None:
    """訓練前檢查 train/val/test 是否有重複或近似重複圖片；只警告，不中止訓練。"""
    try:
        report = check_split_leakage(data_dir)
    except (OSError, ValueError) as exc:
        print(f"⚠️ 資料洩漏檢查略過：{exc}")
        return None
    if report["leak_count"]:
        print(f"⚠️ 偵測到 {report['leak_count']} 處 train/val/test 資料洩漏（重複或近似重複圖片），"
              f"驗證分數可能偏高；詳情請執行 python leakage_check.py --data-dir {data_dir}")
    return report


def train(data_dir: Path, out_dir: Path, epochs: int, batch_size: int, lr: float,
          patience: int, image_size: int, freeze_backbone: bool, dropout: float,
          weight_decay: float, hflip: bool = True, device: str | None = None, grayscale: bool = False,
          check_leakage: bool = True, architecture: str = "feature_cnn", recipe: str = "basic",
          patch: int | None = None, seed: int | None = None):
    """architecture 見 build_model()；recipe 是 basic 或 strong（見 RECIPES）。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
    if check_leakage:
        _warn_split_leakage(data_dir)
    plan = RECIPES[recipe]
    if plan["warmup"] and epochs <= plan["warmup"]:
        raise ValueError(f"recipe={recipe} 的前 {plan['warmup']} 輪是 warmup，epochs 至少要大於它")
    train_loader, val_loader, classes = build_dataloaders(data_dir, image_size, batch_size, hflip, grayscale,
                                                          plan["augment"])
    model = build_model(len(classes), freeze_backbone, dropout, architecture, image_size, patch).to(device)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(
        {"image_size": image_size, "dropout": dropout, "grayscale": grayscale, "architecture": architecture,
         "patch": getattr(model, "patch", None), "recipe": recipe, "hflip": hflip}, indent=2), encoding="utf-8")

    history = _fit(model, train_loader, val_loader, epochs, lr, weight_decay, patience, device, recipe=plan)
    save_checkpoint(model, out_dir, history)
    print(f"Training curves: {plot_history(out_dir)}")
    return model, classes, history


class _FileListDataset(Dataset):
    """k-fold 用：直接讀 [(path, label)] 清單，不需要把檔案複製成 train/val 資料夾。"""

    def __init__(self, items: list[dict], class_to_idx: dict, transform):
        self.items = items
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        with Image.open(item["path"]) as img:
            image = self.transform(img.convert("RGB"))
        return image, self.class_to_idx[item["label"]]


def train_kfold(source: Path, out_dir: Path, k: int, epochs: int, batch_size: int, lr: float,
                patience: int, image_size: int, dropout: float, weight_decay: float,
                hflip: bool = True, device: str | None = None, grayscale: bool = False,
                seed: int = 42, threshold: int = DEFAULT_THRESHOLD, group_regex: str | None = None,
                architecture: str = "feature_cnn", recipe: str = "basic", patch: int | None = None) -> dict:
    """分層＋分組 k-fold 交叉驗證：每個 fold 從頭訓練一顆新模型，回報平均與標準差。

    `source` 是未分割的資料集（每類一個子資料夾，data_split.py 的輸入，不是輸出）。
    近似重複圖片會先被歸成同一群組、整組放在同一 fold（見 kfold.py），所以每個
    fold 的驗證分數不會被重複圖片灌水。最終模型仍請用一般 train() 訓練；
    k-fold 的用途是可靠地估計泛化表現與比較超參數，不是產生部署用 checkpoint。
    各 fold 輸出到 out_dir/fold_<i>/，彙整寫在 out_dir/kfold_summary.json。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    folds = make_folds(source, k, seed, threshold, group_regex)
    for w in folds["warnings"]:
        print(f"⚠️ {w}")
    classes = folds["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    plan = RECIPES[recipe]
    train_tf, eval_tf = build_transforms(image_size, hflip, grayscale, plan["augment"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "folds.json").write_text(json.dumps(folds, ensure_ascii=False, indent=2), encoding="utf-8")

    results = []
    for fold in range(k):
        train_items, val_items = fold_split(folds, fold)
        # 防呆：群組分配保證不跨 fold，這裡再驗一次
        overlap = {it["group"] for it in train_items} & {it["group"] for it in val_items}
        if overlap:
            raise RuntimeError(f"fold {fold} 有 {len(overlap)} 個群組同時出現在 train/val")
        torch.manual_seed(seed + fold)
        train_loader = DataLoader(_FileListDataset(train_items, class_to_idx, train_tf),
                                  batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(_FileListDataset(val_items, class_to_idx, eval_tf),
                                batch_size=batch_size, shuffle=False, num_workers=0)
        random.seed(seed + fold)
        model = build_model(len(classes), dropout=dropout, architecture=architecture,
                            image_size=image_size, patch=patch).to(device)
        print(f"=== fold {fold + 1}/{k}: train={len(train_items)} val={len(val_items)} ===")
        history = _fit(model, train_loader, val_loader, epochs, lr, weight_decay, patience, device,
                       log_prefix=f"[fold {fold + 1}] ", recipe=plan)
        best = min(history, key=lambda h: h["val_loss"])
        fold_dir = out_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        save_checkpoint(model, fold_dir, history)
        results.append({"fold": fold, "n_train": len(train_items), "n_val": len(val_items),
                        "best_epoch": best["epoch"], "val_loss": best["val_loss"], "val_acc": best["val_acc"]})

    accs = torch.tensor([r["val_acc"] for r in results])
    losses = torch.tensor([r["val_loss"] for r in results])
    summary = {
        "k": k, "classes": classes, "architecture": architecture, "recipe": recipe, "folds": results,
        "val_acc_mean": accs.mean().item(), "val_acc_std": accs.std(unbiased=False).item(),
        "val_loss_mean": losses.mean().item(), "val_loss_std": losses.std(unbiased=False).item(),
        "warnings": folds["warnings"],
    }
    (out_dir / "kfold_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"k-fold 結果：val_acc = {summary['val_acc_mean']:.3f} ± {summary['val_acc_std']:.3f}  "
          f"val_loss = {summary['val_loss_mean']:.4f} ± {summary['val_loss_std']:.4f}")
    return summary


_loaded_models: dict = {}


def _load(out_dir: Path):
    key = str(out_dir)
    if key in _loaded_models:
        return _loaded_models[key]

    classes_path, config_path, model_path = out_dir / "classes.json", out_dir / "config.json", out_dir / "best_model.pt"
    if not (classes_path.exists() and config_path.exists() and model_path.exists()):
        return None

    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))

    model = build_model(len(classes), freeze_backbone=False, dropout=config["dropout"],
                        architecture=config.get("architecture", "mobilenet_v2"),
                        image_size=config["image_size"], patch=config.get("patch"))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    loaded = (model, classes, config["image_size"], config.get("grayscale", False))
    model.sinco_config = config
    _loaded_models[key] = loaded
    return loaded


def classify_image(image_path: Path, out_dir: Path = DEFAULT_OUT_DIR,
                    mc_samples: int = DEFAULT_MC_SAMPLES, tta: bool = False) -> tuple[str, float, float]:
    """Bayesian (MC Dropout) classification of a single image.

    Returns (predicted_class, confidence, entropy):
      - confidence: mean softmax probability of the winning class across
        `mc_samples` stochastic forward passes (not a single deterministic
        pass) — see bayesian_utils.mc_predict_classification().
      - entropy: predictive entropy of the mean distribution; near 0 when
        the model is sure, ln(num_classes) when it's split evenly across
        every class (maximally unsure).

    Returns ("模型尚未訓練...", 0.0, 0.0) rather than crashing if no
    checkpoint has been trained yet at out_dir.

    tta=True（test-time augmentation）：原圖與左右翻轉各做一次 MC Dropout 再平均。
    訓練時沒有開翻轉（--no-hflip）的模型不會翻轉，因為方向可能就是類別本身。
    """
    loaded = _load(Path(out_dir))
    if loaded is None:
        return (
            "模型尚未訓練，請先準備好 train/val 資料夾並執行 "
            "`python image_classifier_bnn.py --data-dir <dir>` 進行訓練。",
            0.0, 0.0,
        )

    model, classes, image_size, grayscale = loaded
    _, eval_tf = build_transforms(image_size, grayscale=grayscale)
    image = Image.open(image_path).convert("RGB")
    tensor = eval_tf(image).unsqueeze(0)

    # 舊 checkpoint 沒記錄有沒有翻轉訓練，保守起見不翻
    if tta and getattr(model, "sinco_config", {}).get("hflip", False):
        tensor = torch.cat([tensor, tensor.flip(-1)])
    mean_probs, _std_probs = mc_predict_classification(model, tensor, mc_samples)
    mean_probs = mean_probs.mean(0, keepdim=True)
    entropy = float(predictive_entropy(mean_probs).item())
    top_idx = int(mean_probs.argmax(dim=-1).item())
    confidence = float(mean_probs[0, top_idx].item())
    return classes[top_idx], confidence, entropy


def export_features(image_path: Path, out_dir: Path) -> Path:
    """輸出各卷積階段前四個通道的反應，不將特徵圖當作辨識正確證明。"""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到圖片：{image_path.resolve()}。請將範例圖片路徑換成實際存在的檔案。")
    loaded = _load(Path(out_dir))
    if loaded is None:
        raise FileNotFoundError("Train a checkpoint before exporting features")
    model, _, image_size, grayscale = loaded
    if not isinstance(model, FeatureCNN):
        raise ValueError("特徵圖只支援 feature_cnn；resnet_se／vit 請用 --heatmap 看模型在看哪裡")
    _, transform = build_transforms(image_size, grayscale=grayscale)
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 4)
    with torch.no_grad():
        for stage, block in enumerate(model.features):
            tensor = block(tensor)
            for channel in range(4):
                axes[stage, channel].imshow(tensor[0, channel].cpu(), cmap="gray")
                axes[stage, channel].set_title(f"Stage {stage + 1} / Channel {channel + 1}")
                axes[stage, channel].axis("off")
    path = Path(out_dir) / "feature_maps.png"
    fig.savefig(path, dpi=140)
    return path


def evaluate(data_dir: Path, out_dir: Path = DEFAULT_OUT_DIR, tta: bool = False, batch_size: int = 64) -> dict:
    """用 data_dir（ImageFolder 結構，通常是 split 後的 test/）量準確率與每類準確率；不用 MC Dropout，結果固定。

    這是最後一次的成績。看過之後再回頭改模型，這份資料就不能再當測試集。
    """
    loaded = _load(Path(out_dir))
    if loaded is None:
        raise FileNotFoundError(f"{out_dir} 沒有訓練好的模型")
    model, classes, image_size, grayscale = loaded
    _, eval_tf = build_transforms(image_size, grayscale=grayscale)
    dataset = datasets.ImageFolder(Path(data_dir), transform=eval_tf)
    if dataset.classes != classes:
        raise ValueError(f"{data_dir} 的類別 {dataset.classes} 與模型的 {classes} 不同")
    flip = tta and getattr(model, "sinco_config", {}).get("hflip", False)
    correct = torch.zeros(len(classes))
    count = torch.zeros(len(classes))
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=batch_size):
            probs = model(images).softmax(-1)
            if flip:
                probs = (probs + model(images.flip(-1)).softmax(-1)) / 2
            hit = probs.argmax(1) == labels
            count += torch.bincount(labels, minlength=len(classes)).float()
            correct += torch.bincount(labels[hit], minlength=len(classes)).float()
    return {"accuracy": float(correct.sum() / count.sum()), "n": int(count.sum()),
            "per_class": {c: float(correct[i] / count[i]) if count[i] else None for i, c in enumerate(classes)}}


def export_heatmap(image_path: Path, out_dir: Path) -> Path:
    """模型判斷時在看哪裡：卷積網路用 Grad-CAM，ViT 用 attention rollout。存成 out_dir/heatmap.png。"""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到圖片：{image_path.resolve()}")
    loaded = _load(Path(out_dir))
    if loaded is None:
        raise FileNotFoundError("請先訓練模型")
    model, classes, image_size, grayscale = loaded
    _, transform = build_transforms(image_size, grayscale=grayscale)
    with Image.open(image_path) as image:
        shown = image.convert("RGB").resize((image_size, image_size))
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    if isinstance(model, SmallViT):
        heat, method = attention_rollout(model, tensor), "attention rollout"
        with torch.no_grad():
            target = int(model(tensor).argmax(1))
    else:
        (heat, target), method = gradcam(model, tensor), "Grad-CAM"
    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    left.imshow(shown)
    left.set_title("Input")
    right.imshow(shown)
    right.imshow(heat.numpy(), cmap="jet", alpha=0.45)
    right.set_title(f"{method}: {classes[target]}")
    for ax in (left, right):
        ax.axis("off")
    path = Path(out_dir) / "heatmap.png"
    fig.savefig(path, dpi=140)
    return path


def main():
    parser = argparse.ArgumentParser(description="Train or run a generic Bayesian (MC Dropout) image classifier")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="feature_cnn",
                        help="feature_cnn：三層卷積；resnet_se：殘差＋SE；vit：小資料用的 ViT（SPT＋LSA）；vit_plain：原版 ViT（比較用）")
    parser.add_argument("--recipe", choices=tuple(RECIPES), default="basic",
                        help="medium：裁切位移＋TrivialAugment＋RandomErasing＋warmup/cosine＋EMA；strong：再加 Mixup/CutMix（要訓練很多輪才划算）")
    parser.add_argument("--patch", type=int, help="ViT 的 patch 大小，預設 image-size/8")
    parser.add_argument("--tta", action="store_true", help="--classify/--evaluate 時原圖與翻轉各看一次再平均")
    parser.add_argument("--evaluate", type=Path, help="量資料夾（例如 split/test）的準確率，不訓練")
    parser.add_argument("--heatmap", type=Path, help="畫出模型判斷這張圖時在看哪裡")
    parser.add_argument("--features", type=Path, help="export learned feature maps for an image")
    parser.add_argument("--plot-history", action="store_true", help="plot existing history.json without training")
    parser.add_argument("--data-dir", type=Path,
                        help="folder with train/ and val/ subfolders (ImageFolder layout, output of data_split.py)")
    parser.add_argument("--grayscale", action="store_true", help="將訓練與驗證圖片轉成灰階，推論沿用 checkpoint 設定")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=None,
                        help="幾輪沒進步就停；預設 basic 是 5，strong 是不提早停（cosine 要跑完才降到最低）")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="also the MC Dropout probability used at --classify time")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--unfreeze-backbone", dest="freeze_backbone", action="store_false")
    parser.set_defaults(freeze_backbone=False)
    parser.add_argument("--no-hflip", dest="hflip", action="store_false",
                        help="disable random horizontal flip augmentation — turn off for direction-sensitive "
                             "classes (arrows, text, left/right-specific objects)")
    parser.set_defaults(hflip=True)
    parser.add_argument("--mc-samples", type=int, default=DEFAULT_MC_SAMPLES,
                        help="number of MC Dropout forward passes for --classify's confidence/entropy")
    parser.add_argument("--kfold", type=int, metavar="K",
                        help="分層＋分組 K-fold 交叉驗證；此時 --data-dir 是未分割的資料集（每類一個子資料夾）")
    parser.add_argument("--seed", type=int, default=42, help="k-fold 分配與初始化的亂數種子")
    parser.add_argument("--leak-threshold", type=int, default=DEFAULT_THRESHOLD,
                        help="k-fold 分組用的 dHash 近似門檻；-1 只合併完全相同檔案")
    parser.add_argument("--group-regex", default=None,
                        help="k-fold 分組：從檔名擷取群組鍵（第 1 個擷取群組），例如 '^(.+?)_aug\\d+'")
    parser.add_argument("--skip-leakage-check", dest="check_leakage", action="store_false",
                        help="一般訓練前不檢查 train/val/test 重複圖片")
    parser.set_defaults(check_leakage=True)
    parser.add_argument("--classify", type=Path,
                        help="skip training; classify a single image against --out-dir's checkpoint")
    args = parser.parse_args()
    if args.patience is None:
        args.patience = 5 if args.recipe == "basic" else args.epochs
    if args.epochs <= RECIPES[args.recipe]["warmup"]:
        parser.error(f"--recipe {args.recipe} 的前 {RECIPES[args.recipe]['warmup']} 輪是 warmup，--epochs 至少要大於它")

    if args.features:
        try:
            print(export_features(args.features, args.out_dir))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    if args.heatmap:
        print(export_heatmap(args.heatmap, args.out_dir))
        return

    if args.evaluate:
        print(json.dumps(evaluate(args.evaluate, args.out_dir, args.tta), ensure_ascii=False, indent=2))
        return

    if args.plot_history:
        print(plot_history(args.out_dir))
        return

    if args.classify:
        label, confidence, entropy = classify_image(args.classify, out_dir=args.out_dir, mc_samples=args.mc_samples,
                                                    tta=args.tta)
        warning = low_confidence_warning(confidence)
        print(f"predicted: {label}  confidence={confidence:.3f}  entropy={entropy:.3f}{warning}")
        return

    if not args.data_dir:
        parser.error("--data-dir is required unless --classify is given")

    if args.kfold:
        train_kfold(args.data_dir, args.out_dir, args.kfold, args.epochs, args.batch_size, args.lr,
                    args.patience, args.image_size, args.dropout, args.weight_decay, args.hflip,
                    grayscale=args.grayscale, seed=args.seed, threshold=args.leak_threshold,
                    group_regex=args.group_regex, architecture=args.arch, recipe=args.recipe, patch=args.patch)
        return

    train(args.data_dir, args.out_dir, args.epochs, args.batch_size, args.lr,
          args.patience, args.image_size, args.freeze_backbone, args.dropout,
          args.weight_decay, args.hflip, grayscale=args.grayscale, check_leakage=args.check_leakage,
          architecture=args.arch, recipe=args.recipe, patch=args.patch, seed=args.seed)


if __name__ == "__main__":
    main()
