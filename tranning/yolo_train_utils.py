"""Shared Ultralytics YOLO 訓練診斷工具，給 yolo_custom.py / circuit_diagram_train.py /
之後新增的 YOLO 訓練腳本共用，避免同一段 results.csv 判讀邏輯複製多份。"""
import csv
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # 執行時才在函式裡載入，這裡只給型別檢查用
    from ultralytics import YOLO


def summarize_overfitting(results_csv: Path, loss_ratio_warn: float = 1.5, map_warn: float = 0.1) -> str | None:
    """讀 Ultralytics 的 results.csv，回傳最後一個 epoch 的 train/val loss 與
    mAP50-95 摘要字串（含 overfitting/underfitting 警告）；檔案不存在或無資料回傳 None。"""
    if not results_csv.exists():
        return None
    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    last = {k.strip(): v.strip() for k, v in rows[-1].items()}

    def _loss_sum(prefix: str) -> float:
        return sum(float(last[k]) for k in last if k.startswith(prefix) and k.endswith("_loss"))

    train_loss, val_loss = _loss_sum("train/"), _loss_sum("val/")
    map_key = next((k for k in last if k.startswith("metrics/mAP50-95")), None)
    map50_95 = float(last[map_key]) if map_key else None

    lines = [f"final epoch: train_loss={train_loss:.4f} val_loss={val_loss:.4f}" +
             (f" mAP50-95={map50_95:.3f}" if map50_95 is not None else "")]
    if train_loss > 0 and val_loss > train_loss * loss_ratio_warn:
        lines.append("  [warning: val loss well above train loss — possible overfitting; "
                      "try more augmentation or freezing more layers]")
    if map50_95 is not None and map50_95 < map_warn:
        lines.append("  [warning: mAP50-95 still very low — possible underfitting; "
                      "try unfreezing the backbone or more epochs]")
    return "\n".join(lines)


def finetune(data: Path, out_dir: Path, epochs: int, batch: int, imgsz: int, patience: int,
             freeze: int, lr0: float, weight_decay: float, device: str | None, weights: Path,
             **augment: float) -> "tuple[YOLO, Path]":
    """微調 YOLO 並印出過擬合摘要，回傳 (model, 輸出資料夾)。augment 是各領域自己的影像增強設定。"""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.train(
        data=str(data), epochs=epochs, batch=batch, imgsz=imgsz, patience=patience,
        freeze=freeze if freeze > 0 else None, lr0=lr0, weight_decay=weight_decay,
        cos_lr=True, **augment,
        device=device, project=str(out_dir.parent), name=out_dir.name,
        exist_ok=True, verbose=False, plots=False,
    )
    save_dir = Path(model.trainer.save_dir)
    summary = summarize_overfitting(save_dir / "results.csv")
    if summary:
        print(summary)
    print(f"best weights: {model.trainer.best}")
    return model, save_dir


def detach_train(script: str, log_path: Path, argv: list[str]) -> int:
    """把同一條訓練指令丟到獨立子程序（關掉 VSCode／終端機也不會中斷），回傳 PID。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = 0x00000008 | 0x00000200 if sys.platform == "win32" else 0  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    with open(log_path, "ab") as log:
        return subprocess.Popen([sys.executable, script, *[a for a in argv if a != "--detach"]],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=flags, cwd=str(Path(__file__).resolve().parents[1])).pid


def status(out_dir: Path) -> str:
    """讀 <out_dir>/results.csv 與 args.yaml，回報目前 epoch／總 epoch／最新 mAP50。"""
    import yaml
    csv_path, args_path = out_dir / "results.csv", out_dir / "args.yaml"
    if not csv_path.exists():
        return "尚無訓練紀錄（還沒開始，或第一個 epoch 還沒跑完）。"
    with open(csv_path, encoding="utf-8") as file:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(file)]
    total = yaml.safe_load(args_path.read_text(encoding="utf-8")).get("epochs", "?") if args_path.exists() else "?"
    last = rows[-1]
    return f"epoch {last['epoch']}/{total}  mAP50={float(last['metrics/mAP50(B)']):.3f}  mAP50-95={float(last['metrics/mAP50-95(B)']):.3f}"
