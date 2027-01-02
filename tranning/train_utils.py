"""Shared training-loop building blocks for tranning/'s from-scratch models.

Extracted after road_sign_train.py, OCR.py, and speech_to_text.py each grew
a byte-for-byte identical early-stopping / best-checkpoint / history block
around three otherwise-different train() functions. Only what was actually
duplicated verbatim moved here — circuit_diagram_train.py is untouched
because Ultralytics owns its epoch loop end to end; there is nothing to
share with it beyond ideas already documented in its own module docstring.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # 執行時才在函式裡載入，這裡只給型別檢查用
    from PIL import Image


class EarlyStopper:
    """Validation-loss early stopping with best-checkpoint tracking.

    Same "patience epochs with no val-loss improvement" rule
    road_sign_train.py, OCR.py and speech_to_text.py each hand-rolled inline
    (best_val_loss / best_state / epochs_without_improvement). Keeps the
    best state_dict cloned to CPU rather than only the last epoch's
    weights, so a caller can restore_best() after the loop even if training
    kept going past the true optimum before patience ran out.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best_loss = float("inf")
        self.best_state: dict | None = None
        self.epochs_without_improvement = 0

    def step(self, val_loss: float, model: torch.nn.Module, epoch: int) -> bool:
        """Call once per epoch after computing val_loss. Returns True when
        the caller should stop training now.
        """
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.epochs_without_improvement = 0
            return False
        self.epochs_without_improvement += 1
        if self.epochs_without_improvement >= self.patience:
            print(f"Early stopping at epoch {epoch} (no val improvement for {self.patience} epochs)")
            return True
        return False

    def restore_best(self, model: torch.nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def plateau_scheduler(optimizer: torch.optim.Optimizer, factor: float = 0.5,
                      patience: int = 2) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Same ReduceLROnPlateau settings road_sign_train.py / OCR.py /
    speech_to_text.py each independently constructed — backs the learning
    rate off only once validation loss actually stalls, instead of decaying
    on a fixed schedule that might cut it too early (underfitting) or too
    late (overfitting).
    """
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=patience)


def save_torch(data: object, path: str | Path) -> None:
    """先寫到暫存檔再換上去：訓練到一半關機，也不會把上一份好的權重寫壞。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def save_checkpoint(model: torch.nn.Module, out_dir: Path, history: list[dict]) -> None:
    """Writes best_model.pt + history.json — the same two files all three
    manual-loop scripts wrote at the end of train()."""
    out_dir = Path(out_dir)
    save_torch(model.state_dict(), out_dir / "best_model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def loss_gap_warning(train_loss: float, val_loss: float, epoch: int, epochs: int,
                      overfit_ratio: float = 1.5, loss_ceiling: float = 5.0,
                      underfit_floor: float = 3.0) -> str:
    """The exact heuristic OCR.py and speech_to_text.py each hard-coded
    inline: val loss well above train loss (while train loss is still low
    enough that the ratio is meaningful, not just early-epoch noise) hints
    at overfitting; train loss still high a third of the way through hints
    at underfitting.
    """
    if val_loss > train_loss * overfit_ratio and train_loss < loss_ceiling:
        return "  [warning: val loss well above train loss — possible overfitting]"
    if train_loss > underfit_floor and epoch >= max(3, epochs // 3):
        return "  [warning: train loss still high this far in — possible underfitting]"
    return ""


def accuracy_gap_warning(train_acc: float, val_acc: float, epoch: int, epochs: int,
                          gap_threshold: float = 0.15, underfit_acc: float = 0.4,
                          underfit_hint: str | None = None) -> str:
    """The exact heuristic road_sign_train.py hard-coded inline for
    classification tasks (accuracy-based rather than loss-based).
    `underfit_hint` lets a caller append a task-specific suggestion (e.g.
    road_sign_train.py's "--unfreeze-backbone") without this module knowing
    about that flag.
    """
    gap = train_acc - val_acc
    if gap > gap_threshold:
        return "  [warning: train/val accuracy gap suggests overfitting]"
    if train_acc < underfit_acc and epoch >= max(3, epochs // 3):
        hint = f"; try {underfit_hint}" if underfit_hint else ""
        return f"  [warning: low train accuracy this far in — possible underfitting{hint}]"
    return ""


def positive_int(text: str) -> int:
    """argparse 用：0 或負數直接說明，不要等到訓練中途才出錯。"""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"必須是 1 以上的整數，收到 {text}")
    return value


def open_image(path: Path) -> "Image.Image":
    """讀成轉正的 PIL 圖片。透明背景當白紙；16 位元依比例換成 8 位元，直接轉換會變成全白。"""
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        opened = Image.open(path)
    except UnidentifiedImageError:
        raise ValueError(f"{path} 不是能讀取的圖片（支援 jpg、png、bmp、webp；iPhone 的 HEIC 請先轉成 jpg）") from None
    with opened as image:
        try:
            image.load()
        except OSError as error:
            raise ValueError(f"{path} 檔案不完整或已損壞（{error}）") from None
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith(("I", "F")):
            values = np.asarray(image, dtype=np.float32)
            return Image.fromarray(np.clip(values * 255 / max(float(values.max()), 1), 0, 255).astype(np.uint8))
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return image.copy()


def run_cli(main: Callable[[], object]) -> None:
    """命令列入口：預期內的錯誤只印一行說明，主控台印不出來的字用 ? 代替。

    台灣 Windows 的主控台／重新導向常是 cp950，直接印簡體字會 UnicodeEncodeError，
    訓練跑到一半就中斷。要看完整錯誤位置時，設定環境變數 SINCO_DEBUG=1。
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        if os.environ.get("SINCO_DEBUG"):
            raise
        hint = ""
        if isinstance(error, torch.cuda.OutOfMemoryError):
            error, hint = "顯示卡記憶體不足", "。請調小 --batch-size（手寫辨識可再調小 --budget），或加上 --grad-checkpoint"
        print(f"錯誤：{error}{hint}", file=sys.stderr)
        raise SystemExit(1) from None


def fraction(text: str) -> float:
    """argparse 用：大於 0、最多 1 的比例。"""
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"必須大於 0、最多 1，收到 {text}")
    return value


def limit_cpu(share: float) -> int:
    """這個程序（含之後開的子程序）最多用多少比例的 CPU 核心，並降低優先權。回傳可用的核心數。

    只調執行緒數擋不住：PyTorch、OpenCV、資料讀取各開各的。限制可用核心才是真正的上限。
    """
    total = os.cpu_count() or 1
    cores = max(1, int(total * share))
    if share >= 1:
        return total
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        process = kernel.GetCurrentProcess()
        # 用編號最後的核心，前面的留給系統與前景程式
        done = kernel.SetProcessAffinityMask(process, ((1 << cores) - 1) << (total - cores))
        done = kernel.SetPriorityClass(process, 0x4000) and done          # BELOW_NORMAL_PRIORITY_CLASS
        if not done:
            print(f"注意：無法限制 CPU 核心（Windows 錯誤碼 {ctypes.get_last_error()}），只降低執行緒數", file=sys.stderr, flush=True)
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-cores:])
        os.nice(5)
    torch.set_num_threads(cores)
    try:
        import cv2
        cv2.setNumThreads(cores)
    except ImportError:
        pass
    print(f"CPU 最多用 {cores}/{total} 個核心", file=sys.stderr, flush=True)      # 不混進 --json 的輸出
    return cores


def resolve_device(device: str | None = None) -> str:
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


class GpuLimit:
    """讓訓練不要占滿顯示卡：限制顯存比例，並在每一步之後休息，降低溫度與風扇噪音。

    memory=0.5 是整張卡的一半；超過會直接報顯存不足，不會去搶其他程式的顯存。
    load=0.6 表示大約六成時間在運算，訓練時間會變成約 1/0.6 倍。
    """

    MAX_REST = 2.0        # 電腦睡眠的時間也會被算成運算時間，不設上限的話，醒來後會照比例再停很久
    CONTEXT_GB = 0.5      # CUDA 本身的占用，不算在 PyTorch 的上限裡，先扣掉

    def __init__(self, device: str, memory: float = 1.0, load: float = 1.0):
        self.cuda, self.load = device.startswith("cuda"), load
        if self.cuda and memory < 1:
            total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
            allowed = max(0.1, memory - self.CONTEXT_GB / total)
            # 這個函式不接受沒有編號的 "cuda"
            torch.cuda.set_per_process_memory_fraction(allowed, torch.device(device).index or 0)
            print(f"顯存上限約 {memory * total:.1f}/{total:.1f} GB", flush=True)
        self.started = time.monotonic()

    def rest(self) -> None:
        """每一步結束時呼叫。"""
        if self.load < 1:
            if self.cuda:
                torch.cuda.synchronize()      # 等顯示卡真的算完，量到的時間才對
            time.sleep(min(self.MAX_REST, (time.monotonic() - self.started) * (1 / self.load - 1)))
        self.started = time.monotonic()


class Progress:
    """大資料集一輪要很久，每隔一段時間印一次進度與預估剩餘時間。"""

    def __init__(self, epoch: int, steps: int, every: float = 60.0, done: int = 0):
        self.epoch, self.steps, self.every, self.done = epoch, steps, every, done
        self.start = self.last = time.monotonic()

    def update(self, step: int, loss: float) -> None:
        now = time.monotonic()
        if now - self.last >= self.every and step < self.steps:
            self.last = now
            left = (now - self.start) / (step - self.done) * (self.steps - step) / 60
            print(f"    epoch {self.epoch}  {step}/{self.steps}  loss={loss:.4f}  這一輪約剩 {left:.0f} 分鐘", flush=True)
