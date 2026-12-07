"""QLoRA training for the project's from-scratch GPT.

Uses a frozen NF4 4-bit base with nested quantization and trainable LoRA
adapters. Install bitsandbytes in the active environment before use.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bpe_tokenizer import SEP
from lora import (
    DEFAULT_LORA_DIR,
    DEFAULT_TARGETS,
    MAX_LORA_GPU_MEM_FRACTION,
    _cap_gpu_memory,
    _cap_process_ram,
    _load_base,
    _set_submodule,
)
from transformer_chat import (
    DEFAULT_PRETRAIN_DIR,
    ChatSFTDataset,
    _resolve_device,
    _run_epochs,
)

QLORA_ADAPTER_FILE = "qlora_adapter.pt"
QLORA_CONFIG_FILE = "qlora_config.json"
QUANT_TYPE = "nf4"
COMPUTE_DTYPE = torch.float16


# ------------------------------------------------------------------------
# QLoRA 層 / QLoRA layer
class QLoRALinear(nn.Module):
    """Frozen 4-bit linear base with trainable low-rank matrices."""

    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank 必須 >= 1，收到 {rank}")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x.float()) @ self.lora_A.t() @ self.lora_B.t()
        return out + (delta * self.scale).to(out.dtype)


# ------------------------------------------------------------------------
# 載入 4-bit 底模 / Load the 4-bit base model
def _bitsandbytes():
    try:
        return importlib.import_module("bitsandbytes")
    except ImportError as exc:
        raise RuntimeError(
            "QLoRA 需要 bitsandbytes；請在目前 Python 環境執行：pip install bitsandbytes"
        ) from exc


def _require_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        return
    if torch.version.cuda is None:
        raise RuntimeError(
            f"目前 PyTorch {torch.__version__} 是 CPU 版，沒有 CUDA 支援。"
            "請安裝 CUDA 版 PyTorch 後再執行 QLoRA。"
        )
    raise RuntimeError("PyTorch 未偵測到可用的 NVIDIA CUDA GPU，請確認驅動與 CUDA 安裝。")


def _prepare_model(
    pretrain_dir: Path,
    device: str,
    rank: int,
    alpha: float,
    dropout: float,
    targets: tuple[str, ...],
):
    _require_cuda(device)

    bnb = _bitsandbytes()
    model, tokenizer, config = _load_base(pretrain_dir, "cpu")
    for parameter in model.parameters():
        parameter.requires_grad = False

    replaced = []
    for name, layer in list(model.named_modules()):
        if not (
            isinstance(layer, nn.Linear)
            and name.startswith("blocks.")
            and any(name.endswith(target) for target in targets)
        ):
            continue

        quantized = bnb.nn.Linear4bit(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            compute_dtype=COMPUTE_DTYPE,
            compress_statistics=True,
            quant_type=QUANT_TYPE,
        )
        quantized.weight = bnb.nn.Params4bit(
            layer.weight.detach().to(torch.float16).contiguous(),
            requires_grad=False,
            compress_statistics=True,
            quant_type=QUANT_TYPE,
            module=quantized,
        )
        if layer.bias is not None:
            quantized.bias = nn.Parameter(
                layer.bias.detach().to(torch.float16).clone(), requires_grad=False
            )
        quantized = quantized.to(device)
        _set_submodule(model, name, QLoRALinear(quantized, rank, alpha, dropout))
        replaced.append(name)

    if not replaced:
        raise ValueError(f"找不到符合 {targets} 的 Linear 層，無法套用 QLoRA。")
    model.to(device)
    return model, tokenizer, config, replaced


def _adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if "lora_A" in key or "lora_B" in key
    }


def _load_adapter(model: nn.Module, adapter_dir: Path) -> dict:
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / QLORA_CONFIG_FILE).read_text(encoding="utf-8"))
    missing, unexpected = model.load_state_dict(
        torch.load(adapter_dir / QLORA_ADAPTER_FILE, map_location="cpu"), strict=False
    )
    if unexpected or any("lora_" in key for key in missing):
        raise ValueError("QLoRA adapter 與底模架構不符或權重不完整。")
    return config


# ------------------------------------------------------------------------
# 訓練 QLoRA / Train QLoRA
def finetune_qlora(
    data_path: Path,
    pretrain_dir: Path = DEFAULT_PRETRAIN_DIR,
    out_dir: Path = DEFAULT_LORA_DIR / "qlora",
    epochs: int = 30,
    batch_size: int = 2,
    lr: float = 1e-4,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    val_split: float = 0.1,
    patience: int = 8,
    val_data_path: Path | None = None,
    label_smoothing: float = 0.0,
    gpu_mem_fraction: float = MAX_LORA_GPU_MEM_FRACTION,
):
    device = _resolve_device()
    _require_cuda(device)

    gpu_mem_fraction = min(max(gpu_mem_fraction, 0.01), MAX_LORA_GPU_MEM_FRACTION)
    _cap_gpu_memory(device, gpu_mem_fraction)
    ram_limit = _cap_process_ram()
    if ram_limit:
        print(f"[qlora] Windows RAM 程序上限：約 {ram_limit / 1024**3:.1f} GiB", flush=True)

    pairs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    random.shuffle(pairs)
    if val_data_path is not None:
        train_pairs = pairs
        val_pairs = json.loads(Path(val_data_path).read_text(encoding="utf-8")) or train_pairs
    else:
        split = max(1, int(len(pairs) * (1 - val_split)))
        train_pairs, val_pairs = pairs[:split], pairs[split:] or pairs[:split]

    model, tokenizer, config, replaced = _prepare_model(
        pretrain_dir, device, rank, alpha, dropout, tuple(targets)
    )
    model.label_smoothing = label_smoothing
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(
        f"[qlora] {len(replaced)} 個 Linear 使用 NF4；"
        f"可訓練參數 {sum(p.numel() for p in trainable):,}",
        flush=True,
    )

    train_loader = DataLoader(
        ChatSFTDataset(train_pairs, tokenizer, config["block_size"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ChatSFTDataset(val_pairs, tokenizer, config["block_size"]),
        batch_size=batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    history = _run_epochs(
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        epochs,
        patience,
        device,
        tag="qlora",
        baseline_loss=math.log(tokenizer.vocab_size),
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_adapter_state(model), out_dir / QLORA_ADAPTER_FILE)
    (out_dir / QLORA_CONFIG_FILE).write_text(
        json.dumps({
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "targets": list(targets),
            "quant_type": QUANT_TYPE,
            "double_quant": True,
            "compute_dtype": "float16",
            "pretrain_dir": str(pretrain_dir),
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, tokenizer, history


# ------------------------------------------------------------------------
# 命令列介面 / Command-line interface
def main() -> None:
    parser = argparse.ArgumentParser(description="自建 GPT 的 QLoRA 訓練與對話")
    sub = parser.add_subparsers(dest="cmd", required=True)

    train = sub.add_parser("train", help="以 4-bit NF4 底模訓練 LoRA adapter")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--val-data", type=Path)
    train.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    train.add_argument("--out-dir", type=Path, default=DEFAULT_LORA_DIR / "qlora")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--alpha", type=float, default=16.0)
    train.add_argument("--dropout", type=float, default=0.05)
    train.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    train.add_argument("--val-split", type=float, default=0.1)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--label-smoothing", type=float, default=0.0)
    train.add_argument(
        "--gpu-mem-fraction",
        type=float,
        default=MAX_LORA_GPU_MEM_FRACTION,
        help="LoRA CUDA VRAM 使用比例上限，最高固定為 0.5",
    )

    chat = sub.add_parser("chat", help="以底模與 QLoRA adapter 對話")
    chat.add_argument("--pretrain-dir", type=Path, required=True)
    chat.add_argument("--adapter-dir", type=Path, required=True)
    chat.add_argument("--max-new-tokens", type=int, default=60)

    args = parser.parse_args()
    if args.cmd == "train":
        finetune_qlora(
            args.data,
            args.pretrain_dir,
            args.out_dir,
            args.epochs,
            args.batch_size,
            args.lr,
            rank=args.rank,
            alpha=args.alpha,
            dropout=args.dropout,
            targets=tuple(args.targets),
            val_split=args.val_split,
            patience=args.patience,
            val_data_path=args.val_data,
            label_smoothing=args.label_smoothing,
            gpu_mem_fraction=args.gpu_mem_fraction,
        )
        return

    device = _resolve_device()
    _cap_gpu_memory(device, MAX_LORA_GPU_MEM_FRACTION)
    adapter_dir = Path(args.adapter_dir)
    adapter_config = json.loads((adapter_dir / QLORA_CONFIG_FILE).read_text(encoding="utf-8"))
    model, tokenizer, config, _ = _prepare_model(
        args.pretrain_dir,
        device,
        adapter_config["rank"],
        adapter_config["alpha"],
        adapter_config["dropout"],
        tuple(adapter_config["targets"]),
    )
    _load_adapter(model, adapter_dir)
    model.eval()
    print("QLoRA 對話（空白行結束）")
    while True:
        message = input("你> ").strip()
        if not message:
            break
        ids = (tokenizer.encode(message) + [SEP])[-config["block_size"]:]
        prompt = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.generate(prompt, max_new_tokens=args.max_new_tokens)
        print("sinco>", tokenizer.decode(output[0, len(ids):].tolist()) or "...")


if __name__ == "__main__":
    main()
