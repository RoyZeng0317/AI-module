"""LoRA（Low-Rank Adaptation）for sinco's from-scratch GPT (`transformer_chat.py`).

純自己實作，不依賴 peft / 任何外部 AI 套件（Rule 06）。

做法：凍結整顆預訓練 GPT，只在每個 Block 的 Linear 旁加一組低秩 (A, B)
矩陣，`y = W x + (alpha / r) * B(A(x))`。B 初始為 0，所以訓練起點與原模型
完全相同。只訓練 A/B（通常 <5% 參數），VRAM 與 optimizer state 都小很多，
很適合 RTX 4060 8G 上用小資料集（角色語氣、領域對話）微調，而且 adapter
檔案只有幾百 KB，可以一個底模搭配多個 adapter。

用法：
    # 訓練 adapter（並順手輸出可直接被 transformer_chat.reply() 載入的合併 checkpoint）
    python tranning/lora.py train --data data/dialogue/pairs.json --pretrain-dir tranning/gpt_pretrain_runs_v2 \
        --out-dir tranning/gpt_lora_runs --rank 8 --epochs 30

    # 把已存的 adapter 合併進底模，輸出完整 checkpoint
    python tranning/lora.py merge --pretrain-dir <底模> --adapter-dir <adapter 目錄> --out-dir <輸出>

    # 直接用「底模 + adapter」對話（不合併）
    python tranning/lora.py chat --pretrain-dir <底模> --adapter-dir <adapter 目錄>

注意：預設不掛在 `head`（與 tok_emb 權重共用）與 embedding 上。
"""
from __future__ import annotations

import argparse, json, math, random, torch, torch.nn as nn, torch.nn.functional as F
import ctypes
import sys
from pathlib import Path
from bpe_tokenizer import BPETokenizer, SEP
from torch.utils.data import DataLoader, Dataset

from transformer_chat import (
    DEFAULT_FINETUNE_DIR,
    DEFAULT_PRETRAIN_DIR,
    ChatSFTDataset,
    GPT,
    _cap_gpu_memory,
    _resolve_device,
    _run_epochs,
)

# ------------------------------------------------------------------------
# LoRA 參數設定 / LoRA settings
DEFAULT_LORA_DIR = Path(__file__).resolve().parent / "gpt_lora_runs"
MAX_LORA_GPU_MEM_FRACTION = 0.5
MAX_LORA_RAM_FRACTION = 0.5
ADAPTER_FILE = "lora_adapter.pt"
ADAPTER_CONFIG = "lora_config.json"
_RAM_JOB_HANDLE = None

# GPT 內 Linear 的名稱結尾：attn.qkv / attn.proj / mlp.net.0 / mlp.net.2
DEFAULT_TARGETS = ("attn.qkv", "attn.proj", "mlp.net.0", "mlp.net.2")


# ------------------------------------------------------------------------
# 定義 LoRA 層 / Define the LoRA layer
class LoRALinear(nn.Module):
    """包住一個（會被凍結的）nn.Linear，外加低秩更新 B·A。"""

    def __init__(
        self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0
    ):
        super().__init__()
        if r < 1:
            raise ValueError(f"rank 必須 >= 1，收到 {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scale

    def to_linear(self) -> nn.Linear:
        """回傳一個已把低秩更新加進權重的普通 nn.Linear（不修改本層）。"""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
        )
        merged = merged.to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        with torch.no_grad():
            merged.weight.copy_(self.base.weight + self.delta_weight())
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, new)


def _cap_process_ram(fraction: float = MAX_LORA_RAM_FRACTION) -> int | None:
    """Windows: cap this process's working set and committed memory."""
    global _RAM_JOB_HANDLE
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint32) for name in ("length", "load")] + [
            (name, ctypes.c_uint64)
            for name in (
                "total_phys", "avail_phys", "total_page_file", "avail_page_file",
                "total_virtual", "avail_virtual", "avail_extended_virtual",
            )
        ]

    class BasicLimit(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_int64),
            ("per_job_time", ctypes.c_int64),
            ("flags", ctypes.c_uint32),
            ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t),
            ("active_processes", ctypes.c_uint32),
            ("affinity", ctypes.c_size_t),
            ("priority_class", ctypes.c_uint32),
            ("scheduling_class", ctypes.c_uint32),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes",
        )]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimit),
            ("io", IoCounters),
            ("process_memory_limit", ctypes.c_size_t),
            ("job_memory_limit", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessWorkingSetSize.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.GetProcessWorkingSetSize.restype = ctypes.c_int
    kernel32.SetProcessWorkingSetSize.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ]
    kernel32.SetProcessWorkingSetSize.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    def raise_last_error(action: str) -> None:
        raise ctypes.WinError(ctypes.get_last_error(), action)

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise_last_error("讀取實體 RAM 容量失敗")
    limit = int(status.total_phys * fraction)
    process = kernel32.GetCurrentProcess()
    old_min, old_max = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel32.GetProcessWorkingSetSize(
        process, ctypes.byref(old_min), ctypes.byref(old_max)
    ):
        raise_last_error("讀取程序 RAM 限制失敗")

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise_last_error("建立 RAM 限制失敗")
    working_set_changed = False
    try:
        if not kernel32.SetProcessWorkingSetSize(process, old_min.value, limit):
            raise_last_error("設定程序實體 RAM 上限失敗")
        working_set_changed = True

        info = ExtendedLimit()
        info.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.process_memory_limit = limit
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise_last_error("設定程序提交記憶體上限失敗")
        if not kernel32.AssignProcessToJobObject(job, process):
            raise_last_error("套用程序記憶體上限失敗")
    except Exception:
        if working_set_changed:
            kernel32.SetProcessWorkingSetSize(process, old_min.value, old_max.value)
        kernel32.CloseHandle(job)
        raise

    _RAM_JOB_HANDLE = job  # 保留 handle，直到訓練程序結束。
    return limit


def apply_lora(
    model: GPT,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> list[str]:
    """就地把 model.blocks 裡符合 targets 的 Linear 換成 LoRALinear，
    並凍結其餘全部參數。回傳被替換的層名稱。"""
    for p in model.parameters():
        p.requires_grad = False
    replaced = []
    for name, module in list(model.named_modules()):
        if (
            isinstance(module, nn.Linear)
            and name.startswith("blocks.")
            and any(name.endswith(target) for target in targets)
        ):
            _set_submodule(model, name, LoRALinear(module, r, alpha, dropout))
            replaced.append(name)
    if not replaced:
        raise ValueError(f"找不到符合 {targets} 的 Linear 層，無法套用 LoRA。")
    # 將新建的 LoRALinear 放到與底模相同的裝置 / Match the base model's device.
    dev = next(model.parameters()).device
    model.to(dev)
    return replaced


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if "lora_A" in key or "lora_B" in key
    }


def merge_lora(model: GPT) -> GPT:
    """就地把所有 LoRALinear 換回普通 nn.Linear（權重已合併）。之後 state_dict
    與原版 GPT 完全同形，可直接 torch.save 給 transformer_chat._load_gpt 用。"""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            _set_submodule(model, name, module.to_linear())
    for p in model.parameters():
        p.requires_grad = True
    return model


def save_adapter(
    model: nn.Module,
    out_dir: Path,
    r: int,
    alpha: float,
    targets: tuple[str, ...],
    pretrain_dir: Path | None = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), out_dir / ADAPTER_FILE)
    (out_dir / ADAPTER_CONFIG).write_text(json.dumps({
        "r": r, "alpha": alpha, "targets": list(targets),
        "pretrain_dir": str(pretrain_dir) if pretrain_dir else None,
    }, indent=2), encoding="utf-8")


def load_adapter(
    model: GPT, adapter_dir: Path, device: str | None = None
) -> GPT:
    """對一個「乾淨的」GPT 套上 LoRA 結構並載入 adapter 權重。"""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    apply_lora(model, cfg["r"], cfg["alpha"], 0.0, tuple(cfg["targets"]))
    state = torch.load(adapter_dir / ADAPTER_FILE, map_location=device or "cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"adapter 含有底模不存在的層（底模/rank 不符？）：{unexpected[:3]}")
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing:
        raise ValueError(f"adapter 缺少 LoRA 權重：{lora_missing[:3]}")
    return model


def _load_base(pretrain_dir: Path, device: str, dropout: float | None = None):
    pretrain_dir = Path(pretrain_dir)
    tokenizer = BPETokenizer.load(pretrain_dir)
    config = json.loads((pretrain_dir / "config.json").read_text(encoding="utf-8"))
    model = GPT(tokenizer.vocab_size, config["block_size"], config["n_layer"], config["n_embd"],
                config["n_head"], config.get("dropout", 0.0) if dropout is None else dropout)
    model.load_state_dict(torch.load(pretrain_dir / "model.pt", map_location=device))
    return model.to(device), tokenizer, config


# ------------------------------------------------------------------------
# 訓練 LoRA / Train LoRA
def finetune_lora(
    data_path: Path,
    pretrain_dir: Path = DEFAULT_PRETRAIN_DIR,
    out_dir: Path = DEFAULT_LORA_DIR,
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    rank: int = 8,
    alpha: float = 16.0,
    lora_dropout: float = 0.05,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    val_split: float = 0.1,
    patience: int = 8,
    val_data_path: Path | None = None,
    label_smoothing: float = 0.0,
    merge: bool = True,
    device: str | None = None,
    gpu_mem_fraction: float | None = MAX_LORA_GPU_MEM_FRACTION,
):
    """用 LoRA 微調 pretrain_dir 的底模。

    out_dir/ 會有：lora_adapter.pt + lora_config.json（adapter 本體）；若
    merge=True 另有 tokenizer / config.json / model.pt / history.json，格式與
    transformer_chat.finetune() 輸出相同，可直接 `transformer_chat.reply(out_dir=...)`。
    """
    device = _resolve_device(device)
    # LoRA 的 CUDA VRAM 配置上限固定不超過 50%。
    gpu_mem_fraction = (
        MAX_LORA_GPU_MEM_FRACTION
        if gpu_mem_fraction is None or gpu_mem_fraction <= 0
        else min(gpu_mem_fraction, MAX_LORA_GPU_MEM_FRACTION)
    )
    _cap_gpu_memory(device, gpu_mem_fraction)
    ram_limit = _cap_process_ram()
    if ram_limit:
        print(f"[lora] Windows RAM 程序上限：約 {ram_limit / 1024**3:.1f} GiB", flush=True)
    pairs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    random.shuffle(pairs)
    if val_data_path is not None:
        train_pairs = pairs
        val_pairs = json.loads(Path(val_data_path).read_text(encoding="utf-8")) or train_pairs
    else:
        split = max(1, int(len(pairs) * (1 - val_split)))
        train_pairs, val_pairs = pairs[:split], pairs[split:] or pairs[:split]

    model, tokenizer, config = _load_base(pretrain_dir, device)
    model.label_smoothing = label_smoothing
    block_size = config["block_size"]
    replaced = apply_lora(model, rank, alpha, lora_dropout, tuple(targets))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[lora] {len(replaced)} 層加上 LoRA (r={rank}, alpha={alpha}); "
        f"可訓練參數 {n_train:,} / {n_total:,} "
        f"({n_train / max(n_total, 1):.1%})",
        flush=True,
    )

    train_loader = DataLoader(
        ChatSFTDataset(train_pairs, tokenizer, block_size),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ChatSFTDataset(val_pairs, tokenizer, block_size),
        batch_size=batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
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
        tag="lora",
        baseline_loss=math.log(tokenizer.vocab_size),
    )

    out_dir = Path(out_dir)
    save_adapter(model, out_dir, rank, alpha, tuple(targets), Path(pretrain_dir))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    if merge:
        merge_lora(model)
        tokenizer.save(out_dir)
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        torch.save(model.state_dict(), out_dir / "model.pt")
    return model, tokenizer, history


# ------------------------------------------------------------------------
# 合併 Adapter / Merge the adapter
def merge_adapter_to_checkpoint(
    pretrain_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    device: str | None = None,
) -> Path:
    device = _resolve_device(device)
    model, tokenizer, config = _load_base(pretrain_dir, device)
    load_adapter(model, adapter_dir, device)
    merge_lora(model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_dir)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    torch.save(model.state_dict(), out_dir / "model.pt")
    return out_dir


# ------------------------------------------------------------------------
# 命令列介面 / Command-line interface
def main():
    parser = argparse.ArgumentParser(description="sinco GPT 的 LoRA 微調 / 合併 / 對話")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="訓練 LoRA adapter")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--val-data", type=Path, default=None)
    t.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    t.add_argument("--out-dir", type=Path, default=DEFAULT_LORA_DIR)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--alpha", type=float, default=16.0)
    t.add_argument("--lora-dropout", type=float, default=0.05)
    t.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    t.add_argument("--val-split", type=float, default=0.1)
    t.add_argument("--patience", type=int, default=8)
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--no-merge", action="store_true", help="只存 adapter，不輸出合併後完整 checkpoint")
    t.add_argument(
        "--gpu-mem-fraction",
        type=float,
        default=MAX_LORA_GPU_MEM_FRACTION,
        help="LoRA CUDA VRAM 使用上限比例；最高固定為 0.5",
    )

    m = sub.add_parser("merge", help="把 adapter 合併進底模")
    m.add_argument("--pretrain-dir", type=Path, required=True)
    m.add_argument("--adapter-dir", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)

    c = sub.add_parser("chat", help="底模 + adapter 互動對話（不合併）")
    c.add_argument("--pretrain-dir", type=Path, required=True)
    c.add_argument("--adapter-dir", type=Path, required=True)
    c.add_argument("--max-new-tokens", type=int, default=60)

    args = parser.parse_args()
    if args.cmd == "train":
        finetune_lora(args.data, args.pretrain_dir, args.out_dir, args.epochs, args.batch_size,
                      args.lr, rank=args.rank, alpha=args.alpha, lora_dropout=args.lora_dropout,
                      targets=tuple(args.targets), val_split=args.val_split, patience=args.patience,
                      val_data_path=args.val_data, label_smoothing=args.label_smoothing,
                      merge=not args.no_merge, gpu_mem_fraction=args.gpu_mem_fraction)
    elif args.cmd == "merge":
        print("已輸出合併 checkpoint：", merge_adapter_to_checkpoint(args.pretrain_dir, args.adapter_dir, args.out_dir))
    else:
        device = _resolve_device()
        model, tokenizer, config = _load_base(args.pretrain_dir, device)
        load_adapter(model, args.adapter_dir, device)
        model.eval()
        print("LoRA 對話（空白行結束）")
        while True:
            msg = input("你> ").strip()
            if not msg:
                break
            ids = (tokenizer.encode(msg) + [SEP])[-config["block_size"]:]
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(idx, max_new_tokens=args.max_new_tokens)
            print("sinco>", tokenizer.decode(out[0, len(ids):].tolist()) or "...")


if __name__ == "__main__":
    main()
