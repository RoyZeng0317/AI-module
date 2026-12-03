"""把訓練的 history.json（[{epoch, train_loss, val_loss}, ...]）畫成折線圖視窗。

transformer_chat.py / lora.py 訓練完都會在 out_dir 寫 history.json，通用。

    python tranning/plot_history.py tranning/gpt_lora_runs
    python tranning/plot_history.py tranning/gpt_lora_runs/history.json --save loss.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

# Windows 繁中字型優先，找不到就退回預設（不會報錯，只是中文可能變方框）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_history(history: list[dict], title: str = "訓練 Loss 曲線", save: Path | None = None, show: bool = True):
    epochs = [h["epoch"] for h in history]
    train = [h["train_loss"] for h in history]
    val = [h["val_loss"] for h in history]
    best = min(range(len(val)), key=val.__getitem__)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train, marker="o", ms=3, label="train loss")
    ax.plot(epochs, val, marker="o", ms=3, label="val loss")
    ax.axvline(epochs[best], color="gray", ls="--", lw=1)
    ax.annotate(f"最佳 val={val[best]:.4f}\n(epoch {epochs[best]})", (epochs[best], val[best]),
                textcoords="offset points", xytext=(12, 18), arrowprops=dict(arrowstyle="->"))
    # train 明顯低於 val 的區段 = 過擬合徵兆，淡色標出
    gap_start = next((e for e, t, v in zip(epochs, train, val) if v > t * 1.3), None)
    if gap_start is not None:
        ax.axvspan(gap_start, epochs[-1], color="red", alpha=0.07, label="val > 1.3×train（疑似過擬合）")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
    return fig


def plot_compare(runs: dict[str, list[dict]], save: Path | None = None, show: bool = True):
    """多個 run 疊圖：實線 = val loss（純交叉熵，可互相比較），
    虛線 = train loss（有 label smoothing 的 run 會偏高，只看趨勢）。"""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (name, hist) in enumerate(runs.items()):
        color = f"C{i}"
        ep = [h["epoch"] for h in hist]
        val = [h["val_loss"] for h in hist]
        b = min(range(len(val)), key=val.__getitem__)
        ax.plot(ep, val, color=color, marker="o", ms=3, label=f"{name} val（最佳 {val[b]:.4f} @ {ep[b]}）")
        ax.plot(ep, [h["train_loss"] for h in hist], color=color, ls="--", alpha=0.45, label=f"{name} train")
        ax.scatter([ep[b]], [val[b]], color=color, s=60, zorder=5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("LoRA 多組訓練比較（實線 val／虛線 train）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
    return fig


def _read(path: Path) -> tuple[str, list[dict]]:
    f = path / "history.json" if path.is_dir() else path
    return f.parent.name, json.loads(f.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description="畫訓練 loss 折線圖（給多個資料夾就疊圖比較）")
    p.add_argument("path", type=Path, nargs="+", help="history.json 或包含它的資料夾，可多個")
    p.add_argument("--save", type=Path, default=None, help="另存成圖片")
    p.add_argument("--no-show", action="store_true", help="不開視窗（搭配 --save）")
    args = p.parse_args()
    runs = dict(_read(x) for x in args.path)
    if len(runs) == 1:
        name, hist = next(iter(runs.items()))
        plot_history(hist, title=f"訓練 Loss 曲線 — {name}", save=args.save, show=not args.no_show)
    else:
        plot_compare(runs, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
