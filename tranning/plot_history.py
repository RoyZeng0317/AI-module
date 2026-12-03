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


def main():
    p = argparse.ArgumentParser(description="畫訓練 loss 折線圖")
    p.add_argument("path", type=Path, help="history.json 或包含它的資料夾")
    p.add_argument("--save", type=Path, default=None, help="另存成圖片")
    p.add_argument("--no-show", action="store_true", help="不開視窗（搭配 --save）")
    args = p.parse_args()
    path = args.path / "history.json" if args.path.is_dir() else args.path
    history = json.loads(path.read_text(encoding="utf-8"))
    plot_history(history, title=f"訓練 Loss 曲線 — {path.parent.name}", save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
