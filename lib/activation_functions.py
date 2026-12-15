from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    x = np.linspace(-6, 6, 601)
    curves = {
        "Tanh": np.tanh(x),
        "Sigmoid": 1 / (1 + np.exp(-x)),
        "ReLU": np.maximum(0, x),
        "Leaky ReLU (alpha = 0.1)": np.where(x >= 0, x, 0.1 * x),
        "Softplus": np.logaddexp(0, x),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, layout="constrained")
    fig.suptitle("Activation functions", fontsize=18)

    for ax, (name, y) in zip(axes.flat, curves.items()):
        ax.plot(x, y, color="#176b87", linewidth=2)
        ax.set_title(name)
        ax.set_ylabel("Output")

    axes[0, 0].axhline(-1, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 0].axhline(1, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 1].axhline(1, color="gray", linestyle="--", linewidth=0.8)

    # Softmax 同時看三個分數，只有第一個分數 x 會變動。
    logits = np.column_stack((x, np.zeros_like(x), np.ones_like(x)))
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = scores / scores.sum(axis=1, keepdims=True)
    ax = axes[1, 2]
    ax.plot(x, probabilities, linewidth=2, label=["logit = x", "logit = 0", "logit = 1"])
    ax.set_title("Softmax with logits [x, 0, 1]")
    ax.set_ylabel("Probability")
    ax.legend(loc="center left")

    for ax in axes.flat:
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("Input x")

    fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)
    plt.show()


if __name__ == "__main__":
    main()
