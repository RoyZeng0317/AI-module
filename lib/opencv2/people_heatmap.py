"""偵測影像中的人類與動物，並以信心值熱圖標示位置。"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from web.backend.detector import detect

ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="輸入圖片路徑")
    args = parser.parse_args()

    try:
        image_bytes = args.image.read_bytes()
    except OSError as error:
        parser.error(f"無法讀取圖片檔案：{error}")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"無法讀取圖片：{args.image}")

    height, width = image.shape[:2]
    heat = np.zeros((height, width), dtype=np.float32)
    found = []
    for item in detect(image, weights=str(ROOT / "yolo26n.pt")):
        label = item["label"]
        if label != "person" and label not in ANIMALS:
            continue
        x1, y1, x2, y2 = map(int, item["box"])
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        confidence = item["confidence"]
        xs = np.linspace(-1, 1, x2 - x1, dtype=np.float32)
        ys = np.linspace(-1, 1, y2 - y1, dtype=np.float32)
        spot = confidence * np.exp(-2 * (ys[:, None] ** 2 + xs[None, :] ** 2))
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], spot)
        kind = "人類" if label == "person" else "動物"
        found.append((x1, y1, kind, label, confidence))

    # 將連續熱度正規化到 0–1，做成疊在原圖上的色階。
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title("人類／動物偵測熱力圖")
    ax.axis("off")

    if found:
        normalized = np.empty_like(heat)
        cv2.normalize(cv2.GaussianBlur(heat, (0, 0), 4), normalized, 0, 1, cv2.NORM_MINMAX)
        layer = ax.imshow(normalized, cmap="jet", alpha=0.58, vmin=0, vmax=1)
        fig.colorbar(layer, ax=ax, label="正規化偵測熱度（0–1）")
        for x, y, kind, label, confidence in found:
            ax.text(x, max(0, y - 6), f"{kind}: {label} {confidence:.0%}", color="white",
                    bbox={"facecolor": "black", "alpha": 0.7, "pad": 3})
    else:
        ax.text(12, 30, "未偵測到人類或動物", color="white",
                bbox={"facecolor": "black", "alpha": 0.7, "pad": 4})

    destination = ROOT / "output/image-processing/people_heatmap" / f"{args.image.stem}_heatmap.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"偵測到 {len(found)} 個人類／動物；熱圖已儲存：{destination}")
    for _, _, kind, label, confidence in found:
        print(f"{kind}: {label} {confidence:.0%}")


if __name__ == "__main__":
    main()
