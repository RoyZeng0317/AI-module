import argparse, cv2, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def show_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    original, brightness, values, histogram, edges, points, manual, auto, inverse = axes.flat
    original.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    brightness.imshow(gray, cmap="gray", vmin=0, vmax=255)

    # 以原圖座標標示中央 7×7 像素，點選灰階圖可換位置。
    def inspect(x, y):
        h, w = gray.shape
        x, y = max(0, min(x - 3, w - 7)), max(0, min(y - 3, h - 7))
        patch = gray[y:y + 7, x:x + 7]
        values.clear()
        values.imshow(patch, cmap="gray", vmin=0, vmax=255)
        values.set_xticks(range(patch.shape[1]), range(x, x + patch.shape[1]))
        values.set_yticks(range(patch.shape[0]), range(y, y + patch.shape[0]))
        for (row, col), value in np.ndenumerate(patch):
            values.text(col, row, str(value), ha="center", va="center",
                        color="white" if value < 128 else "black")
        values.set_title("Pixel values (x, y)")
        fig.canvas.draw_idle()

    # 灰階值大於門檻為白，其餘為黑。反相圖適合白底深色線條。
    threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    for ax, pixels, title in ((auto, mask, "Otsu"), (inverse, cv2.bitwise_not(mask), "Inverse Otsu")):
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{title} (T = {int(threshold)})")
        ax.axis("off")

    marker = histogram.axvline(127, color="red")
    binary = manual.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    manual.axis("off")

    def set_threshold(t):
        binary.set_data(cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1])
        manual.set_title(f"Manual (gray > {t})")
        marker.set_xdata([t, t])
        fig.canvas.draw_idle()

    def select(event):
        if event.inaxes is brightness and event.button == 1:
            inspect(round(event.xdata), round(event.ydata))
        elif event.inaxes is histogram and event.button == 1:
            set_threshold(max(0, min(255, round(event.xdata))))

    inspect(gray.shape[1] // 2, gray.shape[0] // 2)
    fig.canvas.mpl_connect("button_press_event", select)
    histogram.bar(np.arange(256), np.bincount(gray.ravel(), minlength=256), width=1)
    histogram.set(xlabel="Gray level (0-255)", ylabel="Pixel count", xlim=(-0.5, 255.5))
    histogram.set_title("Click to set threshold")
    set_threshold(127)

    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges.imshow(cv2.Canny(smooth, 50, 150), cmap="gray", vmin=0, vmax=255)
    corners = cv2.goodFeaturesToTrack(smooth, maxCorners=100, qualityLevel=0.01, minDistance=10)
    points.imshow(gray, cmap="gray", vmin=0, vmax=255)
    if corners is not None:
        points.scatter(*corners[:, 0].T, s=18, facecolors="none", edgecolors="red")
    for ax, title in zip((original, brightness, edges, points),
                         ("Original", "Grayscale (click to inspect)", "Canny edges", "Shi-Tomasi corners")):
        ax.set_title(title)
        ax.axis("off")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查看灰階值、二值化、邊緣與角點")
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "opencv2/penguins.jpg")
    path = parser.parse_args().input
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"無法解碼圖片：{path}")
    show_features(image)
