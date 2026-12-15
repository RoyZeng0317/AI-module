import cv2
import matplotlib.pyplot as plt

# 讀取影像
img = cv2.imread("test.png")

# 灰階轉換
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 直方圖均衡化
hist = cv2.equalizeHist(gray)

# CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)
enhanced = clahe.apply(gray)

# 高斯濾波
blur = cv2.GaussianBlur(gray, (5, 5), 0)

images = [gray, hist, enhanced, blur]

titles = [
    "Grayscale",
    "Histogram Equalization",
    "CLAHE",
    "Gaussian Filter"
]

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()