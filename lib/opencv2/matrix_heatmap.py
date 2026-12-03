"""將 MatrixA 經 Filter1 卷積後，以正規化灰階矩陣顯示。"""
import matplotlib.pyplot as plt

from convolution import FILTERS, MATRIX_A, convolve


result = convolve(MATRIX_A, FILTERS["filter1"])
low, high = min(map(min, result)), max(map(max, result))
normalized = [[(value - low) / (high - low) if high > low else 0
               for value in row] for row in result]

image = plt.imshow(normalized, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
plt.title("MatrixA - Filter1")
plt.colorbar(image, label="Normalized value")
plt.tight_layout()
plt.show()
