import matplotlib as mpl, matplotlib.pyplot as plt
from sklearn import datasets
from matplotlib.font_manager import FontManager

mpl.rcParams['font.sans-serif'] = ['Microsoft JhengHei']

# create the 300 dot
data, label = datasets.make_blobs(
    n_samples=300,
    n_features=2,
    centers=3,
    random_state=10
)

# draw the data
plt.scatter(data[:, 0], data[:, 1], marker='o', edgecolor='black')

plt.title("K-means clustering", fontsize=16)
plt.show()