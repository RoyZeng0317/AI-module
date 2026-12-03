import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray
from typing import cast
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data, label, centers = cast(
    tuple[NDArray, NDArray, NDArray],
    make_blobs(
        n_samples=200,
        n_features=2,
        centers=2,
        random_state=0,
        return_centers=True
    ),
)

d_sta = StandardScaler().fit_transform(data)    # stnad
dx_train, dx_test, label_train, label_test = train_test_split(
    d_sta,
    label,
    test_size=0.2,
    random_state=0
)

x_min, x_max = d_sta[:, 0].min() - 1, d_sta[:, 0].max() + 1
y_min, y_max = d_sta[:, 1].min() - 1, d_sta[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02),
)

grid = np.c_[xx.ravel(), yy.ravel()]

# 建立分類學習
# create the category to learning
lo_model = LogisticRegression()

# 建立訓練
# create the training
lo_model.fit(dx_train, label_train)
# predict for the testing data
pred = lo_model.predict(dx_test)
# 建立網格
region = lo_model.predict(grid).reshape(xx.shape)
# print the predict data of label
print(pred)
# print the accuracy
print(f"Training data accuracy = {lo_model.score(dx_train, label_train)}")
print(f"Testing data accuracy = {lo_model.score(dx_test, label_test)}")

plt.contour(xx, yy, region, alpha=0.25, cmap="coolwarm")
plt.scatter(dx_train[:, 0], 
            dx_train[:, 1],
            c=label_train,
            cmap="coolwarm",
            marker="x",
            label="Training data",)
plt.scatter(dx_test[:, 0], dx_test[:, 1], c=label_test, cmap="coolwarm", marker="x", label="Testing data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.xticks(np.arange(x_min, x_max + 0.5, 0.5))
plt.yticks(np.arange(y_min, y_max + 0.5, 0.5))
plt.title("Logitstic Regression")
plt.legend()
plt.grid(True)
plt.savefig("result.png")
plt.show()