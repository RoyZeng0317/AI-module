from numpy.typing import NDArray
from typing import cast
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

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
d_sta = StandardScaler().fit_transform(data)
# 分割數據為訓練數據和測試數據
# split the data for training data and testing data
dx_train, dx_test, label_train, label_test = train_test_split(
    d_sta,
    label,
    test_size=0.2,
    random_state=0
)
# 建立分類學習
# create the category to learning
k_model = KNeighborsClassifier(n_neighbors=5)   # k = 5
# 建立訓練
# create the training
k_model.fit(dx_train, label_train)
# predict for the testing data
pred = k_model.predict(dx_test)
# print the predict data of label
print(pred)
# print the accuracy
print(f"Training data accuracy = {k_model.score(dx_train, label_train)}")
print(f"Testing data accuracy = {k_model.score(dx_test, label_test)}")