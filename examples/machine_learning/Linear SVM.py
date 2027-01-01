from typing import cast
from numpy.typing import NDArray
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

data, label,centers = cast(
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
# 分割數據為訓練數據和測試數據
# split the data for training data and testing data
dx_train, dx_test, label_train, label_test = train_test_split(
    d_sta,
    label,
    test_size=0.2,
    random_state=0
)
# create the traning data modle
svm_model = LinearSVC()
# print the data of label
svm_model.fit(dx_train, label_train)
# predict the data for testing
pred = svm_model.predict(dx_test)
# print the data label for testing
print(label_test)
# print the data label for predict
print(pred)
# print the accuracy
print(f"Training data accuracy = {svm_model.score(dx_train, label_train)}")
print(f"Testing data accuracy = {svm_model.score(dx_test, label_test)}")