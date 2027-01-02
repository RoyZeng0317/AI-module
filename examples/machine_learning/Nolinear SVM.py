from typing import cast
from numpy.typing import NDArray
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC

data, label = make_moons(
        n_samples=200,
        noise=0.2,
        random_state=0,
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
svm_model.fit(dx_train, label_train)
pred = svm_model.predict(dx_test)

print(f"Linear training data accurracy = {svm_model.score(dx_train, label_train)}")
print(f"Linear testing data accurracy = {svm_model.score(dx_test, label_test)}")
print("="*50)
# nolinear SVM create category model, create train data model, for testing data to predict
svm = SVC()
svm.fit(dx_train, label_train)
pred = svm.predict(dx_test)
# print unlinear SVM accuracy
print(f"Nolinear training data accuracy = {svm.score(dx_train, label_train)}")
print(f"Nolinear testing data accuracy = {svm.score(dx_test, label_test)}")