from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data, label = datasets.load_iris(return_X_y=True)
# split the data for training data and testing data
# 分割數據為訓練數據和測試數據
dx_train, dx_test, label_train, label_test = train_test_split(
    data,
    label,
    test_size=0.2,
    random_state=0
)
# create the random forest model
# 建立隨機森林模型
forest_model = RandomForestClassifier()
# create the traning data modle
forest_model.fit(dx_train, label_train)
# predict the testing data
pred = forest_model.predict(dx_test)
# print the training data accuracy
# 輸出訓練數據準確率
print(f"Training data accuracy = {forest_model.score(dx_train, label_train)}")
# print the testing data accuracy
# 輸出測試數據準確率
print(f"Testing data accuracy = {forest_model.score(dx_test, label_test)}")