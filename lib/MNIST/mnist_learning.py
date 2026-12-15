# 匯入套件庫
# -----------------------------------------------------
import tensorflow as tf, numpy as np, logging
from tensorflow import keras
from keras.utils import to_categorical
# -----------------------------------------------------
tf.get_logger().setLevel(logging.ERROR)
# 亂數種子
tf.random.set_seed(7)
# -----------------------------------------------------
# 參數設定
epochs = 20
batch_size = 1
lr = 0.01
# -----------------------------------------------------
# 載入訓練資料集與訓練資料集
mnist = keras.datasets.mnist
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
# -----------------------------------------------------
# 替樣本作標準化 (standardization)
mean = np.mean(train_images)
stddev = np.std(train_images)
train_images = (train_images - mean) / stddev
test_images = (test_images - mean) / stddev
# -----------------------------------------------------
# 替標籤(正解) 做 one-hot 編碼
train_labels = to_categorical(train_labels, num_classes=10)
test_labels = to_categorical(test_labels, num_classes=10)

initializer = keras.initializers.RandomUniform(
    minval=-0.1, maxval=0.1
)
# -----------------------------------------------------
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    # 隱藏層
    keras.layers.Dense(25, activation='tanh',
                       kernel_initializer=initializer,
                       bias_initializer='zeros'),
    # 輸出層
    keras.layers.Dense(10, activation='sigmoid',
                       kernel_initializer=initializer,
                       bias_initializer='zeros')])
# -----------------------------------------------------
opt = keras.optimizers.SGD(lr)

model.compile(loss='mean_squared_error', optimizer = opt, metrics = ['accuracy'])

history = model.fit(train_images, train_labels, validation_data=(
    test_images,
    test_labels),
    epochs=epochs,
    batch_size=batch_size,
    verbose=2,
    shuffle=True
)
# -----------------------------------------------------
model.summary()