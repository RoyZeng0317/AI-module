# 匯入函式庫
# Import libraries
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, layers


# ------------------------------------------------------------------------
# 讀取資料集 / Read the dataset
project_dir = Path(__file__).resolve().parents[1]
train_data_dir = project_dir / "MNIST_Dataset/MNIST_Training"


# ------------------------------------------------------------------------
# 參數設定 / Hyperparameter settings
batch_size = 128
img_height = 28
img_width = 28
epochs = 10
learning_rate = 0.001


# ------------------------------------------------------------------------
# 載入訓練集與驗證集 / Load training and validation datasets
train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
    train_data_dir,
    validation_split=0.2,
    subset="both",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode="grayscale",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("分類類別：", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


# ------------------------------------------------------------------------
# 建立 LSTM 模型 / Build the LSTM model
# 每張 28×28 灰階圖片視為 28 個時間步，每步有 28 個像素值。
# Each 28×28 grayscale image is treated as 28 steps with 28 pixel values per step.
model = Sequential([
    layers.Input(shape=(img_height, img_width, 1)),
    layers.Rescaling(1.0 / 255),
    layers.Reshape((img_height, img_width)),
    layers.LSTM(64),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(num_classes, activation="softmax"),
])


# ------------------------------------------------------------------------
# 設定模型訓練方式 / Configure model training
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()


# ------------------------------------------------------------------------
# 訓練模型 / Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
)


# ------------------------------------------------------------------------
# 繪製訓練結果 / Plot training results
epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, history.history["accuracy"], label="Training Accuracy")
plt.plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy")
plt.legend(loc="lower right")
plt.title("Training and Validation Accuracy")

plt.subplot(1, 2, 2)
plt.plot(epochs_range, history.history["loss"], label="Training Loss")
plt.plot(epochs_range, history.history["val_loss"], label="Validation Loss")
plt.legend(loc="upper right")
plt.title("Training and Validation Loss")
plt.show()


# ------------------------------------------------------------------------
# 測試單張圖片 / Test one image
img_path = project_dir / "Test_data/5.jpg"
if img_path.is_file():
    img = tf.keras.utils.load_img(
        img_path,
        target_size=(img_height, img_width),
        color_mode="grayscale",
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    score = model.predict(img_array, verbose=0)[0]
    print("預測機率：", score)
    print(
        f"預測結果：{class_names[np.argmax(score)]}，"
        f"機率 {100 * np.max(score):.2f}%"
    )
else:
    print(f"找不到測試圖片，略過單張預測：{img_path}")
