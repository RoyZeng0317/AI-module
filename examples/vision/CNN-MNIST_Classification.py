# 匯入函式庫
# import the libraries
# pip install matplotlib numpy tensorflow opencv-python
# import matplotlib.pyplot as plt, numpy as np, tensorflow as tf, tensorflow.keras.backend as K
# .\.conda\python.exe -m pip install matplotlib
# .\.conda\python.exe -m pip install tensorflow
from pathlib import Path
import gzip, string, zipfile
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
# import tensorflow.keras.backend as K (舊版示範)
# 在最新版的 python 中，keras 已被整合到 tensorflow 中，所以我們以直接使用 tensorflow.keras 來匯入 keras 模組
# 因為 Keras 已經是獨立到件，(安裝 tensorflow 時會一起裝好)
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.models import Sequential
# from tensorflow.python.keras.applications.resent import preprocess_input  (舊版示範)
# 在新版的 keras 中，ResNet50 已經被整合到 keras.applications 中，所以我們以直接使用 keras.applications 來匯入 ResNet50 模組
from keras.applications import ResNet50
from keras.applications.resnet import preprocess_input, decode_predictions
from keras import backend as K


# ------------------------------------------------------------------------
# read the dataset
# 讀取資料集
project_dir = Path(__file__).resolve().parents[2]
class_names = string.digits + string.ascii_uppercase + string.ascii_lowercase

# Hyperparameter setting
# 參數設定
batch_size = 256    # batch size (批量)
img_height = 28     # image height  (影像高度)
img_width =28       # image width   (影像寬度)
array = 1           # array (陣列)
activate = 'relu'   # activa function, we use the ReLU (激活函數，我們使用 ReLU)
lr = 0.0001         # Learning_rate learnning (學習率)
num_classes = len(class_names)    # types amount (類別數量)
epochs = 30         # tranning times (訓練次數)

# ------------------------------------------------------------------------
def load_datasets():
    data_dir = project_dir / "EMNIST_Dataset"
    data_dir.mkdir(exist_ok=True)
    path = keras.utils.get_file(
        "gzip.zip", "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
        cache_dir=str(project_dir), cache_subdir=data_dir.name,
        file_hash="58c8d27c78d21e728a6bc7b3cc06412e", hash_algorithm="md5"
    )
    # 只讀 ByClass 訓練集，保留官方測試集供日後評估。
    with zipfile.ZipFile(path) as archive:
        def read_idx(name, header):
            with archive.open(f"gzip/emnist-byclass-train-{name}.gz") as raw:
                with gzip.GzipFile(fileobj=raw) as stream:
                    return np.frombuffer(stream.read(), dtype=np.uint8, offset=header)

        images = read_idx("images-idx3-ubyte", 16).reshape(-1, img_height, img_width, 1)
        labels = read_idx("labels-idx1-ubyte", 8)

    # EMNIST 原始影像的行列相反，僅轉置資料集，外部測試圖片保持原方向。
    images = images.transpose(0, 2, 1, 3)
    if len(images) != len(labels) or not np.array_equal(np.unique(labels), np.arange(num_classes)):
        raise ValueError("EMNIST ByClass 圖片與標籤數量不符，或類別不是 0–61")

    # 固定切出 20% 驗證集，每輪只重新打亂訓練集。
    indices = np.random.default_rng(123).permutation(len(labels))
    val, train = np.split(indices, [len(labels) // 5])
    train_ds = tf.data.Dataset.from_tensor_slices((images[train], labels[train]))
    val_ds = tf.data.Dataset.from_tensor_slices((images[val], labels[val]))
    return (train_ds.shuffle(10000).batch(batch_size).prefetch(tf.data.AUTOTUNE),
            val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE))


# ------------------------------------------------------------------------
# define the model
model = Sequential([
    # layers.Rescaling(正規畫, input_shape=(長, 寬, 維度)),  # 影像歸一化
    layers.Input(shape=(img_height, img_width, array)),
    layers.Rescaling(1./255),
    # 捲積層 (神經元數量, 尺寸, padding = 'valid' or 'same', strides = 步數, activate = 激活函數 ('sigmoid' or 'tanh'))
    layers.Conv2D(32, (3, 3), padding='same', activation=activate),
    # 池化層 (pool_size = 池化尺寸)
    layers.MaxPooling2D((2, 2)),  # 池化層 (尺寸)
    # Dropout = 隨機關閉神經元 (數量)
    layers.Dropout(0.2),
    # 扁平層
    layers.Flatten(),
    # full connection layer 全連接層
    layers.Dense(32, activation=activate),
    layers.Dense(num_classes, activation='softmax')
])

# ------------------------------------------------------------------------
# 訓練模型配置
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),     # 設定優化器以及 Learning_rate
              loss=tf.keras.losses.SparseCategoricalCrossentropy(
                    from_logits=False),  # 設定 loss 計算方式
              metrics=['accuracy'])                                     # 設定 accuracy 計算方式
model.summary()  # 顯示模型摘要

# ------------------------------------------------------------------------
if __name__ == "__main__":
    train_ds, val_ds = load_datasets()
    # 進行模型訓練
    history = model.fit(                                                    # 模型與資料集做結合 (match) 和設定訓練次數
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )

    # ------------------------------------------------------------------------
    # 輸出圖形以便觀察訓練成果
    acc = history.history['accuracy']  # 取得訓練集的準確率
    val_acc = history.history['val_accuracy']  # 取得驗證集的準確率

    loss = history.history['loss']  # 取得訓練集的損失值
    val_loss = history.history['val_loss']  # 取得驗證集的損失值

    epochs_range = range(epochs)  # 設定訓練次數範圍

    plt.figure(figsize=(8, 8))  # 設定圖形大小
    plt.subplot(1, 2, 1)  # 設定圖形位置
    plt.plot(epochs_range, acc, label='Training Accuracy')  # 繪製訓練集準確率曲線
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')  # 繪製驗證集準確率曲線
    plt.legend(loc='lower right')  # 設定圖例位置
    plt.title('Training and Validation Accuracy')  # 設定圖形標題

    plt.subplot(1, 2, 2)  # 設定圖形位置
    plt.plot(epochs_range, loss, label='Training Loss')  # 繪製訓練集損失值曲線
    plt.plot(epochs_range, val_loss, label='Validation Loss')  # 繪製驗證集損失值曲線
    plt.legend(loc='upper right')  # 設定圖例位置
    plt.title('Training and Validation Loss')  # 設定圖形標題
    plt.show()  # 顯示圖形

    # ------------------------------------------------------------------------
    # 選擇測試資料做測試
    img_path = project_dir / "Test_data/5.jpg"  # 可以選擇絕對路徑
    if img_path.is_file():
        img = tf.keras.utils.load_img(
            img_path, target_size=(img_height, img_width),
            color_mode="grayscale"
        )  # 讀取影像並轉換為灰階
        img_array = tf.keras.utils.img_to_array(img)  # 轉換為矩陣
        img_array = tf.expand_dims(img_array, 0)  # create a batch (建立一個批次)

        predictions = model.predict(img_array)  # 預測影像
        score = predictions[0]  # 模型輸出已經是 softmax 機率
        print(score)
        print(
            "這個可能是 {} 的機率是 {:.2f} %"
            .format(class_names[np.argmax(score)], 100 * np.max(score))
        )
    else:
        print(f"找不到測試圖片，略過單張預測：{img_path}")
