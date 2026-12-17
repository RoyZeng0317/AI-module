# 匯入函式庫
# import the libraries
# pip install matplotlib numpy tensorflow opencv-python
# import matplotlib.pyplot as plt, numpy as np, tensorflow as tf, tensorflow.keras.backend as K
# .\.conda\python.exe -m pip install matplotlib
# .\.conda\python.exe -m pip install tensorflow
from pathlib import Path
import gzip, hashlib, shutil, string, zipfile
from urllib.request import Request, urlopen
import runpy
import numpy as np
import tensorflow as tf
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
n_splits = 5
epochs = 30         # tranning times (訓練次數)

# ------------------------------------------------------------------------
def load_datasets():
    data_dir = project_dir / "EMNIST_Dataset"
    data_dir.mkdir(exist_ok=True)
    path = data_dir / "gzip.zip"
    source = path
    if not path.exists():
        source = path.with_suffix(".zip.part")
        request = Request("https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
                          headers={"User-Agent": "Mozilla/5.0"})
        print("下載 EMNIST 至", source)
        with urlopen(request, timeout=120) as response, source.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
    with source.open("rb") as archive:
        if hashlib.file_digest(archive, "md5").hexdigest() != "58c8d27c78d21e728a6bc7b3cc06412e":
            raise ValueError(f"EMNIST 校驗失敗，請檢查或移走 {source} 後重試")
    if source != path:
        source.replace(path)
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

    return images, labels


def stratified_folds(labels, k=n_splits):
    # 打亂後依類別穩定排序，輪流分派到各折。
    indices = np.random.default_rng(123).permutation(len(labels))
    ordered = indices[np.argsort(labels[indices], kind="stable")]
    folds = np.empty(len(labels), dtype=np.int32)
    folds[ordered] = np.arange(len(labels)) % k
    for i in range(k):
        yield indices[folds[indices] != i], indices[folds[indices] == i]


def make_dataset(images, labels, indices, training=False):
    ds = tf.data.Dataset.from_tensor_slices((images[indices], labels[indices]))
    if training:
        ds = ds.shuffle(10000)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# define the model
def build_model():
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
    return model


def cross_validate(images, labels, img_array=None):
    histories, predictions = [], []
    for fold, (train, val) in enumerate(stratified_folds(labels), 1):
        K.clear_session()
        model = build_model()
        if fold == 1:
            model.summary()  # 顯示模型摘要
        print(f"Fold {fold}/{n_splits}：訓練 {len(train)}，驗證 {len(val)}")
        # 進行模型訓練
        history = model.fit(  # 模型與資料集做結合 (match) 和設定訓練次數
            make_dataset(images, labels, train, training=True),
            validation_data=make_dataset(images, labels, val),
            epochs=epochs
        ).history
        histories.append(history)
        print(f"Fold {fold} 驗證準確率 {history['val_accuracy'][-1]:.2%}")
        if img_array is not None:
            predictions.append(model.predict(img_array, verbose=0)[0])  # 預測影像
    scores = [h["val_accuracy"][-1] for h in histories]
    print(f"{n_splits} 折驗證準確率：平均 {np.mean(scores):.2%}，標準差 {np.std(scores):.2%}")
    return {key: np.mean([h[key] for h in histories], axis=0) for key in histories[0]}, predictions


if __name__ == "__main__":
    images, labels = load_datasets()
    img_array = None
    # 選擇測試資料做測試
    img_path = project_dir / "Test_data/5.jpg"  # 可以選擇絕對路徑
    if img_path.is_file():
        img = tf.keras.utils.load_img(
            img_path, target_size=(img_height, img_width),
            color_mode="grayscale"
        )  # 讀取影像並轉換為灰階
        img_array = tf.keras.utils.img_to_array(img)  # 轉換為矩陣
        img_array = tf.expand_dims(img_array, 0)  # create a batch (建立一個批次)

    history, predictions = cross_validate(images, labels, img_array)
    # ------------------------------------------------------------------------
    np.savez(project_dir / "EMNIST_Dataset/EMNIST_history.npz", **history)
    runpy.run_path(str(Path(__file__).with_name("CNN-EMNIST_matplotlib.py")), run_name="__main__")

    # ------------------------------------------------------------------------
    if predictions:
        score = np.mean(predictions, axis=0)  # 模型輸出已經是 softmax 機率
        print(score)
        print(
            "這個可能是 {} 的機率是 {:.2f} %"
            .format(class_names[np.argmax(score)], 100 * np.max(score))
        )
    else:
        print(f"找不到測試圖片，略過單張預測：{img_path}")
