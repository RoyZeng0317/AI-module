from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

project_dir = Path(__file__).resolve().parents[2]
history_path = project_dir / "EMNIST_Dataset/EMNIST_history.npz"


def plot_history(history):
    epochs = len(history["accuracy"])
    # 輸出圖形以便觀察訓練成果
    acc = history['accuracy']  # 取得訓練集的準確率
    val_acc = history['val_accuracy']  # 取得驗證集的準確率

    loss = history['loss']  # 取得訓練集的損失值
    val_loss = history['val_loss']  # 取得驗證集的損失值

    epochs_range = range(1, epochs + 1)  # 設定訓練次數範圍

    fig = plt.figure(figsize=(11, 5), layout='constrained')  # 設定圖形大小
    plt.subplot(1, 2, 1)  # 設定圖形位置
    plt.plot(epochs_range, acc, label='Training Accuracy')  # 繪製訓練集準確率曲線
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')  # 繪製驗證集準確率曲線
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')  # 設定圖例位置
    plt.title('Mean Training and Validation Accuracy')  # 設定圖形標題

    plt.subplot(1, 2, 2)  # 設定圖形位置
    plt.plot(epochs_range, loss, label='Training Loss')  # 繪製訓練集損失值曲線
    plt.plot(epochs_range, val_loss, label='Validation Loss')  # 繪製驗證集損失值曲線
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')  # 設定圖例位置
    plt.title('Mean Training and Validation Loss')  # 設定圖形標題
    fig.savefig(project_dir / f"EMNIST epochs {epochs} result.png", dpi=160)
    plt.show()  # 顯示圖形


if __name__ == "__main__":
    if history_path.is_file():
        with np.load(history_path) as history:
            plot_history(history)
    else:
        # 舊版訓練只顯示圖表，可直接開啟手動儲存的圖片。
        image = project_dir / "EMNIST epochs 30 result.png"
        if not image.is_file():
            raise SystemExit("尚無訓練紀錄或圖片，請先完成 CNN-MNIST_Classification.py 的訓練。")
        plt.imshow(plt.imread(image))
        plt.axis("off")
        plt.show()
