# 定義計算感知器輸出值韓式
# --------------------------------
import random   # 匯入亂數產生函式庫
import matplotlib.pyplot as plt
# --------------------------------

# 向量 x 第 0 元素須為 1
# 感知器如果有 p 個輸入則需搭配元素為 p + 1 的 w 與 x 向量，因為多了 1 個偏值
# --------------------------------
def compute_output(w, x):
    z = 0.0
    for i in range(len(w)):
        z += x[i] * w[i]    # 計算輸入加權和 z
    if z < 0:
        return -1
    else:
        return 1

# --------------------------------
# 設定參數
# 設定訓練過程所需的控制變量
random.seed(7)  # 固定亂數種子，方便重現結果
LEARNING_RATE = 0.1
idx_list = [0, 1, 2, 3] # 設定索引以便隨機排序

# --------------------------------
# 設定訓練樣本
x_train = [(1.0, -1.0, -1.0), (1.0, -1.0, 1.0),
           (1.0, 1.0, -1.0), (1.0, 1.0, 1.0)]   # output
y_train = [1.0, 1.0, 1.0, -1.0] # correct answer

# --------------------------------
# init the sensor weight
# 初始化感知器權重
w = [0.2, -0.6, 0.25]
# --------------------------------

# 設定繪圖所需參數
color_list = ['r-', 'm-', 'y-', 'c-', 'b-', 'g-']  # 設定顏色
color_idx = 0 # 設定顏色索引
# --------------------------------

# show the initial weight
# 定義初始權重
# --------------------------------
def show_learning(w):
    global color_idx
    print('w0 =', '%5.2f' % w[0], ', w1 =', '%5.2f' % w[1], ', w2 =', '%5.2f' % w[2])

    if color_idx == 0:
        plt.plot([1.0], [1.0], 'b_', markersize=12)  # 顯示正確答案為 1 的樣本
        plt.plot([-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], 'r+', markersize=12)  # 顯示正確答案為 -1 的樣本
        plt.axis((-2, 2, -2, 2))  # 設定座標軸範圍
        plt.xlabel('x1') # 設定 x 軸標籤
        plt.ylabel('x2') # 設定 y 軸標籤
    x = [-2.0, 2.0]
    if abs(w[2]) < 1e-5:
        y = [-w[1]/(1e-5)*(-2.0)+(-w[0]/(1e-5)),
             -w[1]/(1e-5)*(2.0)+(-w[0]/w[2])]
    else:
        y = [-w[1]/w[2]*(-2.0)+(-w[0]/w[2]),
             -w[1]/w[2]*(2.0)+(-w[0]/w[2])]
    plt.plot(x, y, color_list[color_idx])
    if color_idx < (len(color_list) - 1):
        color_idx += 1
# --------------------------------
# 顯示權重初始值
show_learning(w)

# --------------------------------
# 感知器訓練迴圈
all_correct = False
while not all_correct:
    all_correct = True
    random.shuffle(idx_list)  # 隨機排序索引
    for i in idx_list:
        x = x_train[i]  # 取出訓練樣本
        y = y_train[i]  # 取出正確答案
        y_hat = compute_output(w, x)
        # 計算感知器輸出
        z = 0.0
# --------------------------------

        if y != y_hat:
            for j in range(0, len(w)):
                w[j] += (y * LEARNING_RATE * x[j])  # 更新權重
            all_correct = False
            show_learning(w)

# --------------------------------
# 顯示權重初始值
show_learning(w)
# --------------------------------
# 顯示結果圖
plt.show()
plt.savefig("感知器 result.jpg")