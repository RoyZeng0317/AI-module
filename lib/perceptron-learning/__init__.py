import random   # 匯入亂數產生函式庫

def show_learning(w):
    print('w0 =', '%5.2f' % w[0], ', w1 =', '%5.2f' % w[1], ', w2 =', '%5.2f' % w[2])

# 設定訓練過程所需的控制變量
random.seed(7)  # 固定亂數種子，方便重現結果
LEARNING_RATE = 0.1
idx_list = [0, 1, 2, 3] # 設定索引以便隨機排序

# 設定訓練樣本
x_train = [(1.0, -1.0, -1.0), (1.0, -1.0, 1.0),
           (1.0, 1.0, -1.0), (1.0, 1.0, 1.0)]   # output
y_train = [1.0, 1.0, 1.0, -1.0] # correct answer

# init the sensor weight
w = [0.2, -0.6, 0.25]

# show the initial weight
show_learning(w)