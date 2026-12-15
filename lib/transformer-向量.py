import math
import torch

# 每一列是一個 token。第 0 列是「電流」，第 1 列是「流過」。
X = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0]])

# 先讓模型只學 Q 的權重與偏置，方便觀察。
W_Q = torch.nn.Parameter(torch.tensor([[1.0, 1.0],
                                       [2.0, 0.0]]))
b_Q = torch.nn.Parameter(torch.zeros(2))

# 這次實驗固定 K 的權重。
W_K = torch.tensor([[1.0, 1.0],
                    [0.0, 1.0]])

def attention_scores():
    Q = X @ W_Q + b_Q
    K = X @ W_K

    # 取「流過」的 Q，分別和「電流」、「流過」的 K 做內積。
    scores = (Q[1] @ K.T) / math.sqrt(K.shape[1])
    return Q, K, scores

Q, K, scores = attention_scores()
print("流過的 Q：", Q[1].tolist())
print("兩個 K：", K.tolist())
print("縮放後的分數：", scores.tolist())
print("注意力比例：", scores.softmax(dim=0).tolist())