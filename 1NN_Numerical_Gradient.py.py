# 使用numpy实现一个简单的神经网络
# 这个神经网络是一个全连接神经网络，包含一个隐藏层和输出层
# 隐藏层有3个神经元，输出层有1个神经元

import numpy as np
from copy import deepcopy

# --- 1. 数据准备 ---
# 假设我们用一个简单的 XOR 问题的子集：
# 输入 [1, 1] 应该输出 0
x = np.array([[1, 1]])     # 输入 (1个样本, 2个特征)
outputs = np.array([[0]])  # 目标 (1个样本, 1个输出)

# --- 2. 权重初始化 ---
# (为了演示，我们使用固定的随机种子，以便结果可复现)
np.random.seed(42) 
weights = [
    np.random.rand(2, 3),  # (W1) 输入(2) -> 隐藏(3)
    np.random.rand(1, 3),  # (b1) 隐藏(3) 的偏置
    np.random.rand(3, 1),  # (W2) 隐藏(3) -> 输出(1)
    np.random.rand(1, 1)   # (b2) 输出(1) 的偏置
]

# --- 3. 辅助函数 (来自你之前的学习) ---

def feed_forward(inputs, outputs, weights):
    # 第1层 (隐藏层)
    pre_hidden = np.dot(inputs, weights[0]) + weights[1]
    hidden = 1 / (1 + np.exp(-pre_hidden))  # Sigmoid 激活
    
    # 第2层 (输出层)
    pred_out = np.dot(hidden, weights[2]) + weights[3]
    
    # 计算均方误差
    mean_squared_error = np.mean(np.square(pred_out - outputs))
    return mean_squared_error

def update_weights(inputs, outputs, weights, lr):
    # 深度复制以避免修改原始权重
    original_weights = deepcopy(weights)
    temp_weights = deepcopy(weights)
    updated_weights = deepcopy(weights)
    
    # 计算原始损失
    original_loss = feed_forward(inputs, outputs, original_weights)
    
    h = 0.0001  # 微小的量
    
    # 遍历所有参数 (4个：W1, b1, W2, b2)
    for i, layer in enumerate(original_weights):
        # 遍历该层中的每一个单独的权重/偏置
        for index, weight in np.ndenumerate(layer): # np.ndenumerate 这个函数会遍历一个 NumPy 数组（layer）中的每一个单独的元素，index是一个坐标
            
            # 1. 增加一个微小的量 h
            temp_weights = deepcopy(original_weights)
            temp_weights[i][index] += h
            
            # 2. 计算新损失
            _loss_plus = feed_forward(inputs, outputs, temp_weights)
            
            # 3. 计算梯度 (损失的变化率)
            grad = (_loss_plus - original_loss) / h
            
            # 4. 更新权重 (梯度下降)
            updated_weights[i][index] -= grad * lr
            
    return updated_weights, original_loss

# --- 4. 训练循环 ---
epochs = 100
learning_rate = 0.1
W = deepcopy(weights) # W 是我们将要训练的权重

for epoch in range(epochs):
    # 在这个简单的例子中，我们一次性更新所有权重
    W, loss = update_weights(x, outputs, W, learning_rate)
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss}")

print(f"Epoch {epochs}: Loss = {loss}")
print("--- 训练完成 ---")


# --- 5. 运行你提供的“预测”脚本 ---
# (这正是你问题中提到的代码块)
# 我们使用训练后的权重 W 和原始输入 x
print("执行预测：")
pre_hidden = np.dot(x, W[0]) + W[1]
hidden = 1 / (1 + np.exp(-pre_hidden))
pred_out = np.dot(hidden, W[2]) + W[3]

print("预测输出 (pred_out):")
print(pred_out)

# --- 6. 比较 ---
print(f"\n原始输入: {x}")
print(f"目标输出: {outputs}")
print(f"模型预测: {pred_out}")