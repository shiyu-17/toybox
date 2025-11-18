# 使用 PyTorch 在简单数据集上构建了一个神经网络，训练神经网络来映射输入和输出，
# 并通过执行反向传播来更新权重值以最小化损失值，并利用 Sequential 类简化网络构建过程；
# 介绍了获取网络中间值的常用方法，以及如何使用 save、load 方法保存和加载模型，以避免再次训练模型。
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import SGD
# (1. 修正) 最好在顶部定义全局常量
import os 

# --- 0. 定义全局常量 ---
# 定义设备：如果 CUDA (NVIDIA GPU) 可用，则使用 'cuda'，否则使用 'cpu'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# 定义模型保存的路径和文件名
MODEL_PATH = 'mynet_model.pth' # .pth 是 PyTorch 模型的常用后缀

# --- 1.2 神经网络数据加载 ---

# (2) 导入数据，将数据转换为浮点数
x = [[1, 2], [3, 4], [5, 6], [7, 8]]
y = [[3], [7], [11], [15]] # 规律: y = x1 + x2

# 将 Python 列表转换为 PyTorch 张量 (Tensors)，并指定为浮点数
X = torch.tensor(x).float()
Y = torch.tensor(y).float()

# (修正) 将数据发送到我们之前定义的 DEVICE (GPU 或 CPU)
X = X.to(DEVICE)
Y = Y.to(DEVICE)

# (3) 创建数据集类 MyDataset (PyTorch 推荐的数据封装方式)
class MyDataset(Dataset):
    def __init__(self, x_data, y_data):
        """
        构造函数：在创建实例时，将数据存储在 self.x 和 self.y 中
        """
        self.x = x_data
        self.y = y_data
    
    def __len__(self):
        """
        魔术方法：让 DataLoader 知道这个数据集有多长
        """
        return len(self.x)
    
    def __getitem__(self, ix):
        """
        魔术方法：让 DataLoader 能够根据索引(ix)获取第 ix 个数据
        """
        return self.x[ix], self.y[ix]

# (4) 创建自定义类的实例
ds = MyDataset(X, Y)

# (5) 通过 DataLoader 传递数据集实例
# DataLoader 是“送料器”，它负责从 Dataset "仓库" 中取货
dl = DataLoader(ds, 
                batch_size=2,  # 每次取 2 个样本
                shuffle=True)  # 在每个 epoch 开始时打乱数据顺序

# (6) 定义神经网络类 (这是最灵活的定义方式)
class MyNeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义第1层：全连接层 (2个输入, 8个输出/神经元)
        self.input_to_hidden_layer = nn.Linear(2, 8)
        # 定义激活层：ReLU
        self.hidden_layer_activation = nn.ReLU()
        # 定义第2层：全连接层 (8个输入, 1个输出)
        self.hidden_to_output_layer = nn.Linear(8, 1)
    
    def forward(self, x):
        """
        定义数据如何“流过”网络 (前向传播)
        """
        x = self.input_to_hidden_layer(x)   # (N, 2) -> (N, 8)
        x = self.hidden_layer_activation(x)  # (N, 8) -> (N, 8)
        x = self.hidden_to_output_layer(x)   # (N, 8) -> (N, 1)
        return x

# # (6) 定义神经网络 (使用 nn.Sequential)
# mynet = nn.Sequential(
#     nn.Linear(2, 8),
#     nn.ReLU(),
#     nn.Linear(8, 1)
# ).to(device) # 别忘了 .to(device)

# (7) 定义模型对象 (mynet)、损失函数 (loss_func) 和优化器 (opt)

# 实例化模型，并将其发送到 DEVICE
mynet = MyNeuralNet().to(DEVICE)
# 定义损失函数：均方误差 (用于回归问题)
loss_func = nn.MSELoss()
# 定义优化器：随机梯度下降 (SGD)
# mynet.parameters() 会自动告诉优化器需要“调整”哪些权重和偏置
opt = SGD(mynet.parameters(), lr=0.001) # lr = 学习率


# --- ⭐️ 补全：训练循环 (The Training Loop) ⭐️ ---
print("--- 开始训练 ---")

# Epoch (周期): 指“完整地遍历一遍所有数据”
epochs = 100

# 1. 设置模型为训练模式 (重要)
# (虽然在这个简单模型中没影响，但这是必须养成的习惯)
# 它会启用 Dropout 和 BatchNorm (如果存在)
mynet.train()

for epoch in range(epochs):
    
    # 你的笔记很对！因为 batch_size=2, 数据集总数=4
    # 所以 dl 中有两个批次 (4/2=2)，这个内部循环会执行 2 次。
    for batch_x, batch_y in dl:
        
        # 1. 前向传播：计算预测值 (pred)
        pred = mynet(batch_x)
        
        # 2. 计算损失：比较 预测值(pred) 和 真实值(batch_y)
        loss = loss_func(pred, batch_y)
        
        # 3. 清零梯度 (重要！)
        # PyTorch 默认会累积梯度，所以每次循环前必须清零
        opt.zero_grad()
        
        # 4. 反向传播 (魔法！)
        # 自动计算 loss 对所有可训练参数 (W, b) 的梯度
        loss.backward()
        
        # 5. 更新权重 (执行梯度下降)
        # 优化器 (opt) 根据 loss.backward() 计算出的梯度，
        # 按照 SGD 规则 (W = W - lr * grad) 去更新 mynet.parameters()
        opt.step()
        
    # 每 10 个周期打印一次损失，看看训练效果
    if epoch % 10 == 0:
        # .item() 将张量中的单个值提取为 Python 数字
        print(f"Epoch {epoch}, Loss: {loss.item()}")

print("--- 训练完成 ---")


# --- 1.3 模型测试 (使用训练后的 mynet) ---
# 此时 mynet 已经被训练过了，它的权重不再是随机的

print("--- 开始测试 (使用训练好的模型) ---")
# (1) 创建测试数据
val_x = [[10, 11]] # 真实答案应该是 10 + 11 = 21

# (2) 转换数据 (别忘了 .to(DEVICE))
val_x_tensor = torch.tensor(val_x).float().to(DEVICE)

# (3) 执行预测
# ⭐️ 关键：使用 torch.no_grad()
# 告诉 PyTorch：“我只是在做推理(Inference)，不要计算梯度”
# 这样更省显存也更快
with torch.no_grad():
    # 2. (重要) 将模型设置为评估模式
    # 这会关闭 Dropout 和 BatchNorm，确保预测结果稳定
    mynet.eval() 
    prediction = mynet(val_x_tensor)

print(f"输入 [10, 11] 的预测结果:")
print(prediction) 


# --- 6. ⭐️ 新增：保存模型 (只保存“灵魂” - state_dict) ⭐️ ---
print(f"正在保存模型到: {MODEL_PATH}")
# 我们调用 mynet.state_dict() 来获取所有参数（权重W 和 偏置b）
# 然后用 torch.save() 将这个“状态字典”保存到磁盘
torch.save(mynet.state_dict(), MODEL_PATH)
print("--- 模型已保存 ---")


# ------------------------------------------------------------------
#  (想象一下，你关闭了程序，明天再回来...)
# ------------------------------------------------------------------


# --- 7. ⭐️ 新增：加载模型 ⭐️ ---
print("--- 开始加载已保存的模型 ---")

# 步骤 1：创建模型的“空壳”
# 🚨 (关键修正！) 🚨
# 你的“空壳”架构 必须 和 你保存时 *完全相同*。
# 我们保存的是 MyNeuralNet，所以加载时也必须用 MyNeuralNet。
# (错误做法：new_model = nn.Sequential(...) 
#  这会导致键名不匹配而报错)
new_model = MyNeuralNet().to(DEVICE)

# 步骤 2：加载“灵魂” (state_dict)
# 我们从磁盘加载 .pth 文件 (这是一个字典)
# 然后调用 .load_state_dict() 将“灵魂”注入“空壳”
new_model.load_state_dict(torch.load(MODEL_PATH))

# 步骤 3：(非常重要) 设置为评估模式
# .eval() 会关闭 Dropout 和 BatchNorm (如果你有的话)
# 这是在进行“推理 (Inference)”时必须的步骤
new_model.eval() 

print("--- 模型已加载并设置为 .eval() 模式 ---")


# --- 8. ⭐️ 新增：使用加载的模型进行预测 ⭐️ ---
print("--- 使用 *加载后* 的模型进行测试 ---")

# (数据在上面已创建 val_x_tensor)

# 再次使用 torch.no_grad()
with torch.no_grad():
    # 使用 *新* 加载的 new_model
    prediction_from_loaded = new_model(val_x_tensor)

print(f"输入 [10, 11] 的预测结果:")
print(prediction_from_loaded)

