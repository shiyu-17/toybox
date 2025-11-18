# 优化：缩放数据集，优化器
# 归一化：将图像像素的量纲消除，重新定义优化空间，从而让 SGD 优化器能够高效、稳定地找到模型的最佳权重。
import os

# 设定 CUDA_VISIBLE_DEVICES 环境变量，确保 GPU 设置在导入 torch 之前
os.environ["CUDA_VISIBLE_DEVICES"] = "5"  # 指定使用 GPU 1

# 然后导入 PyTorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets
from torch.optim import SGD
import random

# --- 0. 全局设置与数据加载 (Setup & Data Loading) ---

# 优先使用指定 GPU（默认 GPU 1），否则使用 CPU
# 可通过环境变量 GPU_ID 覆盖，例如：GPU_ID=3 python 6Model_Optimization.py
GPU_ID = int(os.getenv("GPU_ID", "0"))
if torch.cuda.is_available():
    device = torch.device(f"cuda:{GPU_ID}")
    torch.cuda.set_device(device)
    print(f"当前设备: {device} (GPU {GPU_ID})")
else:
    device = torch.device("cpu")
    print("当前设备: cpu")

# 设置随机种子，确保结果可复现
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if device == 'cuda':
    torch.cuda.manual_seed_all(SEED)

# 加载 Fashion MNIST 数据集
data_folder = './data/FMNIST' 
# 下载并加载训练集数据
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data      # 图像数据 (60000张 28x28 灰度图)
tr_targets = fmnist.targets  # 图像标签 (0-9，代表衣物类别)

# --- 1. 数据集类定义 (Dataset Definition) ---

class FMNISTDataset(Dataset):
    """
    自定义数据集类，继承自 torch.utils.data.Dataset
    用于加载和预处理 Fashion MNIST 图像数据
    """
    def __init__(self, x, y):
        # 1. 数据类型转换：将图像像素值转换为浮点数
        x = x.float()/ 255.0
        # 归一化：将图像像素的量纲消除，重新定义优化空间，从而让 SGD 优化器能够高效、稳定地找到模型的最佳权重。
        # 2. 展平 (Flatten)：将每张 (28, 28) 图像展平为 (784,) 向量
        # 这是全连接层 (nn.Linear) 的标准输入格式
        x = x.view(-1, 28 * 28) 
        self.x, self.y = x, y
        
    def __getitem__(self, ix):
        """ 返回指定索引 ix 的数据和标签，并将其发送到设备 (GPU/CPU) """
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)  # 确保数据在 GPU 上运行
        
    def __len__(self):
        """ 返回数据集的样本总数 """
        return len(self.x)

# --- 2. DataLoader 获取函数 (DataLoader Function) ---

def get_data():
    """ 实例化数据集和 DataLoader """
    train = FMNISTDataset(tr_images, tr_targets)
    # DataLoader 负责批量 (batching) 和打乱 (shuffling) 数据
    trn_dl = DataLoader(train, 
                        batch_size=32, # 每次训练使用 32 个样本
                        shuffle=True)  # 每个 Epoch 随机打乱数据
    return trn_dl

# --- 3. 模型、损失函数和优化器获取函数 (Model & Opt Function) ---

def get_model():
    """ 定义网络架构、损失函数和优化器 """
    # nn.Sequential 按顺序堆叠层，适用于线性结构网络
    model = nn.Sequential(
        # 全连接层 1: 784个输入 -> 1000个神经元
        nn.Linear(28 * 28, 1000), 
        nn.ReLU(),
        # 全连接层 2: 1000个输入 -> 10个输出 (对应10个类别)
        nn.Linear(1000, 10)
    ).to(device)  # 确保模型在 GPU 上运行
    
    # CrossEntropyLoss 适用于多分类，它内部自动包含 Softmax
    loss_fn = nn.CrossEntropyLoss()
    # 优化器：随机梯度下降 (SGD)，学习率 lr=0.01 (1e-2)
    optimizer = SGD(model.parameters(), lr=1e-2)
    return model, loss_fn, optimizer

# --- 4. 核心训练函数 (Training Core) ---

def train_batch(x, y, model, optimizer, loss_fn):
    """ 执行一个批次数据的训练 """
    model.train() # 设置模型为训练模式 (启用 Dropout/BatchNorm 等)
    
    # 1. 前向传播：计算预测值 (Logits)
    prediction = model(x)
    
    # 2. 计算损失：计算批数据的平均损失
    batch_loss = loss_fn(prediction, y)
    
    # 3. 反向传播：计算所有权重的梯度 (dL/dW)
    batch_loss.backward()
    
    # 4. 更新权重：根据梯度和学习率更新参数 (W = W - lr * grad)
    optimizer.step()
    
    # 5. 清零梯度：为下一个批次的计算清空梯度内存 (防止累积)
    optimizer.zero_grad()
    
    # 返回标量损失值
    return batch_loss.item()

# --- 5. 核心评估函数 (Evaluation Core) ---

@torch.no_grad() # 装饰器：告诉 PyTorch 块内代码不需要计算梯度
def accuracy(x, y, model):
    """ 计算一个批次数据的准确率 """
    model.eval() # 设置模型为评估模式 (关闭 Dropout/BatchNorm 等)
    
    prediction = model(x)
    # prediction.max(-1) 找出 Logits 中最大的分数和对应的索引
    max_values, argmaxes = prediction.max(-1)
    
    # 比较预测类别索引 (argmaxes) 和真实标签 (y)
    is_correct = argmaxes == y
    
    # 将结果移回 CPU，转换为 numpy 数组，最后转为 Python 列表
    return is_correct.cpu().numpy().tolist()

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    """ 计算一个批次数据的损失值 (用于验证/测试) """
    # 注意：在调用前应该设置 model.eval()
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()

# --- 6. 实例化与训练流程 (Main Execution) ---

# 实例化数据、模型和优化器
trn_dl = get_data()
model, loss_fn, optimizer = get_model()

# 训练参数
EPOCHS_COUNT = 10 
losses, accuracies = [], []

print("--- 开始模型训练 ---")

for epoch in range(EPOCHS_COUNT):
    print(f"Epoch {epoch+1}/{EPOCHS_COUNT}") # 打印当前周期
    
    epoch_losses, epoch_accuracies = [], []
    
    # 1. 训练和损失计算 (合并到一个循环中以提高效率)
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        
        # 修复：只调用一次 train_batch()
        batch_loss_item = train_batch(x, y, model, optimizer, loss_fn)
        epoch_losses.append(batch_loss_item)

        # 在同一个循环中计算准确率
        is_correct = accuracy(x, y, model)
        epoch_accuracies.extend(is_correct)

    # 2. 周期结果汇总
    # 计算本周期的平均损失
    epoch_loss = np.array(epoch_losses).mean()
    # 计算本周期的平均准确率
    epoch_accuracy = np.mean(epoch_accuracies) 
    
    # 3. 记录结果
    losses.append(epoch_loss)
    accuracies.append(epoch_accuracy)
    
    print(f"  平均损失: {epoch_loss:.4f} | 准确率: {epoch_accuracy*100:.2f}%")

print("--- 训练结束 ---")

# --- 7. 可视化训练结果 (Visualization) ---

epochs = np.arange(EPOCHS_COUNT) + 1 # 生成 1, 2, ..., 10
plt.figure(figsize=(20, 5))

# 绘图 1: 损失值变化
plt.subplot(121)
plt.title('Loss value over increasing epochs (损失值随周期变化)')
plt.plot(epochs, losses, label='Training Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss Value")
plt.legend()

