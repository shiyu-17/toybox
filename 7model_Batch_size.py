# 批大小对神经网络训练的影响
# 较大的批大小可以加速计算，但会增加内存需求；
# 而较小的批大小有利于更好地探索样本空间，但可能导致梯度估计不稳定。
# 批大小越小，权重更新的次数就越多，并且通常在 epoch 数相同的情况下，准确率越好。
# 同时，应注意批大小也不能过小，这可能导致训练时间过长，以及过拟合情况的出现。
import matplotlib.pyplot as plt
import numpy as np
import torch    
import torch.nn as nn  # 正确做法
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torch.optim import SGD, Adam
import random # 确保随机性

# --- 0. 全局设置与数据加载 (Setup & Data Loading) ---

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前设备: {device}")

data_dir = './data/FMNIST'
fmnist = datasets.FashionMNIST(data_dir, download=True, train=True)
tr_img, tr_targets = fmnist.data, fmnist.targets

val_fmnist = datasets.FashionMNIST(data_dir, download=True, train=False)
val_img, val_targets = val_fmnist.data, val_fmnist.targets

# --- 1. 数据集类定义 (Dataset Definition) ---

class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float() / 255.0 # 归一化
        x = x.view(-1, 28*28) # 展平为向量
        self.x, self.y = x, y
        
    def __getitem__(self, idx):
        # 错误 #2 修正：idx 是索引，应该用它来访问 self.x 和 self.y
        x = self.x[idx]
        y = self.y[idx]
        # (注意：数据转移到 device 应该在 DataLoader 迭代时做，但为了简洁，
        # 且在 get_data 中没有定义 device，这里暂时保持不变，但在 DataLoader 循环中修正。)
        return x, y
        
    def __len__(self):
        return len(self.x)

# --- 2. 模型、优化器和数据获取函数 ---

def get_model():
    model = nn.Sequential(
        nn.Linear(28*28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to(device)
    
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-2)
    return model, loss_fn, optimizer

def get_data():
    """ 实例化数据加载器 """
    trn_ds = FMNISTDataset(tr_img, tr_targets)
    val_ds = FMNISTDataset(val_img, val_targets)
    trn_dl = DataLoader(trn_ds, batch_size=32, shuffle=True)
    
    # 修正 #5：验证集 batch_size 改为 32，更贴合训练批次。
    # 避免一次性加载所有数据，节省内存。
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False) 
    return trn_dl, val_dl

# --- 3. 核心训练与评估函数 ---

def train_batch(x, y, model, optimizer, batch_loss_fn):
    """ 执行一个批次数据的训练 """
    model.train() # 设置模型为训练模式
    
    prediction = model(x)
    batch_loss = batch_loss_fn(prediction, y)
    
    optimizer.zero_grad()
    batch_loss.backward()
    optimizer.step()
    
    return batch_loss.item()
    
def accuracy(x, y, model):
    """ 计算一个批次数据的准确率 """
    model.eval() # 设置模型为评估模式
    with torch.no_grad():
        prediction = model(x)
        max_values, argmaxes = prediction.max(-1)
        is_correct = argmaxes == y
        return is_correct.cpu().numpy().tolist()

# [val_loss 函数保持不变]
@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    """ 计算一个批次数据的损失值 (用于验证/测试) """
    # 注意：在调用前应该设置 model.eval()
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()


# --- 4. 主执行循环 ---

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()

train_losses, val_losses, val_accs, train_accs = [], [], [], []

for epoch in range(10):
    # 确保每个 Epoch 开始时模型处于训练模式
    model.train() 
    print(f"Epoch {epoch+1}")
    train_epoch_losses, train_epoch_accs = [], []
    
    # 1. 训练阶段
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        # 修正 #4：将数据移动到设备，而不是在循环中重复 to(device)
        x, y = x.to(device), y.to(device) 
        
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        train_epoch_losses.append(batch_loss)
        
        # 错误 #3 修正：调用 accuracy 时，accuracy 内部会切换到 eval 模式，
        # 为了不影响下一次 train_batch，这里在 train_batch 之前调用 accuracy 即可
        # train_batch 会在开始时调用 model.train()，覆盖 accuracy 的 model.eval()
        batch_acc = accuracy(x, y, model) 
        train_epoch_accs.extend(batch_acc)
        
    train_losses.append(np.mean(train_epoch_losses))
    train_accs.append(np.mean(train_epoch_accs))

    # 2. 验证阶段
    model.eval() # 必须将模型切换为评估模式
    val_epoch_losses, val_epoch_accs = [], []
    
    # 修正 #6：因为 val_dl 现在有多个批次，我们需要遍历并计算平均
    for ix, batch in enumerate(iter(val_dl)): 
        x, y = batch
        x, y = x.to(device), y.to(device)
        
        # 计算损失 (val_loss 内部已调用 model.eval())
        val_epoch_losses.append(val_loss(x, y, model, loss_fn)) 
        
        # 计算准确率 (accuracy 内部已调用 model.eval())
        val_epoch_accs.extend(accuracy(x, y, model))

    val_losses.append(np.mean(val_epoch_losses))
    val_accs.append(np.mean(val_epoch_accs))

    print(f"Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accs[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accs[-1]:.4f}")

# --- 5. 可视化训练结果 (Visualization) ---

epochs = np.arange(10)+1
plt.figure(figsize=(20,5))
# [绘图代码保持不变]
plt.subplot(121)
plt.title('Loss value over increasing epochs')
plt.plot(epochs, train_losses, label='Training Loss')
plt.legend()
plt.subplot(122)
plt.title('Accuracy value over increasing epochs')
plt.plot(epochs, train_accs, label='Training Accuracy')
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()]) 
plt.legend()
plt.show()
