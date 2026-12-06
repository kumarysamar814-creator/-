# -*- coding: utf-8 -*-
"""
计算机视觉实验五：卷积神经网络（CNN）
——基于 LeNet-5 的 MNIST 手写数字分类

运行环境：Python 3.9+ / PyTorch + torchvision + matplotlib
运行方式：python 计算机视觉实验五.py
输出目录：output_images/（训练曲线、卷积核、特征图、预测结果、训练日志）
"""

import os
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

# ==================== 0. 全局配置 ====================

OUTPUT_DIR = 'output_images'              # 结果图片保存目录
os.makedirs(OUTPUT_DIR, exist_ok=True)    # 目录不存在时自动创建

batch_size = 512                          # 批大小
epochs = 30                               # 训练轮数
learning_rate = 1e-2                      # 学习率

SEED = 42                                 # 固定随机种子，保证结果可复现
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备：', device)
if device.type == 'cuda':
    print('GPU 型号：', torch.cuda.get_device_name(0))

# 训练日志同时写入文件，方便写实验报告时引用
log_file = open(os.path.join(OUTPUT_DIR, 'train_log.txt'), 'w', encoding='utf-8')


def log(msg):
    """同时输出到控制台和日志文件"""
    print(msg)
    log_file.write(str(msg) + '\n')
    log_file.flush()


# ==================== 1. 加载 MNIST 数据集 ====================

# ToTensor() 把 [0,255] 的 PIL 图像转换成 [0,1] 的 float 张量，
# 并把形状由 (H, W) 变成 (1, H, W)
transform = transforms.Compose([transforms.ToTensor()])

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True, transform=transform),
    batch_size=batch_size, shuffle=True)

testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True, transform=transform),
    batch_size=batch_size, shuffle=True)

log('训练集样本数：{}'.format(len(trainloader.dataset)))
log('测试集样本数：{}'.format(len(testloader.dataset)))
log('每个 batch 的样本数：{}'.format(batch_size))


# ==================== 2. 定义 LeNet-5 卷积神经网络 ====================

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 卷积层1：输入通道1，输出通道6，卷积核5×5，padding=2
        # 输入 28×28，输出 (28+2×2-5)/1+1 = 28 → 6×28×28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6,
                               kernel_size=5, padding=2)
        # 卷积层2：输入通道6，输出通道16，卷积核5×5，padding=0
        # 输入 14×14，输出 (14-5)/1+1 = 10 → 16×10×10
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        # 全连接层1：输入 5×5×16 = 400，输出 120
        self.fc1 = nn.Linear(in_features=5 * 5 * 16, out_features=120)
        # 全连接层2：输入 120，输出 84
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        # 分类层：输入 84，输出 10（对应数字 0~9）
        self.clf = nn.Linear(in_features=84, out_features=10)

    def forward(self, x):
        # conv1：1×28×28 → 6×28×28
        x = self.conv1(x)
        # 激活函数 sigmoid()
        x = torch.sigmoid(x)
        # 平均池化层，kernel=2×2，步长2：6×28×28 → 6×14×14
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # conv2：6×14×14 → 16×10×10
        x = self.conv2(x)
        # 激活函数 sigmoid()
        x = torch.sigmoid(x)
        # 平均池化层，2×2，步长2：16×10×10 → 16×5×5
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # 展平，从第1维开始展平：16×5×5 → 400
        x = x.view(x.size(0), -1)

        # 全连接层1：400 → 120
        x = self.fc1(x)
        # 激活函数 sigmoid()
        x = torch.sigmoid(x)

        # 全连接层2：120 → 84
        x = self.fc2(x)
        # 激活函数 sigmoid()
        x = torch.sigmoid(x)

        # 分类层：84 → 10
        x = self.clf(x)
        return x


model = Net().to(device)

# 初始化：PyTorch 默认的 Kaiming 初始化是为 ReLU 激活设计的，而本实验的网络使用 sigmoid。
# 直接使用默认初始化时，各层激活值几乎都集中在 0.5 附近、输出 logits 的标准差只有 0.2 左右，
# 交叉熵梯度极小，网络会在“均匀预测”的平台区停留 4 个 epoch 左右（准确率一直为 11%，即随机猜测），
# 之后才开始收敛。改用 Xavier 初始化后，各层权重方差按 fan_in/fan_out 得到均衡，
# 梯度从一开始就可以正常回传，网络第 2 个 epoch 就达到了 79% 的准确率。
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


model.apply(init_weights)

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
print(model)

# 统计可训练参数量
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log('可训练参数总数：{:,}'.format(total_params))

# ==================== 3. 模型训练与测试 ====================

accs, losses = [], []     # 记录每一轮测试集上的准确率和损失
train_accs, train_losses = [], []

start_time = time.time()

for epoch in range(epochs):
    model.train()
    running_loss, running_correct, running_total = 0.0, 0, 0
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_correct += (out.argmax(dim=1) == y).sum().item()
        running_total += y.size(0)

    train_loss = running_loss / len(trainloader)
    train_acc = running_correct / running_total

    # 在测试集上评估
    model.eval()
    correct = 0
    testloss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    acc = correct / len(testloader.dataset)
    testloss = testloss / (batch_idx + 1)
    accs.append(acc)
    losses.append(testloss)
    train_accs.append(train_acc)
    train_losses.append(train_loss)
    log('epoch:{}, loss:{:.4f}, acc:{:.4f}, train_acc:{:.4f}'.format(
        epoch, testloss, acc, train_acc))

elapsed = time.time() - start_time
log('训练总耗时：{:.1f} 秒，平均每轮 {:.1f} 秒'.format(elapsed, elapsed / epochs))
log('最终测试集准确率：{:.4f}'.format(accs[-1]))

# ==================== 4. 绘制训练曲线 ====================

plt.figure(figsize=(9, 3.6))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
plt.plot(range(1, epochs + 1), losses, label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.grid(alpha=0.3)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), [a * 100 for a in train_accs], label='Train Acc')
plt.plot(range(1, epochs + 1), [a * 100 for a in accs], label='Test Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Curve')
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curve.png'), dpi=300)
plt.show()

# ==================== 5. 卷积核可视化 ====================

kernels = model.conv1.weight.detach().cpu().numpy()   # shape: (6, 1, 5, 5)
# 以 0 为中心对称设置色阶：0 对应中灰，白色表示强正权重，黑色表示强负权重
vlim = float(np.abs(kernels).max())

fig, axes = plt.subplots(1, 6, figsize=(9, 2.0))
for i in range(kernels.shape[0]):
    ax = axes[i]
    ax.imshow(kernels[i, 0], cmap='gray', interpolation='nearest', vmin=-vlim, vmax=vlim)
    ax.set_title('kernel {}'.format(i + 1), fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():          # 加深边框，便于看清 5×5 的边界
        s.set_visible(True)
        s.set_color('#111111')
        s.set_linewidth(1.2)
fig.suptitle('Conv1 Kernels (5x5)', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'conv_kernels.png'), dpi=300)
plt.show()

# ==================== 6. 卷积层特征图可视化 ====================
# 说明：这里直接对最后一轮测试得到的 x 做可视化，
# 为了让特征图尺寸更清晰，conv1/conv2 之后暂不做池化（与参考代码一致）

feature1 = torch.sigmoid(model.conv1(x))
# feature1 = F.avg_pool2d(feature1, kernel_size=2, stride=2)
feature2 = torch.sigmoid(model.conv2(feature1))
# feature2 = F.avg_pool2d(feature2, kernel_size=2, stride=2)

n = 5
img = x.detach().cpu().numpy()[:n]
feature_map1 = feature1.detach().cpu().numpy()[:n]
feature_map2 = feature2.detach().cpu().numpy()[:n]

fig, ax = plt.subplots(3, n, figsize=(10, 6))
for i in range(n):
    # 第一行：原始输入图像
    ax[0, i].imshow(img[i].sum(0), cmap='gray', interpolation='nearest')
    ax[0, i].set_title('input', fontsize=12)
    ax[0, i].axis('off')
    # 第二行：conv1 输出特征图（6 个通道求和显示）
    ax[1, i].imshow(feature_map1[i].sum(0), cmap='gray', interpolation='nearest')
    ax[1, i].set_title('conv1', fontsize=12)
    ax[1, i].axis('off')
    # 第三行：conv2 输出特征图（16 个通道求和显示）
    ax[2, i].imshow(feature_map2[i].sum(0), cmap='gray', interpolation='nearest')
    ax[2, i].set_title('conv2', fontsize=12)
    ax[2, i].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_maps.png'), dpi=300)
plt.show()

# ==================== 7. 预测结果可视化 ====================

model.eval()
with torch.no_grad():
    out = model(x)
    preds = out.argmax(dim=1).cpu().numpy()
    labels = y.cpu().numpy()

sample_img = x.detach().cpu().numpy()[:10]

plt.figure(figsize=(12, 3))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(sample_img[i].sum(0), cmap='gray')
    ok = 'OK' if preds[i] == labels[i] else 'X'
    plt.title('pred:{} true:{} {}'.format(preds[i], labels[i], ok), fontsize=11)
    plt.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions.png'), dpi=300)
plt.show()

log('结果图片已保存到：{}'.format(os.path.abspath(OUTPUT_DIR)))
log_file.close()
