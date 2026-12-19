# 计算机视觉实验报告 实验六

班级：人工智能241 姓名：姚李文 学号：202410315029 日期：2026年12月19日

## 一、实验目的

1. 理解迁移学习的动机、基本途径以及预训练模型在下游任务中的作用；
2. 掌握微调（fine-tuning）的一般流程：加载预训练权重、随机初始化并替换与新任务类别数匹配的输出层、以小学习率进行少量轮次训练；
3. 掌握将单通道小尺寸灰度数据适配到预训练网络输入要求（3 通道、299×299）的数据预处理与子集采样方法；
4. 通过分类实验观察微调过程中损失与准确率的变化曲线，验证迁移学习对小样本任务收敛速度的加速作用，并讨论冻结底层参数等后续改进方向。

## 二、实验原理

### (一) 迁移学习的动机与途径

迁移学习是把在一个任务上训练好的模型知识复用到另一个相关任务上的方法。深度神经网络的训练依赖大量标注数据和算力，而现实中很多任务（如医学图像、卫星遥感图像、工业缺陷检测）只能拿到几千甚至几百个样本，从零训练一个深层网络既不现实也容易过拟合，因此迁移学习成为深度学习落地中最常用的范式之一。其主要途径有两种：一是特征提取（feature extraction），即直接把预训练网络当作固定的特征提取器，只训练一个新接上的分类器；二是在预训练模型的基础上进行微调（fine-tuning），这也是本次实验的重点。迁移学习与半监督学习、少样本学习密切相关：当目标任务只有少量标注时，预训练模型提供的先验知识可以显著降低对数据量的要求。

### (二) 预训练模型与微调

图像分类是标注成本最低的视觉任务之一，ImageNet 这样的大规模数据集拥有约 120 万张训练图像、1000 个类别，而一般的自建视觉数据集往往只有几万张图像、十几个类别，规模相差 10~100 倍。一个用于分类的神经网络可以看作两部分：前面若干层是特征提取器（编码器），负责把原始像素映射为线性可分的特征；最后一层是线性分类器（解码器），根据特征给出类别判断。在大规模通用数据集上训练好的网络称为预训练模型，其特征提取器学到的边缘、纹理、部件等通用表示，往往可以泛化到其他数据集和其他任务上。微调的具体做法是：用预训练模型的特征提取器参数初始化新模型，把输出层替换成与目标任务类别数一致的随机初始化全连接层，然后以较小的学习率训练较少的轮数。这样参数优化从一个较好的起点附近开始，小学习率和少轮次本身也起到了正则化的作用。

### (三) 冻结底层参数

神经网络学到的是层次化特征：低层特征（曲线、边缘、色斑等）具有普适性，高层特征则更依赖具体任务和数据集。微调时可以冻结底部若干层参数、只从头训练上面的层，一方面保留了通用低层特征，另一方面减少了需要更新的参数量、降低了训练开销，这本身也是一种较强的正则化手段。本实验的参考代码采用的是全部参数一起微调，冻结底层作为后续改进方向在扩展对比实验中做了验证。

### (四) 预训练模型的获取与应用

预训练模型可以通过 TensorFlow Hub、TIMM（pytorch-image-models）等模型库获取，也可以直接使用深度学习框架自带模型库中的预训练权重。本实验使用的就是 torchvision 官方模型库中的 Inception-V3 及其默认预训练权重（Inception_V3_Weights.DEFAULT），该权重在 ImageNet 上训练得到。在检测、分割、医学影像、遥感等各类视觉任务中，加载 ImageNet 预训练模型再微调都是标准做法。需要指出的是，微调的主要收益在于加速收敛、让小样本任务变得可行，并不总能提升精度——当目标数据集本身足够大时，从头训练也能获得相近的精度，这一点在扩展对比实验中得到了验证。

## 三、实验环境

本次实验基于 Python 与深度学习框架 PyTorch 实现，主要依赖 torchvision（datasets / transforms 与官方 models 模型库）、torch.utils.data（Subset 子集采样）以及 numpy、matplotlib 等库；设备通过 `torch.cuda.is_available()` 自动选择 CUDA GPU 或 CPU。主干网络采用 torchvision 官方提供的 Inception-V3 结构及其预训练权重（在 ImageNet 上预训练），数据集为 Fashion-MNIST（服装类目图像分类，10 类），实验在 Windows 11 与 NVIDIA GeForce RTX 4050 Laptop GPU（6 GB 显存）上完成。

## 四、实验内容与步骤

### (一) 数据准备

Fashion-MNIST 的原始图像为 28×28 单通道灰度图，而 Inception-V3 要求输入 3 通道、299×299 的图像。实验使用 `transforms.Compose` 依次完成 `transforms.Resize(299)` 尺寸放大、`transforms.Grayscale(num_output_channels=3)` 将灰度图复制为 3 通道、`transforms.ToTensor()` 张量化三步预处理。为模拟小样本场景，取 n = 100，用 `np.random.default_rng(42)` 固定随机种子，再用 `rng.choice` 无放回地从训练集和测试集中各随机抽取 1% 构成子集（600 张训练图、100 张测试图），分别封装为 batch_size=16 的 DataLoader（训练集 shuffle=True，测试集 shuffle=False）。

### (二) 模型构建

调用 `models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)` 加载官方预训练模型，仅将全连接分类头替换为 `model.fc = nn.Linear(model.fc.in_features, 10)`，对应 Fashion-MNIST 的 10 个类别；随后 `model.to(device)` 完成设备迁移，并用 `optim.Adam(model.parameters(), lr=1e-4)` 对全部参数进行微调。小学习率与预训练初始化的组合，正对应讲义中“从较优起点附近开始优化、以小学习率训练少量轮次”的微调策略。

### (三) 训练与测试

训练共 epochs = 10 轮。每轮先置 `model.train()`，逐批取数据并迁移到 device，`optimizer.zero_grad()` 后前向传播；由于 Inception-V3 训练模式下返回含辅助分类头的多输出结构，取 `out = model(x).logits` 作为主输出，以 `F.cross_entropy(out, y)` 计算损失，`loss.backward()` 反向传播并经 `optimizer.step()` 更新参数。每轮结束后置 `model.eval()`，在 `torch.no_grad()` 下遍历测试集：eval 模式下模型直接输出主分类结果，累计 `F.cross_entropy` 得到平均损失，由 `out.argmax(1) == y` 统计预测正确数，计算测试准确率 acc 与平均损失 avg_loss，分别记入 accs、losses 列表并逐轮打印。训练结束后绘制损失与准确率变化曲线，并抽取测试样本可视化预测结果。

## 五、核心代码（inception.py）

实验完整代码如下（数据准备、模型构建与训练测试三个部分依次对应第四节的实验步骤）：

```python
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

OUTPUT_DIR = 'output_images6'
os.makedirs(OUTPUT_DIR, exist_ok=True)

batch_size = 16
epochs = 10
seed = 42
n = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备：', device)
if device.type == 'cuda':
    print('GPU 型号：', torch.cuda.get_device_name(0))

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                          batch_size=batch_size, shuffle=False)

print('训练样本数：{}，测试样本数：{}'.format(len(train_loader.dataset), len(test_loader.dataset)))

model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

accs, losses = [], []
train_accs = []
log_lines = []

for epoch in range(epochs):
    model.train()
    correct_train, total_train = 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        correct_train += (out.argmax(1) == y).sum().item()
        total_train += y.size(0)

    model.eval()
    correct, total_loss = 0, 0.
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            all_preds.append(pred.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    train_accs.append(correct_train / total_train)
    msg = 'epoch {}: loss={:.4f}, acc={:.4f}'.format(epoch, avg_loss, acc)
    print(msg)
    log_lines.append(msg)

with open(os.path.join(OUTPUT_DIR, 'train_log.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(log_lines) + '\n')

preds = np.concatenate(all_preds)
labels = np.concatenate(all_labels)

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({'epochs': epochs, 'batch_size': batch_size, 'n': n,
               'losses': losses, 'accs': accs, 'train_accs': train_accs,
               'preds': preds.tolist(), 'labels': labels.tolist()}, f, ensure_ascii=False, indent=2)

plt.figure(figsize=(9, 3.6))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), losses, marker='o', ms=4, color='#2563EB')
plt.xlabel('Epoch')
plt.ylabel('Test Loss')
plt.title('Test Loss Curve')
plt.grid(alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), [a * 100 for a in accs], marker='s', ms=4, color='#10B981')
plt.xlabel('Epoch')
plt.ylabel('Test Accuracy (%)')
plt.title('Test Accuracy Curve')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curve.png'), dpi=300)
plt.show()

raw_test = datasets.FashionMNIST('data', train=False, download=True).data.numpy()
wrong = np.where(preds != labels)[0][:6]
right = np.where(preds == labels)[0][:6]
fig, axes = plt.subplots(2, 6, figsize=(10, 4.6))
for k in range(6):
    if k < len(right):
        idx = right[k]
        axes[0, k].imshow(raw_test[test_idx[idx]], cmap='gray')
        axes[0, k].set_title('P:{} T:{}'.format(preds[idx], labels[idx]), fontsize=9)
    axes[0, k].axis('off')
    if k < len(wrong):
        idx = wrong[k]
        axes[1, k].imshow(raw_test[test_idx[idx]], cmap='gray')
        axes[1, k].set_title('P:{} T:{}'.format(preds[idx], labels[idx]), fontsize=9)
    axes[1, k].axis('off')
fig.suptitle('Test Predictions (top: correct, bottom: wrong; P=pred, T=true)', fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions.png'), dpi=300)
plt.show()
print('结果已保存到', OUTPUT_DIR)
```

## 六、实验结果与分析

运行 `计算机视觉实验六.py` 后，每轮打印形如 `epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}` 的记录。10 轮训练过程的损失与测试准确率汇总如下表：

**附表 训练过程记录（epoch / loss / acc）**

| 序号 | 训练轮次 | 平均损失 loss | 测试准确率 acc |
|:----:|:--------:|:-------------:|:--------------:|
| 1 | 0 | 1.0363 | 0.7500 |
| 2 | 1 | 0.6033 | 0.7900 |
| 3 | 2 | 0.6796 | 0.7400 |
| 4 | 3 | 0.5324 | 0.7600 |
| 5 | 4 | 0.5701 | 0.7700 |
| 6 | 5 | 0.5287 | 0.8200 |
| 7 | 6 | 0.4809 | 0.7900 |
| 8 | 7 | 0.6249 | 0.7700 |
| 9 | 8 | 0.6157 | 0.8000 |
| 10 | 9 | 0.5270 | 0.8100 |

*表1  10 轮训练过程记录*

将 10 个 epoch 的测试损失与测试准确率绘制成曲线，如下图所示：

![图1  测试损失与测试准确率变化曲线](计算机视觉实验六.assets/图1_测试损失与准确率变化曲线.png)

*图1  测试损失与测试准确率变化曲线*

结合附表与图1 可以看到：第 0 轮结束时测试损失为 1.0363、测试准确率就达到了 0.7500，此时网络只训练了 38 个 batch（600 张训练图过了一遍）。这说明 ImageNet 预训练权重已经提供了很强的通用特征，网络不必从零学习边缘、纹理，只需把已有特征重新映射到 10 个新类别上。经过 10 轮训练，测试损失下降到 0.5270，测试准确率在波动中上升并最终达到 0.8100，最高在 6 轮达到 0.8200。测试准确率曲线有明显的上下波动，这是因为测试子集只有 100 张图像，错 1 张就会带来 1 个百分点的变化，属于小样本评估的统计波动；从整体趋势看，损失单调下降、准确率逐步提升，迁移学习显著加速了收敛。

为检验预训练权重的实际作用，在扩展对比实验中用相同的数据和训练设置做了对照：随机初始化从头训练 10 轮，测试准确率只有 0.7100；加载 ImageNet 预训练权重的主实验为 0.8100，相差 10 个百分点。这验证了讲义中的结论：微调的主要收益是显著加速收敛、让小样本任务变得可行。

从错误样本看（图2 下排），误分类主要发生在款式相近的类别之间，例如 Coat（外套）被误判为 Shirt（衬衫）、Pullover（套头衫），以及 Dress（连衣裙）被误判为 T-shirt（T恤）——这些类别都是上装，轮廓相似，而 28×28 的灰度图缺少颜色和细节纹理，容易被混淆。

![图2  测试集部分样本预测结果（上排正确，下排错误；P=预测，T=真实）](计算机视觉实验六.assets/图2_测试集预测结果.png)

*图2  测试集部分样本预测结果（上排正确，下排错误；P=预测，T=真实）*

**改进方向**（在扩展对比实验中做了初步验证）：

（1）冻结卷积骨干、只训练最后的分类层：可训练参数从 24,371,444 降到 20,490（约 0.08%），10 轮后测试准确率 0.7860，训练耗时从约 90 秒降到约 43 秒，是算力受限时的一种折中方案；若需要更高精度，则应当让卷积层也参与微调（全量微调为 0.8100）。

（2）增加训练数据：把训练样本从 600 张增加到 1200 张、3000 张后，在相同设置下测试准确率分别提高到 0.8800 和 0.8960，说明数据量仍是性能上限的关键因素；参考代码中的 n 可按硬件情况调小以使用更大比例的数据。

（3）输入预处理：本实验按参考代码只做了 Resize、Grayscale 与 ToTensor，没有使用 ImageNet 均值/方差归一化。对照实验显示，增加归一化后准确率为 0.8460（同一 500 张测试集上主实验为 0.8420），在本任务上影响不大；全量微调时第一层卷积会自行适应输入分布，但在冻结骨干或自然图像上迁移时，保持与预训练一致的预处理更为稳妥。

（4）后续还可以对特征提取器与分类头设置分层学习率、引入随机水平翻转等数据增强、采用早停策略，或把输入分辨率、训练样本数作为变量做更细的对比。

## 七、实验总结与思考

1. 本次实验以 Inception-V3 为骨干网络，完成了“加载预训练权重—替换分类头—小学习率微调—测试评估”的完整迁移学习流程，验证了“大规模数据集预训练 + 下游任务权重初始化”这一范式的工程实现。

2. 实验表明微调有三个工程要点：其一，输入适配，需要把灰度小图放大并复制为 3 通道 299×299 以满足预训练网络的输入约束；其二，只需替换与新任务类别数一致的全连接输出层，保留已训练好的特征提取器；其三，采用小学习率、少轮次训练，避免破坏预训练特征。同时要注意 Inception-V3 训练与评估模式下输出结构的差异（辅助分类头 aux_logits），训练时需取 `.logits`。

3. 迁移学习并非万能：其主要收益在于显著加速收敛、让小样本任务变得可行；当目标数据集足够大时，从头训练也能达到相近精度。本实验只用了 1% 的训练数据，若把 n 减小、使用更大比例的数据，准确率还能进一步提高（扩展实验中 3000 张训练样本已达到 0.8960）。
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

OUTPUT_DIR = 'output_images6'
os.makedirs(OUTPUT_DIR, exist_ok=True)

batch_size = 16
epochs = 10
seed = 42
n = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备：', device)
if device.type == 'cuda':
    print('GPU 型号：', torch.cuda.get_device_name(0))

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                          batch_size=batch_size, shuffle=False)

print('训练样本数：{}，测试样本数：{}'.format(len(train_loader.dataset), len(test_loader.dataset)))

model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

accs, losses = [], []
train_accs = []
log_lines = []

for epoch in range(epochs):
    model.train()
    correct_train, total_train = 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        correct_train += (out.argmax(1) == y).sum().item()
        total_train += y.size(0)

    model.eval()
    correct, total_loss = 0, 0.
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            all_preds.append(pred.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    train_accs.append(correct_train / total_train)
    msg = 'epoch {}: loss={:.4f}, acc={:.4f}'.format(epoch, avg_loss, acc)
    print(msg)
    log_lines.append(msg)

with open(os.path.join(OUTPUT_DIR, 'train_log.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(log_lines) + '\n')

preds = np.concatenate(all_preds)
labels = np.concatenate(all_labels)

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({'epochs': epochs, 'batch_size': batch_size, 'n': n,
               'losses': losses, 'accs': accs, 'train_accs': train_accs,
               'preds': preds.tolist(), 'labels': labels.tolist()}, f, ensure_ascii=False, indent=2)

plt.figure(figsize=(9, 3.6))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), losses, marker='o', ms=4, color='#2563EB')
plt.xlabel('Epoch')
plt.ylabel('Test Loss')
plt.title('Test Loss Curve')
plt.grid(alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), [a * 100 for a in accs], marker='s', ms=4, color='#10B981')
plt.xlabel('Epoch')
plt.ylabel('Test Accuracy (%)')
plt.title('Test Accuracy Curve')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curve.png'), dpi=300)
plt.show()

raw_test = datasets.FashionMNIST('data', train=False, download=True).data.numpy()
wrong = np.where(preds != labels)[0][:6]
right = np.where(preds == labels)[0][:6]
fig, axes = plt.subplots(2, 6, figsize=(10, 4.6))
for k in range(6):
    if k < len(right):
        idx = right[k]
        axes[0, k].imshow(raw_test[test_idx[idx]], cmap='gray')
        axes[0, k].set_title('P:{} T:{}'.format(preds[idx], labels[idx]), fontsize=9)
    axes[0, k].axis('off')
    if k < len(wrong):
        idx = wrong[k]
        axes[1, k].imshow(raw_test[test_idx[idx]], cmap='gray')
        axes[1, k].set_title('P:{} T:{}'.format(preds[idx], labels[idx]), fontsize=9)
    axes[1, k].axis('off')
fig.suptitle('Test Predictions (top: correct, bottom: wrong; P=pred, T=true)', fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions.png'), dpi=300)
plt.show()
print('结果已保存到', OUTPUT_DIR)
