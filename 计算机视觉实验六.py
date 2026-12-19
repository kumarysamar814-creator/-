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