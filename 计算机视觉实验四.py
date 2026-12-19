import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

OUTPUT_DIR = 'output_images4'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 2048
EPOCHS = 30
LR = 0.01

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备：', device)
if device.type == 'cuda':
    print('GPU 型号：', torch.cuda.get_device_name(0))

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

train_ds = datasets.MNIST('data', train=True, download=True)
test_ds = datasets.MNIST('data', train=False, download=True)

x_train = train_ds.data.float().div(255).view(-1, 784).to(device)
y_train = train_ds.targets.long().to(device)
x_test = test_ds.data.float().div(255).view(-1, 784).to(device)
y_test = test_ds.targets.long().to(device)
n_train = x_train.shape[0]
n_test = x_test.shape[0]

print('训练集样本数：{}'.format(n_train))
print('测试集样本数：{}'.format(n_test))


class mlp(nn.Module):
    def __init__(self):
        super(mlp, self).__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        a1 = self.l1(x)
        x1 = F.relu(a1)
        a2 = self.l2(x1)
        return a2


model = mlp().to(device)
optimizer = optim.SGD(model.parameters(), lr=LR)

train_losses, train_accs = [], []
test_losses, test_accs = [], []
log_lines = []

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(n_train, device=device)
    running_loss, correct = 0.0, 0
    for i in range(0, n_train, BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]
        xb, yb = x_train[idx], y_train[idx]
        optimizer.zero_grad()
        output = model(xb)
        loss = F.cross_entropy(output, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * yb.size(0)
        correct += (output.argmax(dim=1) == yb).sum().item()
    train_losses.append(running_loss / n_train)
    train_accs.append(correct / n_train)

    model.eval()
    with torch.no_grad():
        output = model(x_test)
        total_loss = F.cross_entropy(output, y_test, reduction='sum').item()
        pred = output.argmax(dim=1)
        test_loss = total_loss / n_test
        test_acc = (pred == y_test).sum().item() / n_test
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    msg = 'epoch {}: loss={:.4f}, acc={:.4f}'.format(epoch, test_loss, test_acc)
    print(msg)
    log_lines.append(msg)

final_pred = pred.cpu().numpy()
final_label = y_test.cpu().numpy()

with open(os.path.join(OUTPUT_DIR, 'train_log.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(log_lines) + '\n')

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'lr': LR,
               'train_loss': train_losses, 'train_acc': train_accs,
               'test_loss': test_losses, 'test_acc': test_accs,
               'preds': final_pred.tolist(), 'labels': final_label.tolist()}, f, ensure_ascii=False, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].plot(range(1, EPOCHS + 1), test_losses, color='#EF4444', lw=1.8)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Test Loss')
axes[0].set_title('Test Loss Curve')
axes[0].grid(alpha=0.3)
axes[1].plot(range(1, EPOCHS + 1), [a * 100 for a in train_accs], color='#2563EB', lw=1.8, label='Train Acc')
axes[1].plot(range(1, EPOCHS + 1), [a * 100 for a in test_accs], color='#10B981', lw=1.8, label='Test Acc')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Accuracy Curve')
axes[1].grid(alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curve.png'), dpi=300)
plt.show()

raw_img = test_ds.data.numpy()
wrong = np.where(final_pred != final_label)[0][:5]
right = np.where(final_pred == final_label)[0][:5]
fig, axes = plt.subplots(2, 5, figsize=(9, 4.6))
for k in range(5):
    axes[0, k].imshow(raw_img[right[k]], cmap='gray')
    axes[0, k].set_title('P:{} T:{}'.format(final_pred[right[k]], final_label[right[k]]), fontsize=10)
    axes[0, k].axis('off')
    axes[1, k].imshow(raw_img[wrong[k]], cmap='gray')
    axes[1, k].set_title('P:{} T:{}'.format(final_pred[wrong[k]], final_label[wrong[k]]), fontsize=10)
    axes[1, k].axis('off')
fig.suptitle('Test Recognition Results (top: correct, bottom: wrong; P=pred, T=true)', fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions.png'), dpi=300)
plt.show()
print('训练完成，最终测试准确率：{:.4f}'.format(test_accs[-1]))