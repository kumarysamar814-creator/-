import os
import time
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

SEED = 42
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
IMAGE_SIZE = 299
N_TRAIN_MAIN = 600
N_TEST = 500

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
CLASS_NAMES_CN = ['T恤', '裤子', '套头衫', '连衣裙', '外套',
                  '凉鞋', '衬衫', '运动鞋', '包', '短靴']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备：', device)
if device.type == 'cuda':
    print('GPU 型号：', torch.cuda.get_device_name(0))

log_file = open(os.path.join(OUTPUT_DIR, 'train_log.txt'), 'w', encoding='utf-8')


def log(msg):
    print(msg)
    log_file.write(str(msg) + '\n')
    log_file.flush()


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transform(normalize=True):
    ops = [
        transforms.Resize(IMAGE_SIZE),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ]
    if normalize:
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def load_datasets(normalize=True):
    train_full = datasets.FashionMNIST('data', train=True, download=True,
                                       transform=make_transform(normalize))
    test_full = datasets.FashionMNIST('data', train=False, download=True,
                                      transform=make_transform(normalize))
    return train_full, test_full


set_seed(SEED)
_rng_split = np.random.default_rng(SEED)
_train_perm = _rng_split.permutation(60000)
_test_indices = _rng_split.choice(10000, N_TEST, replace=False)


def build_loaders(n_train, normalize=True):
    train_full, test_full = load_datasets(normalize)
    train_idx = _train_perm[:n_train]
    train_loader = torch.utils.data.DataLoader(
        Subset(train_full, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(
        Subset(test_full, _test_indices), batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def build_model(pretrained=True, freeze_backbone=False, num_classes=10):
    if pretrained:
        model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    else:
        try:
            model = models.inception_v3(weights=None, init_weights=True)
        except TypeError:
            model = models.inception_v3(weights=None)

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if getattr(model, 'AuxLogits', None) is not None:
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)

    if freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith('fc.'):
                p.requires_grad = False
        model.aux_logits = False
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def evaluate(model, loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if hasattr(out, 'logits'):
                out = out.logits
            total_loss += F.cross_entropy(out, y, reduction='sum').item()
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            preds.append(pred.cpu().numpy())
            labels.append(y.cpu().numpy())
    return total_loss / total, correct / total, np.concatenate(preds), np.concatenate(labels)


def run_experiment(tag, desc, n_train=600, pretrained=True, freeze_backbone=False,
                   lr=LR, epochs=EPOCHS, normalize=True):
    set_seed(SEED)
    train_loader, test_loader = build_loaders(n_train, normalize)
    model = build_model(pretrained, freeze_backbone).to(device)
    params_total, params_trainable = count_params(model)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    log('')
    log('=' * 70)
    log('[{}] {}'.format(tag, desc))
    log('训练样本 {} 张，测试样本 {} 张，学习率 {}，epochs {}'.format(
        len(train_loader.dataset), len(test_loader.dataset), lr, epochs))
    log('参数量：总计 {:,}，可训练 {:,}'.format(params_total, params_trainable))

    hist = {'tag': tag, 'desc': desc, 'n_train': n_train, 'pretrained': pretrained,
            'freeze_backbone': freeze_backbone, 'lr': lr, 'epochs': epochs,
            'normalize': normalize, 'params_total': params_total,
            'params_trainable': params_trainable,
            'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    t0 = time.time()
    for epoch in range(epochs):
        if freeze_backbone:
            model.eval()
        else:
            model.train()

        running_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            if hasattr(out, 'logits'):
                out = out.logits
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        train_loss, train_acc = running_loss / total, correct / total
        test_loss, test_acc, preds, labels = evaluate(model, test_loader)

        hist['train_loss'].append(train_loss)
        hist['train_acc'].append(train_acc)
        hist['test_loss'].append(test_loss)
        hist['test_acc'].append(test_acc)
        log('epoch {:2d}: train_loss={:.4f}, train_acc={:.4f}, test_loss={:.4f}, test_acc={:.4f}'.format(
            epoch, train_loss, train_acc, test_loss, test_acc))

    hist['time'] = time.time() - t0
    hist['final_acc'] = hist['test_acc'][-1]
    hist['best_acc'] = max(hist['test_acc'])
    hist['preds'] = preds.tolist()
    hist['labels'] = labels.tolist()
    log('耗时 {:.1f} 秒，最终测试准确率 {:.4f}，最高 {:.4f}'.format(
        hist['time'], hist['final_acc'], hist['best_acc']))
    return hist


def plot_data_samples():
    raw = datasets.FashionMNIST('data', train=True, download=True)
    targets = np.array(raw.targets)
    fig, axes = plt.subplots(2, 5, figsize=(9, 4.8))
    for c in range(10):
        idx = int(np.where(targets == c)[0][0])
        img = raw.data[idx].numpy()
        ax = axes[c // 5, c % 5]
        ax.imshow(img, cmap='gray')
        ax.set_title('{} {}'.format(c, CLASS_NAMES_EN_SHORT[c]), fontsize=10)
        ax.axis('off')
    fig.suptitle('Fashion-MNIST Samples (28x28)', fontsize=12)
    plt.tight_layout(h_pad=1.2, rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUTPUT_DIR, 'data_samples.png'), dpi=300)
    plt.show()


CLASS_NAMES_EN_SHORT = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


plot_data_samples()

results = {}

results['main'] = run_experiment(
    'main', '主实验：预训练 Inception-v3 + 全量微调（n=100，600 张训练样本）',
    n_train=600, pretrained=True, freeze_backbone=False, lr=LR)

results['scratch'] = run_experiment(
    'scratch', '对照 1：随机初始化从头训练（lr=1e-4）',
    n_train=600, pretrained=False, freeze_backbone=False, lr=LR)

results['scratch_lr1e3'] = run_experiment(
    'scratch_lr1e3', '对照 2：随机初始化从头训练（lr=1e-3）',
    n_train=600, pretrained=False, freeze_backbone=False, lr=1e-3)

results['frozen'] = run_experiment(
    'frozen', '对照 3：冻结卷积骨干，仅训练分类层（预训练）',
    n_train=600, pretrained=True, freeze_backbone=True, lr=LR)

results['no_norm'] = run_experiment(
    'no_norm', '对照 4：预训练模型，但不做 ImageNet 归一化',
    n_train=600, pretrained=True, freeze_backbone=False, lr=LR, normalize=False)

results['data_1200'] = run_experiment(
    'data_1200', '扩展 1：训练样本增加到 1200 张（n=50）',
    n_train=1200, pretrained=True, freeze_backbone=False, lr=LR)

results['data_3000'] = run_experiment(
    'data_3000', '扩展 2：训练样本增加到 3000 张（n=20）',
    n_train=3000, pretrained=True, freeze_backbone=False, lr=LR)


main_hist = results['main']

plt.figure(figsize=(9, 3.6))
plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS + 1), main_hist['train_loss'], label='Train Loss')
plt.plot(range(1, EPOCHS + 1), main_hist['test_loss'], label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve (Pretrained, 600 samples)')
plt.grid(alpha=0.3)
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS + 1), [a * 100 for a in main_hist['train_acc']], label='Train Acc')
plt.plot(range(1, EPOCHS + 1), [a * 100 for a in main_hist['test_acc']], label='Test Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Curve (Pretrained, 600 samples)')
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curve.png'), dpi=300)
plt.show()

plt.figure(figsize=(8, 4.2))
styles = [('main', 'Pretrained + fine-tune', '#2563EB', 'o'),
          ('scratch', 'Random init, lr=1e-4', '#EF4444', 's'),
          ('scratch_lr1e3', 'Random init, lr=1e-3', '#F59E0B', '^'),
          ('frozen', 'Pretrained + frozen backbone', '#10B981', 'D')]
for key, label, color, marker in styles:
    h = results[key]
    plt.plot(range(1, EPOCHS + 1), [a * 100 for a in h['test_acc']],
             marker=marker, ms=4, lw=1.6, color=color, label=label)
plt.xlabel('Epoch')
plt.ylabel('Test Accuracy (%)')
plt.title('Test Accuracy under Different Training Strategies')
plt.grid(alpha=0.3)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'compare_strategy.png'), dpi=300)
plt.show()

data_runs = [('main', '600 (n=100)'), ('data_1200', '1200 (n=50)'), ('data_3000', '3000 (n=20)')]
xs = [results[k]['n_train'] for k, _ in data_runs]
ys = [results[k]['final_acc'] * 100 for k, _ in data_runs]
plt.figure(figsize=(6.4, 3.8))
bars = plt.bar([str(x) for x in xs], ys, color=['#93C5FD', '#60A5FA', '#2563EB'], width=0.55)
for b, v in zip(bars, ys):
    plt.text(b.get_x() + b.get_width() / 2, v + 0.6, '{:.1f}%'.format(v), ha='center', fontsize=10)
plt.xlabel('Training samples')
plt.ylabel('Test Accuracy (%)')
plt.title('Effect of Training Data Size (Pretrained, 10 epochs)')
plt.ylim(0, 100)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'data_size.png'), dpi=300)
plt.show()

h = results['data_3000']
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(h['labels'], h['preds']):
    cm[t, p] += 1

fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels(CLASS_NAMES_EN_SHORT, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(CLASS_NAMES_EN_SHORT, fontsize=9)
for i in range(10):
    for j in range(10):
        if cm[i, j] > 0:
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > cm.max() * 0.6 else 'black')
ax.set_xlabel('Predicted label')
ax.set_ylabel('True label')
ax.set_title('Confusion Matrix (3000 training samples, 500 test samples)')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
plt.show()

h = results['data_3000']
test_full = datasets.FashionMNIST('data', train=False, download=True)
raw_test = test_full.data.numpy()
labels_arr = np.array(h['labels'])
preds_arr = np.array(h['preds'])
fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
picked = []
for c in range(10):
    cand = np.where(labels_arr == c)[0]
    if len(cand) == 0:
        continue
    picked.append(cand[0])
for k, idx in enumerate(picked):
    ax = axes[k // 5, k % 5]
    ax.imshow(raw_test[_test_indices[idx]], cmap='gray')
    ok = 'OK' if labels_arr[idx] == preds_arr[idx] else 'X'
    ax.set_title('true:{}\npred:{} {}'.format(labels_arr[idx], preds_arr[idx], ok), fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions.png'), dpi=300)
plt.show()


summary = {}
for key, h in results.items():
    summary[key] = {
        'desc': h['desc'], 'n_train': h['n_train'], 'pretrained': h['pretrained'],
        'freeze_backbone': h['freeze_backbone'], 'lr': h['lr'], 'normalize': h['normalize'],
        'params_total': h['params_total'], 'params_trainable': h['params_trainable'],
        'train_loss': h['train_loss'], 'train_acc': h['train_acc'],
        'test_loss': h['test_loss'], 'test_acc': h['test_acc'],
        'time': h['time'], 'final_acc': h['final_acc'], 'best_acc': h['best_acc'],
        'labels': h['labels'], 'preds': h['preds'],
    }
with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({'config': {'seed': SEED, 'batch_size': BATCH_SIZE, 'epochs': EPOCHS,
                          'lr': LR, 'n_test': N_TEST, 'image_size': IMAGE_SIZE,
                          'class_names_en': CLASS_NAMES_EN_SHORT,
                          'class_names_cn': CLASS_NAMES_CN},
               'runs': summary}, f, ensure_ascii=False, indent=2)
log('')
log('结果已保存到：{}'.format(os.path.abspath(OUTPUT_DIR)))
log_file.close()
