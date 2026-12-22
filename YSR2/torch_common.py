# -*- coding: utf-8 -*-
"""Функции PyTorch-версии: кэш данных, мини-Xception, аугментация, обучение.
Повторяет Keras-версию (common.py): те же слои, те же размеры, тот же seed."""
import random
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import config as cfg

CLASS_NAMES = ["Cat", "Dog"]                  # Cat = 0, Dog = 1 (как в Keras)
CACHE_DIR = cfg.BASE_DIR / "cache_torch"      # сюда один раз сохраняем уменьшенные картинки
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------- данные ----------
def list_files(split):
    files, labels = [], []
    for label, cls in enumerate(CLASS_NAMES):
        folder = cfg.DATA_DIR / split / cls
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                files.append(str(p))
                labels.append(label)
    return files, np.array(labels, dtype=np.int64)


def _load_one(path):
    h, w = cfg.IMAGE_SIZE
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)    # (3, H, W)


def load_split(split):
    """Возвращает (x uint8 [N,3,H,W], y int64 [N], список файлов).
    При первом вызове читает картинки и сохраняет кэш .npy, потом берёт из кэша."""
    fx, fy, ff = (CACHE_DIR / f"{split}_x.npy", CACHE_DIR / f"{split}_y.npy",
                  CACHE_DIR / f"{split}_files.txt")
    if fx.exists() and fy.exists() and ff.exists():
        x, y = np.load(fx), np.load(fy)
        files = ff.read_text(encoding="utf-8").splitlines()
        return x, y, files
    files, y = list_files(split)
    print(f"[{split}] первый запуск: читаю и уменьшаю {len(files)} картинок...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        x = np.stack(list(ex.map(_load_one, files)))
    np.save(fx, x)
    np.save(fy, y)
    ff.write_text("\n".join(files), encoding="utf-8")
    return x, y, files


def batches(x, y, batch_size, shuffle, generator=None):
    """Отдаёт пакеты (x, y). При shuffle=True порядок каждый раз новый, но воспроизводимый."""
    n = len(x)
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        b = idx[i:i + batch_size]
        yield x[b], y[b]


# ---------- аугментация (только для train) ----------
def augment(x, flip=True, rotation=0.1, zoom=0.1):
    """x: float [N,3,H,W] в диапазоне 0..1. Каждой картинке свои случайные параметры.
    Аналог Keras: RandomFlip('horizontal'), RandomRotation(0.1), RandomZoom(0.1)."""
    n = x.shape[0]
    dev = x.device
    angle = (torch.rand(n, device=dev) * 2 - 1) * rotation * 2 * math.pi
    z = 1 + (torch.rand(n, device=dev) * 2 - 1) * zoom
    f = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0) if flip else torch.ones(n, device=dev)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = cos * f / z
    theta[:, 0, 1] = -sin / z
    theta[:, 1, 0] = sin * f / z
    theta[:, 1, 1] = cos / z
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)


# ---------- модель ----------
def _bn(c):
    # eps и momentum как в Keras (у PyTorch momentum считается "наоборот": 0.01 == Keras 0.99)
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class SepConv(nn.Module):
    """SeparableConv2D из Keras: поканальная свёртка 3x3 + свёртка 1x1."""
    def __init__(self, cin, cout):
        super().__init__()
        self.depth = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)
        self.point = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.point(self.depth(x))


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.sep1, self.bn1 = SepConv(cin, cout), _bn(cout)
        self.sep2, self.bn2 = SepConv(cout, cout), _bn(cout)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res = nn.Conv2d(cin, cout, 1, stride=2)

    def forward(self, x):
        y = F.relu(x)
        y = F.relu(self.bn1(self.sep1(y)))
        y = self.bn2(self.sep2(y))
        return self.pool(y) + self.res(x)


class MiniXception(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super().__init__()
        if cfg.FULL_MODEL:
            entry, blocks, last = 128, [256, 512, 728], 1024
        else:
            entry, blocks, last = 32, [64, 128, 256], 384
        self.entry = nn.Conv2d(3, entry, 3, stride=2, padding=1)
        self.entry_bn = _bn(entry)
        chans = [entry] + blocks
        self.blocks = nn.ModuleList([Block(chans[i], chans[i + 1]) for i in range(len(blocks))])
        self.last = SepConv(chans[-1], last)
        self.last_bn = _bn(last)
        self.drop = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.out = nn.Linear(last, 1)
        for m in self.modules():                 # инициализация как в Keras (Glorot, смещения = 0)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):                        # x: 0..1, форма [N,3,H,W]
        x = F.relu(self.entry_bn(self.entry(x)))
        for b in self.blocks:
            x = b(x)
        x = F.relu(self.last_bn(self.last(x)))
        x = x.mean(dim=(2, 3))                   # GlobalAveragePooling
        return self.out(self.drop(x)).squeeze(1)  # один логит на картинку


# ---------- обучение и оценка ----------
def run_epoch(model, x, y, batch_size, device, optimizer=None, use_aug=False, generator=None):
    """Одна эпоха. Если optimizer задан - обучение, иначе - проверка (без обновления весов)."""
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in batches(x, y, batch_size, shuffle=train, generator=generator):
            xb = xb.to(device).float() / 255.0
            yb = yb.to(device).float()
            if train and use_aug:
                xb = augment(xb)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                optimizer.zero_grad()
                (loss / len(xb)).backward()
                optimizer.step()
            total_loss += loss.item()
            correct += ((logits > 0).float() == yb).sum().item()
            n += len(xb)
    return total_loss / n, correct / n


def plot_history(h, tag, title):
    import matplotlib.pyplot as plt
    ep = range(1, len(h["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, name in ((ax[0], "acc", "Точность (accuracy)"), (ax[1], "loss", "Функция потерь (loss)")):
        a.plot(ep, h[k], "o-", label="train")
        a.plot(ep, h["val_" + k], "o-", label="val")
        a.set_title(name); a.set_xlabel("Эпоха"); a.set_ylabel(k); a.legend(); a.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    path = cfg.OUT_DIR / f"curves_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.show()
    return path