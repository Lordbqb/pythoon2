# -*- coding: utf-8 -*-
"""
УСР, вариант 1. ШАГ 4: та же задача на PyTorch.
"""

# %% Ячейка 1. Импорты, seed, устройство
import json, time, platform
import numpy as np
import matplotlib.pyplot as plt
import torch
import config as cfg
import torch_common as tc

USE_REG = True
TAG = "P_B_regularized" if USE_REG else "P_A_baseline"
DROPOUT_RATE = 0.5 if USE_REG else 0.0
ES_PATIENCE, LR_FACTOR, LR_PATIENCE, MIN_LR = 6, 0.5, 3, 1e-6

tc.set_seed(cfg.SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| устройство:", device, "| эксперимент:", TAG)

# %% Ячейка 2. Загрузка train и val (test НЕ трогаем)
# При первом запуске картинки читаются и сохраняются в кэш.
x_train, y_train, _ = tc.load_split("train")
x_val, y_val, _ = tc.load_split("val")
if cfg.QUICK_TEST:                       # режим проверки: небольшой случайный кусок
    rng = np.random.default_rng(cfg.SEED)
    i = rng.permutation(len(x_train))[:5 * cfg.BATCH_SIZE]
    j = rng.permutation(len(x_val))[:2 * cfg.BATCH_SIZE]
    x_train, y_train, x_val, y_val = x_train[i], y_train[i], x_val[j], y_val[j]
x_train, y_train = torch.from_numpy(x_train), torch.from_numpy(y_train)
x_val, y_val = torch.from_numpy(x_val), torch.from_numpy(y_val)
print("train:", tuple(x_train.shape), "| val:", tuple(x_val.shape))
print("Cat/Dog в train:", int((y_train == 0).sum()), int((y_train == 1).sum()),
      "| в val:", int((y_val == 0).sum()), int((y_val == 1).sum()))

# %% Ячейка 3. Просмотр картинок (и аугментации, если USE_REG)
plt.figure(figsize=(8, 8))
step = len(x_train) // 9                 # берём картинки из разных мест
for k in range(9):
    img = x_train[k * step:k * step + 1].float() / 255.0
    if USE_REG:
        img = tc.augment(img)            # одна и та же картинка, разные искажения
    plt.subplot(3, 3, k + 1)
    plt.imshow(img[0].permute(1, 2, 0).numpy())
    plt.title(["Cat", "Dog"][int(y_train[k * step])])
    plt.axis("off")
plt.tight_layout(); plt.show()

# %% Ячейка 4. Модель, оптимизатор
model = tc.MiniXception(dropout_rate=DROPOUT_RATE).to(device)
n_params = sum(p.numel() for p in model.parameters())
print("Обучаемых параметров:", n_params, "| ожидается 284 321 (в Keras 286 945 = 284 321 + 2 624 статистик BatchNorm)")
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, eps=1e-7)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR,
    threshold=1e-4, threshold_mode="abs") if USE_REG else None
print(model)

# %% Ячейка 5. Обучение
epochs = 1 if cfg.QUICK_TEST else cfg.EPOCHS
gen = torch.Generator().manual_seed(cfg.SEED)          # воспроизводимое перемешивание train
history = {"loss": [], "acc": [], "val_loss": [], "val_acc": [], "lr": []}
best_val, best_epoch, wait = float("inf"), 0, 0
best_path = cfg.MODEL_DIR / f"{TAG}_best.pt"
t0 = time.time()
for ep in range(1, epochs + 1):
    t_ep = time.time()
    tr_loss, tr_acc = tc.run_epoch(model, x_train, y_train, cfg.BATCH_SIZE, device,
                                   optimizer=optimizer, use_aug=USE_REG, generator=gen)
    va_loss, va_acc = tc.run_epoch(model, x_val, y_val, cfg.BATCH_SIZE, device)
    lr_now = optimizer.param_groups[0]["lr"]
    for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc, lr_now)):
        history[k].append(float(v))
    print(f"Эпоха {ep:2d}/{epochs} | loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val_loss {va_loss:.4f} val_acc {va_acc:.4f} | lr {lr_now:.1e} | {time.time()-t_ep:.0f} с")

    if va_loss < best_val:                              # аналог ModelCheckpoint(save_best_only)
        best_val, best_epoch, wait = va_loss, ep, 0
        torch.save(model.state_dict(), best_path)
    else:
        wait += 1
    if USE_REG:
        scheduler.step(va_loss)                         # аналог ReduceLROnPlateau
        if wait >= ES_PATIENCE:                         # аналог EarlyStopping
            print(f"Ранняя остановка на эпохе {ep}. Лучшая эпоха: {best_epoch}")
            break
train_time = time.time() - t0
print("Время обучения, мин:", round(train_time / 60, 1))

model.load_state_dict(torch.load(best_path, map_location=device))   # возвращаем лучшие веса
with open(cfg.OUT_DIR / f"history_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)

# %% Ячейка 6. Графики, параметры и сравнение с Keras
tc.plot_history(history, TAG, f"PyTorch, {'эксперимент B' if USE_REG else 'эксперимент A'}")
info = {
    "experiment": TAG, "framework": "PyTorch", "epochs_run": len(history["loss"]),
    "best_epoch_by_val_loss": best_epoch, "min_val_loss": best_val,
    "max_val_acc": max(history["val_acc"]), "dropout_rate": DROPOUT_RATE,
    "augmentation": USE_REG, "early_stopping_patience": ES_PATIENCE if USE_REG else None,
    "batch_size": cfg.BATCH_SIZE, "image_size": cfg.IMAGE_SIZE, "learning_rate_start": cfg.LEARNING_RATE,
    "full_model": cfg.FULL_MODEL, "params": n_params, "seed": cfg.SEED,
    "train_time_min": round(train_time / 60, 1), "torch": torch.__version__,
    "python": platform.python_version(), "device": str(device),
}
with open(cfg.OUT_DIR / f"info_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

def summary(h):
    i = int(np.argmin(h["val_loss"]))
    return {"эпох выполнено": len(h["loss"]), "лучшая эпоха (по val_loss)": i + 1,
            "min val_loss": round(h["val_loss"][i], 4), "val_acc на лучшей эпохе": round(h["val_acc"][i], 4),
            "train_acc на лучшей эпохе": round(h["acc"][i], 4),
            "разрыв train-val acc": round(h["acc"][i] - h["val_acc"][i], 4),
            "max val_acc": round(max(h["val_acc"]), 4),
            "размах val_loss (max-min)": round(max(h["val_loss"]) - min(h["val_loss"]), 3)}

import pandas as pd
keras_tag = "B_regularized" if USE_REG else "A_baseline"
with open(cfg.OUT_DIR / f"history_{keras_tag}.json", encoding="utf-8") as f:
    h_keras = json.load(f)
table = pd.DataFrame({f"Keras {keras_tag}": summary(h_keras), f"PyTorch {TAG}": summary(history)})
table.to_csv(cfg.OUT_DIR / f"compare_keras_pytorch_{keras_tag}.csv", encoding="utf-8-sig")
print(table.to_string())