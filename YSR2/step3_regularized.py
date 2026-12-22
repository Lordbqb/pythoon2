# -*- coding: utf-8 -*-
"""
УСР, вариант 1. ШАГ 3: регуляризованная модель (эксперимент B) в TensorFlow/Keras.
Та же архитектура, seed, размер изображений, batch size и learning rate, что в A.
Добавлено: аугментация, Dropout, ранняя остановка, снижение learning rate при застое.
"""

# %% Ячейка 1. Импорты, seed, версии
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import json, time, platform
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
import tensorflow as tf
import config as cfg
import common

keras.utils.set_random_seed(cfg.SEED)
print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)

# Параметры эксперимента B (всё в одном месте, чтобы вписать в отчёт)
TAG = "B_regularized"
DROPOUT_RATE = 0.5          # доля "выключаемых" нейронов перед выходным слоем
ES_PATIENCE = 6             # ранняя остановка: ждать 6 эпох без улучшения val_loss
LR_FACTOR = 0.5             # при застое уменьшать learning rate в 2 раза
LR_PATIENCE = 3             # ... если val_loss не улучшался 3 эпохи
MIN_LR = 1e-6

# %% Ячейка 2. Загрузка train и val (test НЕ трогаем)
train_ds = common.load_split("train", shuffle=True)
val_ds = common.load_split("val", shuffle=cfg.QUICK_TEST)
print("Классы:", train_ds.class_names, "-> Cat=0, Dog=1")

if cfg.QUICK_TEST:
    train_ds = train_ds.take(5)
    val_ds = val_ds.take(2)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# %% Ячейка 3. Аугментация и её просмотр
# Слои аугментации активны только при обучении. На val и test они не работают.
augmentation = [
    layers.RandomFlip("horizontal", seed=cfg.SEED),       # зеркальное отражение
    layers.RandomRotation(0.1, seed=cfg.SEED),            # поворот до +-10% от 360 градусов (+-36)
    layers.RandomZoom(0.1, seed=cfg.SEED),                # масштаб +-10%
]
aug_block = keras.Sequential(augmentation)

plt.figure(figsize=(8, 8))
for images, _ in train_ds.take(1):
    for i in range(9):
        aug = aug_block(images[0:1], training=True)       # одна и та же картинка, разные искажения
        plt.subplot(3, 3, i + 1)
        plt.imshow(np.array(aug[0]).astype("uint8"))
        plt.axis("off")
plt.suptitle("Одна картинка после случайной аугментации")
plt.tight_layout()
plt.show()

# %% Ячейка 4. Построение и компиляция модели
model = common.make_model(cfg.IMAGE_SIZE + (3,), dropout_rate=DROPOUT_RATE, augmentation=augmentation)
common.compile_model(model)
model.summary()

# %% Ячейка 5. Обучение (эксперимент B)
epochs = 1 if cfg.QUICK_TEST else cfg.EPOCHS
callbacks = [
    # 1) сохраняем лучшую по val_loss версию
    keras.callbacks.ModelCheckpoint(cfg.MODEL_DIR / f"{TAG}_best.keras",
                                    monitor="val_loss", save_best_only=True),
    # 2) ранняя остановка: прекращаем, если val_loss долго не улучшается
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=ES_PATIENCE,
                                  restore_best_weights=True, verbose=1),
    # 3) при застое уменьшаем шаг обучения
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=LR_FACTOR,
                                      patience=LR_PATIENCE, min_lr=MIN_LR, verbose=1),
]
t0 = time.time()
history = model.fit(train_ds, epochs=epochs, validation_data=val_ds, callbacks=callbacks)
train_time = time.time() - t0
print("Время обучения, мин:", round(train_time / 60, 1))

# После ранней остановки в model уже лежат лучшие веса (restore_best_weights=True)
model.save(cfg.MODEL_DIR / f"{TAG}_final.keras")
common.save_history(history, TAG)

# %% Ячейка 6. Графики, параметры и сравнение A и B
common.plot_history(history.history, TAG, "Эксперимент B: аугментация + dropout + ранняя остановка")

h = history.history
best_epoch = int(np.argmin(h["val_loss"])) + 1
info = {
    "experiment": TAG, "epochs_planned": epochs, "epochs_run": len(h["loss"]),
    "best_epoch_by_val_loss": best_epoch,
    "min_val_loss": float(min(h["val_loss"])), "max_val_acc": float(max(h["val_acc"])),
    "augmentation": ["RandomFlip(horizontal)", "RandomRotation(0.1)", "RandomZoom(0.1)"],
    "dropout_rate": DROPOUT_RATE,
    "early_stopping": {"monitor": "val_loss", "patience": ES_PATIENCE, "restore_best_weights": True},
    "reduce_lr_on_plateau": {"factor": LR_FACTOR, "patience": LR_PATIENCE, "min_lr": MIN_LR},
    "batch_size": cfg.BATCH_SIZE, "image_size": cfg.IMAGE_SIZE, "optimizer": "Adam",
    "learning_rate_start": cfg.LEARNING_RATE, "loss": "BinaryCrossentropy(from_logits=True)",
    "full_model": cfg.FULL_MODEL, "params": int(model.count_params()), "seed": cfg.SEED,
    "train_time_min": round(train_time / 60, 1),
    "tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version(),
}
with open(cfg.OUT_DIR / f"info_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

# Сравнение A и B по истории обучения (только train и val, test не используется)
def summary(hist):
    i = int(np.argmin(hist["val_loss"]))          # лучшая эпоха по val_loss
    return {
        "эпох выполнено": len(hist["loss"]),
        "лучшая эпоха (по val_loss)": i + 1,
        "min val_loss": round(hist["val_loss"][i], 4),
        "val_acc на лучшей эпохе": round(hist["val_acc"][i], 4),
        "train_acc на лучшей эпохе": round(hist["acc"][i], 4),
        "разрыв train-val acc на лучшей эпохе": round(hist["acc"][i] - hist["val_acc"][i], 4),
        "max val_acc": round(max(hist["val_acc"]), 4),
        "размах val_loss (max-min)": round(max(hist["val_loss"]) - min(hist["val_loss"]), 3),
    }

with open(cfg.OUT_DIR / "history_A_baseline.json", encoding="utf-8") as f:
    hist_A = json.load(f)
rows = {"A (базовая)": summary(hist_A), "B (регуляризация)": summary(h)}

import pandas as pd
table = pd.DataFrame(rows)
table.to_csv(cfg.OUT_DIR / "compare_A_B.csv", encoding="utf-8-sig")
print(table.to_string())