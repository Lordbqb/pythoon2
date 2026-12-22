# -*- coding: utf-8 -*-
"""
УСР, вариант 1. ШАГ 2: базовая модель (эксперимент A) в TensorFlow/Keras.
Без аугментации, без dropout, без ранней остановки.
"""

# %% Ячейка 1. Импорты, seed, версии
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"      # необязательно: убирает сообщения oneDNN
import json, time, platform
import keras
import tensorflow as tf
import config as cfg
import common

keras.utils.set_random_seed(cfg.SEED)           # фиксирует seed для Python, numpy и TF
print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("Устройства:", tf.config.list_physical_devices())

# %% Ячейка 2. Загрузка train и val (test НЕ трогаем)
train_ds = common.load_split("train", shuffle=True)
val_ds = common.load_split("val", shuffle=cfg.QUICK_TEST)
print("Классы:", train_ds.class_names, "-> Cat=0, Dog=1")

if cfg.QUICK_TEST:                              # режим проверки: мало пакетов
    train_ds = train_ds.take(5)
    val_ds = val_ds.take(2)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# %% Ячейка 3. Просмотр нескольких изображений (проверка меток)
import numpy as np
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 8))
for images, labels in train_ds.take(1):
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(np.array(images[i]).astype("uint8"))
        plt.title(["Cat", "Dog"][int(labels[i])])
        plt.axis("off")
plt.tight_layout()
plt.show()

# %% Ячейка 4. Построение и компиляция модели
model = common.make_model(cfg.IMAGE_SIZE + (3,), dropout_rate=0.0, augmentation=None)
common.compile_model(model)
model.summary()

# %% Ячейка 5. Обучение (эксперимент A)
epochs = 1 if cfg.QUICK_TEST else cfg.EPOCHS
tag = "A_baseline"
callbacks = [
    # сохраняем лучшую по val_loss версию модели (её сдаём на проверку)
    keras.callbacks.ModelCheckpoint(cfg.MODEL_DIR / f"{tag}_best.keras",
                                    monitor="val_loss", save_best_only=True),
]
t0 = time.time()
history = model.fit(train_ds, epochs=epochs, validation_data=val_ds, callbacks=callbacks)
train_time = time.time() - t0
print("Время обучения, мин:", round(train_time / 60, 1))

model.save(cfg.MODEL_DIR / f"{tag}_last.keras")
common.save_history(history, tag)

# %% Ячейка 6. Графики и параметры для отчёта
common.plot_history(history.history, tag, "Эксперимент A: базовая модель")

best_epoch = int(np.argmin(history.history["val_loss"])) + 1
info = {
    "experiment": tag, "epochs": epochs, "batch_size": cfg.BATCH_SIZE,
    "image_size": cfg.IMAGE_SIZE, "optimizer": "Adam", "learning_rate": cfg.LEARNING_RATE,
    "loss": "BinaryCrossentropy(from_logits=True)", "metrics": "BinaryAccuracy",
    "full_model": cfg.FULL_MODEL, "params": int(model.count_params()),
    "seed": cfg.SEED, "best_epoch_by_val_loss": best_epoch,
    "min_val_loss": float(min(history.history["val_loss"])),
    "max_val_acc": float(max(history.history["val_acc"])),
    "train_time_min": round(train_time / 60, 1),
    "tensorflow": tf.__version__, "keras": keras.__version__,
    "python": platform.python_version(), "device": [d.name for d in tf.config.list_physical_devices()],
}
with open(cfg.OUT_DIR / f"info_{tag}.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print(json.dumps(info, indent=2, ensure_ascii=False))
