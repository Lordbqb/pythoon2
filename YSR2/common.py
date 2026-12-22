# -*- coding: utf-8 -*-
"""Функции, общие для всех экспериментов: данные, модель, графики."""
import json
import keras
from keras import layers
import matplotlib
import matplotlib.pyplot as plt
import config as cfg


def load_split(name, shuffle):
    """Загружает одну выборку (train / val / test) из папки data."""
    return keras.utils.image_dataset_from_directory(
        cfg.DATA_DIR / name,
        labels="inferred",
        label_mode="int",          # метка 0 или 1
        class_names=["Cat", "Dog"],  # Cat = 0, Dog = 1
        image_size=cfg.IMAGE_SIZE,
        batch_size=cfg.BATCH_SIZE,
        shuffle=shuffle,
        seed=cfg.SEED,
    )


def make_model(input_shape, dropout_rate=0.0, augmentation=None):
    """Мини-Xception из примера Keras.
    dropout_rate=0.0 -> без dropout (эксперимент A).
    augmentation     -> список слоёв аугментации или None."""
    if cfg.FULL_MODEL:
        entry, blocks, last = 128, [256, 512, 728], 1024
    else:
        entry, blocks, last = 32, [64, 128, 256], 384

    inputs = keras.Input(shape=input_shape)
    x = inputs
    if augmentation:                      # слои работают только при обучении
        for layer in augmentation:
            x = layer(x)

    x = layers.Rescaling(1.0 / 255)(x)    # пиксели 0..255 -> 0..1
    x = layers.Conv2D(entry, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    previous = x

    for size in blocks:
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(previous)
        x = layers.add([x, residual])
        previous = x

    x = layers.SeparableConv2D(last, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation=None)(x)   # 1 число (логит): P(собака)
    return keras.Model(inputs, outputs)


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(cfg.LEARNING_RATE),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[keras.metrics.BinaryAccuracy(name="acc")],
    )


def save_history(history, tag):
    """Сохраняет историю обучения в json (потом можно построить графики заново)."""
    path = cfg.OUT_DIR / f"history_{tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    return path


def plot_history(history_dict, tag, title):
    """Два графика: точность и функция потерь (train и val)."""
    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history_dict["acc"], "o-", label="train")
    axes[0].plot(epochs, history_dict["val_acc"], "o-", label="val")
    axes[0].set_title("Точность (accuracy)")
    axes[0].set_xlabel("Эпоха"); axes[0].set_ylabel("accuracy"); axes[0].legend(); axes[0].grid(alpha=.3)

    axes[1].plot(epochs, history_dict["loss"], "o-", label="train")
    axes[1].plot(epochs, history_dict["val_loss"], "o-", label="val")
    axes[1].set_title("Функция потерь (loss)")
    axes[1].set_xlabel("Эпоха"); axes[1].set_ylabel("loss"); axes[1].legend(); axes[1].grid(alpha=.3)

    fig.suptitle(title)
    fig.tight_layout()
    path = cfg.OUT_DIR / f"curves_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.show()
    return path
