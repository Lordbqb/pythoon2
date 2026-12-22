# -*- coding: utf-8 -*-
"""Общие настройки для шагов 2-5. Меняйте только этот файл."""
from pathlib import Path

BASE_DIR = Path(r"D:\УЧЁБА\Python sem3\ysr2")

DATA_DIR = BASE_DIR / "data"        # data/train, data/val, data/test
OUT_DIR = BASE_DIR / "outputs"      # графики, истории обучения, таблицы
MODEL_DIR = BASE_DIR / "models"     # сохранённые модели

# как в примере Keras
SEED = 1337
IMAGE_SIZE = (180, 180)             
BATCH_SIZE = 128 
EPOCHS = 25
LEARNING_RATE = 3e-4

# Модель из примера Keras (мини-Xception) тяжёлая для процессора.
# FULL_MODEL = True  -> размеры слоёв как в примере (128, 256, 512, 728, 1024)
# FULL_MODEL = False -> облегчённая версия, та же структура, меньше фильтров
FULL_MODEL = False

# Быстрая проверка, что код работает: 1 эпоха на нескольких пакетах
QUICK_TEST = False

for d in (OUT_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
