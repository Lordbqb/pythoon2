# -*- coding: utf-8 -*-
"""
УСР, вариант 1 (кошки и собаки). ШАГ 1: подготовка данных.
"""

# %% Ячейка 1. Настройки и версии библиотек
import os
import sys
import random
import shutil
import hashlib
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 1337                                  # то же число, что в примере Keras
BASE_DIR = Path(r"D:\УЧЁБА\Python sem3\ysr2")# рабочая папка
URL = ("https://download.microsoft.com/download/3/E/1/"
       "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip")
ZIP_PATH = BASE_DIR / "kagglecatsanddogs_5340.zip"
RAW_DIR = BASE_DIR / "raw"                   # сюда распакуется архив (папка PetImages)
SPLIT_DIR = BASE_DIR / "data"                # сюда сложим train / val / test
CLASSES = ("Cat", "Dog")

BASE_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)

print("Python:", sys.version.split()[0])
print("numpy:", np.__version__, "| pandas:", pd.__version__)
import PIL
print("Pillow:", PIL.__version__)
try:
    import tensorflow as tf
    import keras
    print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
except ImportError:
    print("TensorFlow/Keras пока не установлены (нужны на шаге 2)")
try:
    import torch
    print("PyTorch:", torch.__version__)
except ImportError:
    print("PyTorch не установлен (нужен только для этапа 4)")

# %% Ячейка 2. Скачивание и распаковка архива
if not ZIP_PATH.exists():
    print("Скачиваю архив...")
    urllib.request.urlretrieve(URL, ZIP_PATH)
print("Размер архива, МБ:", round(ZIP_PATH.stat().st_size / 1e6))

if not (RAW_DIR / "PetImages").exists():
    print("Распаковываю...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(RAW_DIR)
print("Содержимое raw:", [p.name for p in RAW_DIR.iterdir()])

# %% Ячейка 3. Сколько файлов в исходных папках
rows = []
for cls in CLASSES:
    for p in sorted((RAW_DIR / "PetImages" / cls).iterdir()):
        rows.append({"path": str(p), "label": cls, "name": p.name})
df = pd.DataFrame(rows)
print("Всего файлов в папках Cat и Dog:", len(df))
print(df["label"].value_counts())
print("Расширения файлов:", df["name"].str.extract(r"(\.[^.]+)$")[0].str.lower().value_counts().to_dict())

# %% Ячейка 4. Фильтрация плохих файлов
# Оставляем только файлы, в заголовке которых есть "JFIF"
def has_jfif(path):
    with open(path, "rb") as f:
        return b"JFIF" in f.peek(10)   # peek, как в примере Keras (смотрит начало файла)

# Доп. проверка: файл действительно открывается как картинка
def opens_ok(path):
    try:
        # Проверка средствами Pillow
        with Image.open(path) as im:
            im.verify()

        with Image.open(path) as im:
            im.convert("RGB").load()

        # Дополнительная проверка средствами TensorFlow
        raw = tf.io.read_file(str(path))
        image = tf.io.decode_image(
            raw,
            channels=3,
            expand_animations=False
        )
        tf.ensure_shape(image, [None, None, 3])

        return True

    except Exception:
        return False

df["jfif"] = df["path"].map(has_jfif)
print("Без JFIF в заголовке (отбрасываем, как в примере Keras):", int((~df["jfif"]).sum()))

df_ok = df[df["jfif"]].copy()
df_ok["opens"] = df_ok["path"].map(opens_ok)
print("Не открываются как изображение:", int((~df_ok["opens"]).sum()))
df_ok = df_ok[df_ok["opens"]].copy()
print("Осталось файлов:", len(df_ok))
print(df_ok["label"].value_counts())

# %% Ячейка 5. Поиск точных дубликатов
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

df_ok["md5"] = df_ok["path"].map(md5)
grp = df_ok.groupby("md5")

# один и тот же файл лежит в Cat и в Dog => метка неясна, выбрасываем все копии
n_labels = grp["label"].nunique()
conflict_hashes = n_labels[n_labels > 1].index
print("Хэшей с конфликтом меток (и кошка, и собака):", len(conflict_hashes))

# повторы внутри одного класса => оставляем одну копию
dup_mask = df_ok.duplicated("md5", keep="first")
print("Лишних копий (точных дубликатов):", int(dup_mask.sum()))

df_clean = df_ok[~df_ok["md5"].isin(conflict_hashes)]
df_clean = df_clean.sort_values("path").drop_duplicates("md5", keep="first").reset_index(drop=True)
print("Итого уникальных изображений:", len(df_clean))
print(df_clean["label"].value_counts())
print("Доля собак: %.3f" % (df_clean["label"].eq("Dog").mean()))

# %% Ячейка 6. Стратифицированное разбиение 70% / 15% / 15%
# Делим каждый класс отдельно -> доля кошек и собак одинакова во всех выборках
# random_state=SEED фиксирует перемешивание, поэтому разбиение воспроизводимо
parts = {"train": [], "val": [], "test": []}
for cls in CLASSES:
    d = df_clean[df_clean["label"] == cls].sample(frac=1.0, random_state=SEED)
    n = len(d)
    n_train, n_val = int(round(0.70 * n)), int(round(0.15 * n))
    parts["train"].append(d.iloc[:n_train])
    parts["val"].append(d.iloc[n_train:n_train + n_val])
    parts["test"].append(d.iloc[n_train + n_val:])

train_df = pd.concat(parts["train"]).assign(split="train")
val_df = pd.concat(parts["val"]).assign(split="val")
test_df = pd.concat(parts["test"]).assign(split="test")
all_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)

# проверка: ни один файл (по хэшу) не попал в две выборки сразу
assert all_df["md5"].is_unique
assert not set(train_df["md5"]) & set(test_df["md5"])
assert not set(train_df["md5"]) & set(val_df["md5"])
assert not set(val_df["md5"]) & set(test_df["md5"])
print("Проверка на утечку по точным дубликатам пройдена")

# %% Ячейка 7. Копируем файлы в папки data/train|val|test/Cat|Dog
if SPLIT_DIR.exists():
    shutil.rmtree(SPLIT_DIR)          # чтобы повторный запуск не плодил старые файлы
for _, r in all_df.iterrows():
    dst = SPLIT_DIR / r["split"] / r["label"]
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(r["path"], dst / r["name"])

all_df.drop(columns=["path"]).to_csv(BASE_DIR / "split_table.csv", index=False)

# %% Ячейка 8. Итоговая таблица для отчёта
summary = (all_df.groupby(["split", "label"]).size().unstack(fill_value=0)
           .reindex(["train", "val", "test"]))
summary["Всего"] = summary.sum(axis=1)
summary["Доля собак"] = (summary["Dog"] / summary["Всего"]).round(3)
print(summary)
summary.to_csv(BASE_DIR / "split_summary.csv", encoding="utf-8-sig")

# проверка размеров изображений (по случайным 300 файлам)
sizes = []
for p in all_df.sample(300, random_state=SEED)["path"]:
    with Image.open(p) as im:
        sizes.append(im.size)
sizes = np.array(sizes)
print("Ширина: мин %d, макс %d | Высота: мин %d, макс %d"
      % (sizes[:, 0].min(), sizes[:, 0].max(), sizes[:, 1].min(), sizes[:, 1].max()))
print("Размеры разные, но на шаге 2 Keras сам приведёт всё к 180x180 и RGB")