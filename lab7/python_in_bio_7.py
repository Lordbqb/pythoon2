# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 2026

@author: Kokhanova E. A.
"""

# %%
# === Тема: Data Preparation и Data Cleaning ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

import warnings
warnings.filterwarnings("ignore")

# %%
### Импорт данных
# Загружаем датафрейм cancer.csv из файловой системы

df = pd.read_csv("cancer.csv")
df

# %%
### Обзор данных
# Первые строки датафрейма
print(df.head())

# Основная информация о датафрейме
df.info()

# Основные статистики
print(df.describe())

# Количество пропущенных значений
print(df.isna().sum())

# %%
### Визуализация пропущенных значений
msno.bar(df)
plt.show()

msno.matrix(df)
plt.show()

# %%
### Пропущенные значения в столбце target
missing_target = df["target"].isna().sum()
percent_missing = df["target"].isna().mean() * 100

print("Пропущенных значений в target:", missing_target)
print(f"Процент пропущенных значений: {percent_missing:.2f}%")

# Удаляем строки, в которых отсутствует target
df_clean = df.dropna(subset=["target"]).copy()

df_clean

# %%
### Процент удалённых данных
print("Размер исходного датафрейма:", df.shape)
print("Размер очищенного датафрейма:", df_clean.shape)
print("Удалено строк:", len(df) - len(df_clean))
print(f"Удалено данных: {(len(df) - len(df_clean)) / len(df) * 100:.2f}%")

# %%
### Новая матрица пропусков
msno.matrix(df_clean)
plt.show()

# %%
### Бокс-плоты для каждого числового столбца
numeric_columns = df_clean.select_dtypes(include=np.number).columns

for column in numeric_columns:
    data = df_clean[column][df_clean[column].notna()]

    plt.figure(figsize=(7, 7))
    plt.boxplot(data)
    plt.title("Бокс-плот " + column)
    plt.ylabel(column)
    plt.show()

# %%
### Обработка выбросов в mean radius
print(df_clean["mean radius"].describe())

# Считаем среднее значение без больших выбросов
scale_mean = df_clean["mean radius"][df_clean["mean radius"] < 40].mean()
print("Среднее значение без выбросов:", scale_mean)

# Заменяем выбросы средним значением
df_clean.loc[df_clean["mean radius"] > 40, "mean radius"] = scale_mean

data = df_clean["mean radius"][df_clean["mean radius"].notna()]
plt.figure(figsize=(7, 7))
plt.boxplot(data)
plt.title("mean radius после обработки")
plt.show()

# %%
### Обработка выбросов в texture error

print(df_clean["texture error"].describe())

# Находим межквартильный размах
q_25 = df_clean["texture error"].quantile(0.25)
q_75 = df_clean["texture error"].quantile(0.75)
iqr = q_75 - q_25

lower_limit = q_25 - 1.5 * iqr
upper_limit = q_75 + 1.5 * iqr

# Находим моду
texture_mode = df_clean["texture error"].mode()[0]

# Заменяем выбросы и пропуски на моду
condition = (
    (df_clean["texture error"] < lower_limit) |
    (df_clean["texture error"] > upper_limit) |
    (df_clean["texture error"].isna())
)

df_clean.loc[condition, "texture error"] = texture_mode

# Убираем оставшиеся пропуски
data = df_clean["texture error"].dropna()

print("Количество значений для графика:", len(data))

plt.figure(figsize=(7, 7))
plt.boxplot(data)
plt.title("texture error после обработки")
plt.ylabel("texture error")
plt.show()

# %%
### Базовая статистика после очистки
print(df_clean.describe())
print(df_clean.select_dtypes(include=np.number).corr())
print(df_clean["target"].value_counts())

# %%
### Заполнение пропущенных значений
# В каждой числовой колонке заменяем пропуски на среднее значение
for column in df_clean.select_dtypes(include=np.number).columns:
    if column != "target":
        df_clean[column] = df_clean[column].fillna(df_clean[column].mean())

print("Пропуски после заполнения:")
print(df_clean.isna().sum())

msno.matrix(df_clean)
plt.show()

# %%
### Сохранение очищенного датафрейма
# Файл сохраняется в текущую папку
df_clean.to_csv("cancer_clean.csv", index=False)
print("Файл cancer_clean.csv сохранён")

# %%
### Очистка по медиане и межквартильному диапазону
# Используем датафрейм, очищенный в предыдущих заданиях
df_median = df_clean.copy()

for column in df_median.select_dtypes(include=np.number).columns:
    # target и id не являются обычными признаками
    if column == "target" or column.lower() == "id":
        continue

    median = df_median[column].median()
    q_25 = df_median[column].quantile(0.25)
    q_75 = df_median[column].quantile(0.75)
    iqr = q_75 - q_25

    # Если значение отличается от медианы более чем на 1.75 IQR,
    # заменяем его на медиану
    condition = (
        (df_median[column] < median - 1.75 * iqr) |
        (df_median[column] > median + 1.75 * iqr) |
        (df_median[column].isna())
    )
    df_median.loc[condition, column] = median

# %%
### Бокс-плоты после очистки по медиане
for column in df_median.select_dtypes(include=np.number).columns:
    if column == "target" or column.lower() == "id":
        continue

    plt.figure(figsize=(7, 7))
    plt.boxplot(df_median[column].dropna())
    plt.title("Бокс-плот после очистки: " + column)
    plt.ylabel(column)
    plt.show()

# %%
### Проверка данных на нормальность
# Проверяем симметрию распределения с помощью коэффициента skew
for column in df_median.select_dtypes(include=np.number).columns:
    if column == "target" or column.lower() == "id":
        continue
    print(column, "skew =", round(df_median[column].skew(), 3))

# %%
### Сохранение итогового датафрейма
df_median.to_csv("cancer_clean_median.csv", index=False)
print("Файл cancer_clean_median.csv сохранён")

# %%
# === Визуализация данных ===

# Зависимость mean radius от mean concavity
plt.scatter(
    df_clean["mean radius"],
    df_clean["mean concavity"],
    c=df_clean["target"]
)
plt.title("Зависимость mean radius от mean concavity")
plt.xlabel("mean radius")
plt.ylabel("mean concavity")
plt.show()

# %%
# Зависимость mean radius от mean area
plt.scatter(
    df_clean["mean radius"],
    df_clean["mean area"],
    c=df_clean["target"]
)
plt.title("Зависимость mean radius от mean area")
plt.xlabel("mean radius")
plt.ylabel("mean area")
plt.show()

# %%
### Корреляционная матрица
correlation_data = df_clean.select_dtypes(include=np.number).corr()
print(correlation_data)

# %%
### Pairplot для первых десяти признаков
featureMeans = list(df_clean.select_dtypes(include=np.number).columns[1:11])
correlationData = df_clean[featureMeans].corr()

sns.pairplot(
    df_clean[featureMeans],
    diag_kind="kde",
    height=2
)
plt.show()

# %%
### Heatmap корреляций
plt.figure(figsize=(10, 10))
sns.heatmap(
    df_clean[featureMeans].corr(),
    annot=True,
    square=True,
    cmap="coolwarm"
)
plt.show()

# %%
### Распределение признаков по значениям target
bins = 6
plt.figure(figsize=(15, 15))

plt.subplot(3, 1, 1)
sns.histplot(
    df_clean[df_clean["target"] == 1]["mean radius"],
    bins=bins,
    color="green",
    label=1,
    alpha=0.5
)
sns.histplot(
    df_clean[df_clean["target"] == 0]["mean radius"],
    bins=bins,
    color="red",
    label=0,
    alpha=0.5
)
plt.legend(loc="upper right")
plt.title("Распределение mean radius")

plt.subplot(3, 1, 2)
sns.histplot(
    df_clean[df_clean["target"] == 1]["mean texture"],
    bins=bins,
    color="green",
    label=1,
    alpha=0.5
)
sns.histplot(
    df_clean[df_clean["target"] == 0]["mean texture"],
    bins=bins,
    color="red",
    label=0,
    alpha=0.5
)
plt.legend(loc="upper right")
plt.title("Распределение mean texture")

plt.subplot(3, 1, 3)
sns.histplot(
    df_clean[df_clean["target"] == 1]["mean perimeter"],
    bins=bins,
    color="green",
    label=1,
    alpha=0.5
)
sns.histplot(
    df_clean[df_clean["target"] == 0]["mean perimeter"],
    bins=bins,
    color="red",
    label=0,
    alpha=0.5
)
plt.legend(loc="upper right")
plt.title("Распределение mean perimeter")

plt.tight_layout()
plt.show()