# -*- coding: utf-8 -*-
"""
Лабораторная работа №9

@author: Kokhanova E. A.
"""

# %%
# Импорт библиотек
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# %%
# Загрузка набора данных cancer
cancer = load_breast_cancer()
df = pd.DataFrame(
    np.c_[cancer.data, cancer.target],
    columns=np.append(cancer.feature_names, "target")
)

df["target"] = df["target"].astype(int)

x = df.drop("target", axis=1)
y = df["target"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=42
)

# %%
# Нейронная сеть MLPClassifier (небольшая сеть, max_iter=500 хватает для сходимости)
mlp = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(10,),
        max_iter=500,
        random_state=42
    )
)

mlp.fit(x_train, y_train)
y_pred_mlp = mlp.predict(x_test)
mlp_accuracy = accuracy_score(y_test, y_pred_mlp)

print("Точность MLPClassifier:", round(mlp_accuracy, 4))

# %%
# Кросс-валидация нейронной сети
mlp_scores = cross_val_score(mlp, x, y, cv=3, scoring="accuracy")

print("Результаты кросс-валидации:", np.round(mlp_scores, 4))
print("Средняя точность:", round(mlp_scores.mean(), 4))

# %%
# One-Hot Encoding для категориальных переменных df2
df2 = pd.DataFrame({
    "type": ["cat", "dog", "cat", "cat", "dog", "cat"],
    "Num": [1, 2, 3, 4, 5, 6],
    "colour": ["black", "white", "ginger", "black", "golden", "mixed"]
})

df2_encoded = pd.get_dummies(
    df2,
    columns=["type", "colour"],
    dtype=float
)

print("\nДанные после one-hot encoding:")
print(df2_encoded)

# %%
# Стандартизация исходных данных emp
emp = pd.DataFrame({
    "S.No": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Age": [20, 23, 25, 30, 33, 36, 22, 40, 52, 60, 44],
    "Salary": [30000, 40000, 50000, 6000, 70000, 55000, 20000, 80000, 90000, 250000, 45000]
})

emp_standardized = emp.copy()
standard_scaler = StandardScaler()
emp_standardized[["Age", "Salary"]] = standard_scaler.fit_transform(
    emp[["Age", "Salary"]]
)

print("\nСтандартизированные данные emp:")
print(emp_standardized)

# %%
# Нормализация исходных данных df3
# Важно: df3 здесь заново создаётся в исходном виде.
df3 = pd.DataFrame({
    "1": [1, 2, 3],
    "2": [1000, 2000, 3000]
})

minmax_scaler = MinMaxScaler()
df3_normalized = pd.DataFrame(
    minmax_scaler.fit_transform(df3),
    columns=df3.columns
)

print("\nНормализованные данные df3:")
print(df3_normalized)

# %%
# График сравнения: масштаб признаков до и после преобразования
# Форма распределения не меняется, меняется только масштаб (шкала оси).
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# emp: до стандартизации Salary на порядки больше Age
axes[0, 0].boxplot([emp["Age"], emp["Salary"]], tick_labels=["Age", "Salary"])
axes[0, 0].set_title("emp: до стандартизации")

# emp: после стандартизации оба признака в одном масштабе
axes[0, 1].boxplot(
    [emp_standardized["Age"], emp_standardized["Salary"]],
    tick_labels=["Age", "Salary"]
)
axes[0, 1].set_title("emp: после стандартизации")

# df3: до нормализации столбец "1" почти не виден рядом с "2"
axes[1, 0].plot(df3["1"], marker="o", label="столбец 1")
axes[1, 0].plot(df3["2"], marker="o", label="столбец 2")
axes[1, 0].set_title("df3: до нормализации")
axes[1, 0].legend()

# df3: после нормализации оба столбца в диапазоне [0, 1] и совпадают
axes[1, 1].plot(df3_normalized["1"], marker="o", label="столбец 1")
axes[1, 1].plot(df3_normalized["2"], marker="x", linestyle="--", label="столбец 2")
axes[1, 1].set_title("df3: после нормализации")
axes[1, 1].legend()

for ax in axes.flat:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Сравнение пяти моделей на тестовой выборке cancer
models = {
    "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "KNeighborsClassifier": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "LogisticRegression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    "MLPClassifier": mlp
}

results = {}

for name, model in models.items():
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    results[name] = accuracy_score(y_test, prediction)
    print(name, ":", round(results[name], 4))

# %%
# Выбор лучшей модели
best_model = max(results, key=results.get)
print("\nЛучшая модель:", best_model)
print("Максимальный accuracy_score:", round(results[best_model], 4))