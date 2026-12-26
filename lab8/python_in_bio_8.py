# -*- coding: utf-8 -*-
"""
Лабораторная работа №8

@author: Kokhanova E. A.
"""

# %%
# Подключаем библиотеки
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score
)

import warnings

warnings.filterwarnings(
    'ignore',
    message=".*'C' was deprecated.*",
    category=FutureWarning,
    module='sklearn.linear_model._logistic'
)
# %%
# Ручное разделение данных на обучающую и тестовую части
# Разделение выполняется в исходном порядке, без перемешивания

data_f = [1, 0, 1, 2, 4, 6, 4, 2, 4, 6, 7, 8, 4, 3, 4, 6, 6, 3, 4, 8, 0]
data_t = [0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0]

split_index = int(len(data_f) * 0.7)

train_x = data_f[:split_index]
test_x = data_f[split_index:]
train_y = data_t[:split_index]
test_y = data_t[split_index:]

print('Обучающие признаки:', train_x)
print('Тестовые признаки:', test_x)
print('Обучающие ответы:', train_y)
print('Тестовые ответы:', test_y)

# %%
# Ручной расчёт accuracy
true_l = [1, 1, 0, 1, 1, 0]
pred_l = [1, 1, 0, 1, 0, 1]

correct = 0
for true_value, predicted_value in zip(true_l, pred_l):
    if true_value == predicted_value:
        correct += 1

accuracy_manual = correct / len(true_l)
print('Accuracy:', accuracy_manual)

# %%
# Ручной расчёт confusion matrix
true_l = [1, 1, 0, 1, 1, 0]
pred_l = [1, 1, 0, 1, 0, 1]

tn = 0
fp = 0
fn = 0
tp = 0

for true_value, predicted_value in zip(true_l, pred_l):
    if true_value == 0 and predicted_value == 0:
        tn += 1
    elif true_value == 0 and predicted_value == 1:
        fp += 1
    elif true_value == 1 and predicted_value == 0:
        fn += 1
    elif true_value == 1 and predicted_value == 1:
        tp += 1

manual_matrix = np.array([[tn, fp], [fn, tp]])
print('Confusion matrix:')
print(manual_matrix)

# %%
# Ручной расчёт Recall и Precision
true_values = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
predicted_values = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]

tp = 0
fp = 0
fn = 0

for true_value, predicted_value in zip(true_values, predicted_values):
    if true_value == 1 and predicted_value == 1:
        tp += 1
    elif true_value == 0 and predicted_value == 1:
        fp += 1
    elif true_value == 1 and predicted_value == 0:
        fn += 1

recall_manual = tp / (tp + fn)
precision_manual = tp / (tp + fp)

print('Recall:', recall_manual)
print('Precision:', precision_manual)

# %%
# Ручное дерево решений для небольшого примера
small_x = [[2, 6], [4, 1], [3, 1], [1, 1]]
small_y = [1, 1, 0, 0]

# Если хотя бы один признак больше 3, относим объект к классу 1
manual_predictions = []
for row in small_x:
    prediction = int(row[0] > 3 or row[1] > 3)
    manual_predictions.append(prediction)

print('Ручные предсказания:', manual_predictions)
print('Правильные ответы:', small_y)
print('Предсказания совпадают:', manual_predictions == small_y)

# %%
# Загружаем датафрейм, очищенный в лабораторной работе №7

df = pd.read_csv('cancer_clean_median.csv')

# Удаляем технические столбцы, если они присутствуют
columns_to_drop = ['target']
for column in ['id', 'Unnamed: 0']:
    if column in df.columns:
        columns_to_drop.append(column)

df = df.dropna(subset=['target']).copy()
X = df.drop(columns=columns_to_drop)
y = df['target']

print('Размер датафрейма:', df.shape)
print('Количество признаков:', X.shape[1])

# %%
# Общее разделение датасета для моделей
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# %%
# Дерево решений
model_tree = DecisionTreeClassifier(random_state=42)
model_tree.fit(X_train, y_train)

pred_tree = model_tree.predict(X_test)

print('Decision Tree')
print('Accuracy:', accuracy_score(y_test, pred_tree))
print('Confusion matrix:')
print(confusion_matrix(y_test, pred_tree))

# Проверяем влияние глубины дерева
for depth in [2, 3, 5, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    prediction = tree.predict(X_test)
    print('max_depth =', depth, 'Accuracy =', accuracy_score(y_test, prediction))

# %%
# Случайный лес
model_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model_forest.fit(X_train, y_train)

pred_forest = model_forest.predict(X_test)

print('Random Forest')
print('Accuracy:', accuracy_score(y_test, pred_forest))
print('Confusion matrix:')
print(confusion_matrix(y_test, pred_forest))

# Проверяем влияние количества деревьев
for trees in [10, 50, 100, 200]:
    forest = RandomForestClassifier(
        n_estimators=trees,
        random_state=42
    )
    forest.fit(X_train, y_train)
    prediction = forest.predict(X_test)
    print('n_estimators =', trees, 'Accuracy =', accuracy_score(y_test, prediction))

# %%
# Евклидово расстояние между объектами A, B и X
A = [2, 1, 2, 1, 2, 1, 2, 1, 10, 10]
B = [3, 2, 5, 2, 2, 5, 4, 5, 6, 1]
X_object = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

distance_A = np.sqrt(sum((a - x) ** 2 for a, x in zip(A, X_object)))
distance_B = np.sqrt(sum((b - x) ** 2 for b, x in zip(B, X_object)))

print('Расстояние от X до A:', distance_A)
print('Расстояние от X до B:', distance_B)

if distance_A < distance_B:
    print('Объект X ближе к A')
else:
    print('Объект X ближе к B')

# %%
# Подготовка данных для KNN и Logistic Regression
# Масштабирование выполняется только по обучающей выборке
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %%
# Метод k-ближайших соседей
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

pred_knn = knn.predict(X_test_scaled)

print('KNN')
print('Accuracy:', accuracy_score(y_test, pred_knn))
print('Confusion matrix:')
print(confusion_matrix(y_test, pred_knn))

# Подбираем оптимальное количество соседей
best_k = None
best_accuracy = 0

for k in [1, 3, 5, 7, 9, 11, 15]:
    current_knn = KNeighborsClassifier(n_neighbors=k)
    current_knn.fit(X_train_scaled, y_train)
    prediction = current_knn.predict(X_test_scaled)
    current_accuracy = accuracy_score(y_test, prediction)

    print('k =', k, 'Accuracy =', current_accuracy)

    if current_accuracy > best_accuracy:
        best_accuracy = current_accuracy
        best_k = k

print('Лучшее значение k:', best_k)
print('Лучшая Accuracy:', best_accuracy)

# %%
# Логистическая регрессия
logistic_model = LogisticRegression(
    C=1.0,
    random_state=42,
    max_iter=1000
)
logistic_model.fit(X_train_scaled, y_train)

pred_logistic = logistic_model.predict(X_test_scaled)

print('Logistic Regression')
print('Accuracy:', accuracy_score(y_test, pred_logistic))
print('Precision:', precision_score(y_test, pred_logistic))
print('Recall:', recall_score(y_test, pred_logistic))
print('Confusion matrix:')
print(confusion_matrix(y_test, pred_logistic))

# Подбираем параметр C от 0.05 до 5 с шагом 0.1
best_c = None
best_accuracy = 0

for c_value in np.round(np.arange(0.05, 5.01, 0.1), 2):
    current_model = LogisticRegression(
        C=c_value,
        random_state=42,
        max_iter=1000
    )
    current_model.fit(X_train_scaled, y_train)
    prediction = current_model.predict(X_test_scaled)
    current_accuracy = accuracy_score(y_test, prediction)

    if current_accuracy > best_accuracy:
        best_accuracy = current_accuracy
        best_c = c_value

print('Лучшее значение C:', best_c)
print('Лучшая Accuracy:', best_accuracy)

best_logistic_model = LogisticRegression(
    C=best_c,
    random_state=42,
    max_iter=1000
)
best_logistic_model.fit(X_train_scaled, y_train)
best_prediction = best_logistic_model.predict(X_test_scaled)

print('Результаты лучшей логистической регрессии')
print('Accuracy:', accuracy_score(y_test, best_prediction))
print('Precision:', precision_score(y_test, best_prediction))
print('Recall:', recall_score(y_test, best_prediction))
print('Confusion matrix:')
print(confusion_matrix(y_test, best_prediction))