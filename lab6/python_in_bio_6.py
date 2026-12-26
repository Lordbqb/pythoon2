# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 00:01:35 2026

@author: catko
"""
# %%
# === Тема: Работа с текстовыми файлами ===
### Задание 1
# Создаём файл и записываем два пункта
file1 = open('task1.txt', 'w', encoding='utf-8')
file1.write("1 пункт\n")
file1.write("2 пункт\n")
file1.close()

# %%
# Дозаписываем третью строку
file2 = open('task1.txt', 'a', encoding='utf-8')
file2.write("3 пункт\n")
file2.close()

# %%
# Читаем итоговое содержимое и закрываем файл
file3 = open('task1.txt', 'r', encoding='utf-8')
content = file3.read()
print("Итоговое содержимое файла:")
print(content)
file3.close()

# %%
### Задание 2
# Создаём файл и записываем 100 чисел
# режим 'w' создаёт файл или очищает существующий
with open('task2.txt', 'w', encoding='utf-8') as f:
    for num in range(50, 151):
        f.write(f"{num}\n")

# %%
# Читаем файл в список
# режим 'r' читает файл без изменений
with open('task2.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

numbers_list = [line.rstrip() for line in lines]

# %%
# Оставляем только числа, делящиеся на 3
filtered_list = [num for num in numbers_list if int(num) % 3 == 0]

print(f"Найдено чисел, делящихся на 3: {len(filtered_list)}")
print(", ".join(filtered_list[:5]) + " ...")

# %%
# Добавляем отфильтрованные числа в файл
# режим 'a' дозаписывает в конец файла
with open('task2.txt', 'a', encoding='utf-8') as f:
    f.write("\n--- отфильтрованные числа ---\n\n")
    for i in range(0, len(filtered_list), 3):
        f.write(" ".join(filtered_list[i:i+3]) + "\n")

# %%
### Задание 3
# === Тема: Библиотека NumPy ===
# Создаём массив 10x10
import numpy as np

arr = np.random.rand(10, 10)
print("Массив 10x10:")
print(arr)

# Минимальное и максимальное значения
print(f"Минимальное значение: {arr.min():.4f}")
print(f"Максимальное значение: {arr.max():.4f}")

# %%
### Задание 4
# Создаём массив из нулей
import numpy as np
arr = np.zeros((5, 5), dtype=int)

# Заменяем внутреннюю часть на единицы
# срез [1:-1, 1:-1] выбирает всё кроме первого и последнего
arr[1:-1, 1:-1] = 1

print("Массив с 0 на границе и 1 внутри:")
print(arr)

# %%
# === Тема: Библиотека Pandas ===
### Задание 5
# Загружаем датасет iris из sklearn
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()
iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
target_df = pd.DataFrame(data=iris.target, columns=['species'])
iris_df = pd.concat([iris_df, target_df], axis=1)

print(iris_df.info())
print(iris_df.describe())

# %%
### Задание 6, 7, 8
# Загружаем датафрейм cancer.csv из файловой системы
import pandas as pd

cancer_df = pd.read_csv('cancer.csv')
cancer_df

# Показываем часть датафрейма, где значения в столбце 'target' равны 1
cancer_target_1 = cancer_df[cancer_df['target'] == 1]
cancer_target_1

# Отображаем 20-ю строку датафрейма (индекс 19)
cancer_df.iloc[19]
cancer_df.iloc[[19]]

# %%
### Задание 9
# Способ 1: через iloc (позиционный доступ)
# Берём строки 0-99 (срез :100) и колонки с индексами 2 и 3 (срез 2:4)
cancer_df.iloc[:100, 2:4]

# Способ 2: через loc (доступ по именам колонок)
# Сначала узнаём имена 3-й и 4-й колонок
col_names = cancer_df.columns[2:4].tolist()
print(f"Имена колонок: {col_names}")

# Теперь используем loc с именами
cancer_df.loc[:99, col_names[0]:col_names[1]]

# %%
### Задание 10
# Показываем часть датафрейма: первые 100 пациентов с worst texture > 29
cancer_df.loc[:99][cancer_df.loc[:99, 'worst texture'] > 29]
# %%
### Задание 11
# Показываем статистики датафрейма
cancer_df.describe()
# %%
### Задание 12
# Удаляем дубликаты из датафрейма
print(f"Строк до удаления дубликатов: {len(cancer_df)}")

cancer_df = cancer_df.drop_duplicates()

print(f"Строк после удаления дубликатов: {len(cancer_df)}")