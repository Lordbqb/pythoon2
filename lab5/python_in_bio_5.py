# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 18:50:39 2026

@author: catko
"""
# %%
### Получаем идентификатор (id) протеина###
from Bio import SeqIO
from Bio.Blast import NCBIWWW

filename = '1.fasta'
NCBIWWW.email = "lordofthelordship@gmail.com" 

# Читаем FASTA-файла с помощью SeqIO
try:
    record = SeqIO.read(filename, "fasta")
    sequence_data = str(record.seq)
    
    print(f"Идентификатор записи: {record.id}")
    print(f"Длина последовательности: {len(sequence_data)} аминокислот")
    print(f"Начало последовательности: {sequence_data[:60]}")
    
except Exception as e:
    print(f"Ошибка при чтении файла {filename}: {e}")
    print("Убедитесь, что файл существует и имеет корректный формат FASTA")
    sequence_data = None

# NCBIWWW.qblast() через код не отработал корректно
# Поэтому id протеина получен вручную:
# "Chain B, TRANSDUCIN (BETA SUBUNIT) [Bos taurus]", Accession = 1A0R_B

protein_id = "1A0R_B"                 # идентификатор протеина из BLAST
pdb_id = protein_id.split("_")[0].lower()   # '1a0r' — id для скачивания cif-файла
print("ID протеина:", protein_id)
print("PDB id:", pdb_id)
# %%
# blast.xml и blast.txt были скачаны вручную
# Читаем XML файл, который скачали вручную
with open('blast.xml', 'r', encoding='utf-8') as xml_file:
    blast_xml = xml_file.read()

# Читаем TXT файл
with open('blast.txt', 'r', encoding='utf-8') as txt_file:
    blast_txt = txt_file.read()

print("XML файл прочитан, длина:", len(blast_xml))
print("TXT файл прочитан, длина:", len(blast_txt))
# %%
# cif получилось скачать через код
from Bio.PDB import PDBList

pdb_id = "1a0r"

pdbl = PDBList()
# Скачиваем CIF файл в текущую директорию
pdbl.retrieve_pdb_file(pdb_id, file_format="mmCif", pdir=".")

print(f"Файл {pdb_id}.cif скачан")
# %%
# Получаем структуру белка
from Bio.PDB import MMCIFParser

# Создаём парсер
parser = MMCIFParser()

# Парсим CIF-файл и получаем структуру
structure = parser.get_structure('transducin', '1a0r.cif')

print("Структура загружена:", structure)
print("ID структуры:", structure.id)
print("Модели:", [model.id for model in structure])
# %%
# Теперь последовательность
from Bio.PDB import CaPPBuilder

# Создаём билдер
ca_builder = CaPPBuilder()

# Строим пептиды по атомам Cα
peptides = ca_builder.build_peptides(structure)

print(f"Найдено пептидов: {len(peptides)}")
for i, pep in enumerate(peptides):
    print(f"Пептид {i+1}: длина = {len(pep)} аминокислот")
# %%
# Применяем метод get_sequence()
first_peptide = peptides[0]
sequence = first_peptide.get_sequence()

print("Последовательность первого пептида:")
print(sequence)
print(f"Длина: {len(sequence)} аминокислот")
# %%
# Используем ProteinAnalysis
from Bio.SeqUtils.ProtParam import ProteinAnalysis
X = ProteinAnalysis(str(sequence))

mw = X.molecular_weight()
print(f"Молекулярный вес: {mw:.2f} Да")

count = X.count_amino_acids()
print(f"Количество аминокислот: {count}")

pi = X.isoelectric_point()
print(f"Изоэлектрическая точка (pI): {pi:.2f}")

charge = X.charge_at_pH(8)
print(f"Заряд при pH=8: {charge:.2f}")

aromaticity = X.aromaticity()
print(f"Ароматичность: {aromaticity:.4f}")
# %%
# 3D-модель (пришлось использовать другую библиотеку)
import plotly.graph_objects as go
import numpy as np

# Извлекаем координаты Cα из структуры
coords = []
for model in structure:
    for chain in model:
        for residue in chain:
            if residue.id[0] == ' ' and residue.has_id('CA'):
                coords.append(residue['CA'].coord)

coords = np.array(coords)

# Рисуем интерактивную 3D-модель
fig = go.Figure(data=[go.Scatter3d(
    x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
    mode='markers+lines',
    marker=dict(size=3, color=coords[:, 2], colorscale='Viridis'),
    line=dict(width=2)
)])
fig.update_layout(title='3D структура 1A0R (Cα атомы)')
fig.write_html("protein_3d.html")
print("Файл сохранён: protein_3d.html")