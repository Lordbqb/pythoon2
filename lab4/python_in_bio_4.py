# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 16:31:38 2026

@author: catko
"""
# %%
### Форматы записи последовательностей ###
seq1= 'ATAGCGACTACCCCTGGCAACCGCGAAGCTCTGCGGTCCCGCGGTCGGGCTACGGGTTTGAGCAAAGCTCCTCTCTTCCCTTCACTTCCCTCCGGACTGGTTTCTTCTTCCTTCCCCCTTCCCCCAACTTCCCTCCACCCCTTCCA'

def write_fasta(filename, sequence, seq_id, description = []):
    with open(filename, "w", encoding="utf-8") as f:
        header = ">" + seq_id
        if description:
            header += " " + description
        f.write(header + "\n")
        f.write(sequence + "\n")

write_fasta("test.fasta", seq1, "seq1")

#вариант с переносами:

def write_fasta1(filename, sequence, seq_id, description = [], width=60):
    with open(filename, "w", encoding="utf-8") as f:
        header = ">" + seq_id
        if description:
            header += " " + description
            
        f.write(header + "\n")

        for i in range(0, len(sequence), width):
            f.write(sequence[i:i+width] + "\n") 

write_fasta1("test.fasta", seq1, "seq1")

#вариант для нескольких последовательностей:
#кортежи формата 
#     [("seq1", "first demo", "ATGC..."),
#     ("seq2", "second demo", "GGCC..."), ...]

def write_records_fasta(records, filename, width=60):
    """
    records  -- список кортежей (seq_id, description, sequence)
    filename -- имя файла (строка)
    width    -- сколько символов в строке последовательности (по умолчанию 60)
    """
    if not records:
        raise ValueError("Список records пуст — нечего записывать")

    with open(filename, "w", encoding="utf-8") as f:
        for seq_id, description, sequence in records:
            # чистить последовательность
            seq = str(sequence).strip().replace(" ", "").replace("\n", "")

            # заголовок
            header = ">" + seq_id
            if description:
                header += " " + description
            f.write(header + "\n")

            # сама последовательность с переносами
            for i in range(0, len(seq), width):
                f.write(seq[i:i + width] + "\n")

write_records_fasta(
    [("seq1_practice4", "synthetic DNA for exercise", seq1)],
    "seq1.fasta"
)

print(open("seq1.fasta", encoding="utf-8").read())
# %%
# вывод содержимого файла "homologene.fa"
from Bio import SeqIO

for record in SeqIO.parse("homologene.fa", "fasta"):
    print("Название:", record.description)
    print("Длина:", len(record.seq))
    print("Начало последовательности:", str(record.seq[:60]), "...")
    print("-" * 70)

# %%
# характеристика последованностей из "homologene.fa"
from Bio.SeqUtils import gc_fraction, molecular_weight

def find_start_codons(seq, start="ATG"):
    """
    Возвращает список позиций (1-based), где в последовательности seq
    начинается подстрока start (по умолчанию "ATG").
    """
    seq = str(seq).upper()
    positions = []

    for i in range(len(seq)):            # пробегаем по каждому индексу
        if seq[i:i+len(start)] == start: # берём кусок длиной len(start) начиная с i
            positions.append(i + 1)

    return positions

records_homologene = list(SeqIO.parse("homologene.fa", "fasta"))
print(f"Всего записей: {len(records_homologene)}")
print("=" * 70)

for rec in records_homologene:
    name = rec.description
    seq = rec.seq
    seq_str = str(seq).upper()

    count_a = seq_str.count("A")
    count_t = seq_str.count("T")
    count_g = seq_str.count("G")
    count_c = seq_str.count("C")

    print(f"Название: {name}")
    print(f"Длина: {len(seq)} п.н.")
    print(f"GC-состав: {gc_fraction(seq) * 100:.2f}%")
    print(f"Молекулярная масса: {molecular_weight(seq, seq_type='DNA'):.2f} Da")
    print(f"Нуклеотидный состав: A={count_a}, T={count_t}, G={count_g}, C={count_c}")
    print(f"Позиции ATG: {find_start_codons(seq_str)}")
    print("-" * 70)

# %%
### Phylogenetic Tree ###
from Bio import Align

with open("homologene.fa", encoding="utf-8") as handle:
    alignment = next(Align.parse(handle, "fasta"))

print(f"Число последовательностей: {len(alignment)}")
print(f"Длина выравнивания: {alignment.length}")
print(f"Имена: {[rec.description for rec in alignment.sequences]}")

with open("homologene.phy", "w", encoding="utf-8") as out_handle:
    Align.write(alignment, out_handle, "phylip")
# %%
# считаем дистанцию
from Bio.Align import MultipleSeqAlignment
from Bio.Phylo.TreeConstruction import DistanceCalculator

# Приводим новый Alignment к MultipleSeqAlignment (его ждёт DistanceCalculator)
msa = MultipleSeqAlignment(alignment.sequences)

# 'identity' — доля различающихся сайтов (стандартная модель для ДНК)
calculator = DistanceCalculator('identity')

# Матрица попарных дистанций (нижнетреугольная)
distance_matrix = calculator.get_distance(msa)

print("Матрица попарных дистанций (identity):")
print(distance_matrix)
# %%
# строим дерево
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
from Bio import Phylo
import matplotlib.pyplot as plt

constructor = DistanceTreeConstructor()

# --- Метод 1: Neighbor-Joining (NJ) ---
# Строит дерево, учитывая разные скорости эволюции
tree_nj = constructor.nj(distance_matrix)

# --- Метод 2: UPGMA (Закомментирован для сравнения) ---
# UPGMA строит ультраметрическое дерево с неверной топологией, 
# так как предполагает одинаковую скорость мутаций у всех организмов.
# tree_upgma = constructor.upgma(distance_matrix)

# Дальше код отрисовки (используем дерево NJ)
Phylo.draw_ascii(tree_nj)

fig, ax = plt.subplots(figsize=(10, 6))
Phylo.draw(tree_nj, axes=ax)
plt.show()
# %%
"""
ВЫВОД:
При построении филогенетического дерева методом UPGMA топология не соответствовала 
биологическому родству организмов из-за допущения о постоянной скорости эволюции. 
Применение метода Neighbor-Joining (NJ) позволило получить биологически адекватную топологию. 
На дереве четко выделяется клада млекопитающих, внутри которой приматы (Homo и Cebus) 
образуют сестринскую группу. Рептилия (Trionyx) является сестринской группой по отношению 
к млекопитающим, а беспозвоночные (Drosophila и Halicephalobus) занимают базальное положение. 
Разная длина ветвей (например, длинная ветвь у Babyrousa) отражает разную скорость 
накопления мутаций, что корректно обрабатывается алгоритмом NJ.
"""