# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 16:13:38 2026

@author: catko
"""
# Часть B. Восстановление аминокислотной последовательности по префиксным массам.
from aa_masses import RESIDUE_MASS, RESIDUE_NAME, mass_to_codes

TOL = 0.01                                       # допуск δ, Да
DEMO_INPUT = "0 57.02146 128.05857 215.09060"    # пример из задания


# ---------------------------------------------------------------- разбор входа

def parse_input(raw):
    """
    Превратить строку вида "0 57.02146 128.05857 215.09060"
    в список float [0.0, 57.02146, 128.05857, 215.09060].

    Проверки:
      - строка непустая;
      - все токены — числа;
      - минимум 2 массы (s_0 и хотя бы один остаток);
      - s_0 == 0 (в модели s_0 — масса пустого префикса);
      - массы строго возрастают.
    """
    parts = raw.split()
    if not parts:
        raise ValueError("пустая строка")
    try:
        masses = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"среди токенов есть не число: {parts}")

    if len(masses) < 2:
        raise ValueError(
            f"нужно как минимум 2 массы (s_0 и хотя бы один остаток), "
            f"получено {len(masses)}"
        )

    if masses[0] != 0:
        raise ValueError(f"s_0 должно быть 0, получено {masses[0]}")

    for i in range(1, len(masses)):
        if masses[i] <= masses[i - 1]:
            raise ValueError(
                f"массы должны строго возрастать: "
                f"s_{i} = {masses[i]} <= s_{i - 1} = {masses[i - 1]}"
            )
    return masses


# ------------------------------------------------------ поиск ближайшего остатка

def nearest_residue(mass):
    """
    Ближайший по массе остаток. Возвращает (code, |m - mass|).
    Нужен только для сообщения об ошибке, когда ни один остаток
    не попал в допуск.
    """
    best_code = None
    best_dist = None
    for code, m in RESIDUE_MASS.items():
        dist = abs(m - mass)
        if best_dist is None or dist < best_dist:
            best_code = code
            best_dist = dist
    return best_code, best_dist


# ---------------------------------------------------------------- восстановление

def restore(masses, tol=TOL):
    """
    По списку префиксных масс [s_0, s_1, ..., s_n] вернуть список
    кодов-кандидатов для каждой позиции:
        [['G'], ['A'], ['S']]          — всё однозначно;
        [['G'], ['I', 'L'], ['S']]     — на второй позиции неоднозначность I/L.

    При первой же разности, для которой не нашлось ни одного остатка
    в пределах tol, выбрасывает ValueError с позицией, значением d_i,
    ближайшим остатком и расстоянием до него.
    """
    # Разности d_i = s_i - s_{i-1}, i = 1..n
    d = []
    for i in range(1, len(masses)):
        d.append(masses[i] - masses[i - 1])

    codes_per_pos = []
    for i, di in enumerate(d, start=1):
        codes = mass_to_codes(di, tol=tol)
        if not codes:
            best_code, best_dist = nearest_residue(di)
            raise ValueError(
                f"позиция {i}: d_{i} = {di:.5f} не соответствует ни одному "
                f"остатку в пределах {tol} Да; ближайший — {best_code} "
                f"({RESIDUE_NAME[best_code]}), отличается на {best_dist:.5f} Да"
            )
        codes_per_pos.append(codes)
    return codes_per_pos


def all_variants(codes_per_pos):
    """
    Все конкретные последовательности. Однозначные позиции дают
    один вариант, неоднозначность I/L — два и т.д.
    """
    variants = [""]
    for codes in codes_per_pos:
        variants = [prefix + code for prefix in variants for code in codes]
    return variants


# ------------------------------------------------------------------- демонстрация

def run_demo():
    """Пример из задания: 0 57.02146 128.05857 215.09060 -> GAS."""
    print("=== Демонстрация: пример из задания ===")
    print("Вход:", DEMO_INPUT)
    masses = parse_input(DEMO_INPUT)
    codes_per_pos = restore(masses)
    variants = all_variants(codes_per_pos)
    print("Восстановлено:", ", ".join(variants))


# -------------------------------------------------------------------------- тесты

def run_tests():
    """Проверки: нормальный вход, ошибка разности, I/L, два вида плохого входа."""
    print("=== Тесты ===")

    # 1. Неизвестная разность: заменили 128.05857 на 128.5
    #    d_2 = 128.5 - 57.02146 = 71.47854; ближайший остаток A = 71.03711
    try:
        restore(parse_input("0 57.02146 128.5 215.09060"))
        raise AssertionError("ожидалась ошибка восстановления, её не было")
    except ValueError as e:
        print(f"  [OK] неизвестная разность -> {e}")

    # 2. Неоднозначность I/L: 57.02146 (G) + 113.08406 (I или L) = 170.10552
    variants = all_variants(restore(parse_input("0 57.02146 170.10552")))
    if sorted(variants) != ["GI", "GL"]:
        raise AssertionError(f"ожидалось ['GI', 'GL'], получено {variants}")
    print(f"  [OK] неоднозначность I/L -> {', '.join(variants)}")

    # 3. Неотсортированный ввод
    try:
        parse_input("0 128.05857 57.02146")
        raise AssertionError("ожидалась ошибка входа, её не было")
    except ValueError as e:
        print(f"  [OK] неотсортированный ввод -> {e}")

    # 4. Всего одна масса
    try:
        parse_input("0")
        raise AssertionError("ожидалась ошибка входа, её не было")
    except ValueError as e:
        print(f"  [OK] одна масса -> {e}")


# ------------------------------------------------------------------------ запуск

if __name__ == "__main__":
    run_tests()
    print()
    run_demo()