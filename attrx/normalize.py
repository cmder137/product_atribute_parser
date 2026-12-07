"""Нормализация значений: ОДИН канонизатор для извлечения, эталона (build_gold),
оценки (eval) и LLM-ветки. Если предсказание и эталон прошли norm_value(), их
можно сравнивать напрямую.

    norm_value("диагональ экрана", "6,7 дюйма")     -> '6.7"'
    norm_value("встроенная память", "256 GB")       -> '256 ГБ'
    norm_value("емкость аккумулятора", "5 000 мА·ч") -> '5000 мАч'
    norm_value("цвет", "Чёрный")                    -> 'черный'
    norm_value("материал", "Хлопок")                -> 'хлопок'
    norm_value("вес", "1,50 kg")                    -> '1.5 кг'
"""
from __future__ import annotations

import re

from .colors import canonical_color
from .config import norm_attr_name  # noqa: F401  (единственная реализация — в config; здесь реэкспорт)
from .numeric import ATTR_DIAG, MEMORY_ATTRS, NUMERIC_ATTRS, canonicalize_raw, fmt_num
from .textclean import is_null

_NON_ALNUM = re.compile(r"[^a-zа-я0-9]+")
_WS = re.compile(r"\s+")

# атрибуты, значения которых пишем строчными (словарные, не имена собственные)
# идентификаторы: «15s», «11 Pro», «3M» — не число с единицей, оставляем как написано
IDENTITY_ATTRS = {"бренд", "модель", "серия", "линейка", "процессор", "модель процессора", "видеокарта",
                  "модель видеокарты", "чипсет", "артикул", "артикул производителя", "код производителя",
                  "партномер"}
LOWER_ATTRS = {"цвет", "материал", "страна", "назначение", "тип", "пол", "стиль", "форма", "рисунок",
               "узор", "сезон", "тип застежки", "применение", "особенности"}

# канон единиц для «прочих» числовых значений (вес, объём, мощность, размеры...)
UNIT_CANON = {
    "гб": "ГБ", "gb": "ГБ", "гбайт": "ГБ", "тб": "ТБ", "tb": "ТБ", "мб": "МБ", "mb": "МБ",
    "мач": "мАч", "mah": "мАч", "ма·ч": "мАч", "ма*ч": "мАч", "ма ч": "мАч",
    "вт": "Вт", "w": "Вт", "ватт": "Вт", "квт": "кВт", "kw": "кВт",
    '"': '"', "″": '"', "дюйм": '"', "дюйма": '"', "дюймов": '"', "inch": '"', "in": '"',
    "см": "см", "cm": "см", "мм": "мм", "mm": "мм", "м": "м", "m": "м",
    "кг": "кг", "kg": "кг", "г": "г", "гр": "г", "g": "г", "gr": "г",
    "л": "л", "l": "л", "литр": "л", "литра": "л", "литров": "л", "мл": "мл", "ml": "мл",
    "гц": "Гц", "hz": "Гц", "ггц": "ГГц", "ghz": "ГГц", "мгц": "МГц", "mhz": "МГц",
    "мп": "Мп", "mp": "Мп", "мес": "мес", "мес.": "мес", "месяц": "мес", "месяца": "мес", "месяцев": "мес",
    "шт": "шт", "шт.": "шт", "%": "%", "в": "В", "v": "В",
    "а": "А", "a": "А", "дб": "дБ", "db": "дБ", "об/мин": "об/мин", "rpm": "об/мин",
}
_NUM_UNIT = re.compile(r"^\s*(-?\d{1,3}(?:[  ]\d{3})+|-?\d+(?:[.,]\d+)?)\s*([^\d\s][^\d]{0,14}?)?\s*$")


def fold(s) -> str:
    """Свёртка для сравнения: lower, ё->е, только буквы и цифры."""
    if is_null(s):
        return ""
    return _NON_ALNUM.sub("", str(s).lower().replace("ё", "е"))


def _num(s: str) -> float:
    return float(s.replace(" ", "").replace(" ", "").replace(",", "."))


def split_num_unit(value) -> tuple[float | None, str]:
    """'1,5 кг' -> (1.5, 'кг'); '6.7"' -> (6.7, '"'); 'черный' -> (None, '')."""
    if is_null(value):
        return None, ""
    m = _NUM_UNIT.match(str(value).strip())
    if not m:
        return None, ""
    try:
        num = _num(m.group(1))
    except ValueError:
        return None, ""
    raw_unit = (m.group(2) or "").strip().lower().replace("ё", "е").rstrip(".")
    raw_unit = _WS.sub(" ", raw_unit)
    return num, UNIT_CANON.get(raw_unit, raw_unit)


def numeric_part(value) -> float | None:
    return split_num_unit(value)[0]


def unit_of(value) -> str | None:
    num, unit = split_num_unit(value)
    return unit or None if num is not None else None


def norm_value(attribute, value) -> str:
    """Канонический вид значения атрибута. Пустая строка — значения нет."""
    if is_null(value):
        return ""
    attr = norm_attr_name(attribute)
    v = _WS.sub(" ", str(value)).strip().strip(";,").strip()
    if not v or v.lower() in ("nan", "none", "null", "-", "—", "нет данных"):
        return ""
    if attr in NUMERIC_ATTRS:
        c = canonicalize_raw(attr, v, "generic")
        return c if c else v
    if attr == "цвет":
        c = canonical_color(v)
        return c if c else v.lower().replace("ё", "е")
    if attr in IDENTITY_ATTRS:
        return v
    num, unit = split_num_unit(v)
    if num is not None and unit:
        return f"{fmt_num(num)} {unit}" if unit != '"' else f'{fmt_num(num)}"'
    if num is not None and not unit:
        return fmt_num(num)
    if attr in LOWER_ATTRS:
        return v.lower().replace("ё", "е")
    return v


_TB = {"ТБ": 1000.0, "ГБ": 1.0, "МБ": 0.001}


def _to_gb(num: float, unit: str) -> float | None:
    return num * _TB[unit] if unit in _TB else None


def values_match(pred_value, gold_values, attr: str = "") -> bool:
    """Совпадает ли предсказание хотя бы с одним эталонным значением.

    * обе стороны приводятся norm_value(attr, ·);
    * числа: равны и единицы совместимы (одна сторона без единицы — доверяем числу;
      для памяти ГБ/ТБ сравниваем в гигабайтах, 1 ТБ = 1000 или 1024 ГБ);
    * строки: совпадение свёрток (регистр, ё, пунктуация не важны).
    Fuzzy-сравнение для строк добавляет eval.py (но не для чисел).
    """
    if is_null(pred_value):
        return False
    if isinstance(gold_values, (str, bytes)) or not hasattr(gold_values, "__iter__"):
        gold_values = [gold_values]
    p = norm_value(attr, pred_value)
    p_fold = fold(p)
    p_num, p_unit = split_num_unit(p)
    for g_raw in gold_values:
        g = norm_value(attr, g_raw)
        if not g:
            continue
        if p_fold and p_fold == fold(g):
            return True
        g_num, g_unit = split_num_unit(g)
        if p_num is None or g_num is None:
            continue
        if attr in MEMORY_ATTRS or (p_unit in _TB and g_unit in _TB):
            a, b = _to_gb(p_num, p_unit or "ГБ"), _to_gb(g_num, g_unit or "ГБ")
            if a is not None and b is not None and (abs(a - b) < 1e-6 or abs(a * 1.024 - b) < 1e-6
                                                   or abs(b * 1.024 - a) < 1e-6):
                return True
            continue
        if abs(p_num - g_num) < 1e-6 and (not p_unit or not g_unit or p_unit == g_unit
                                          or attr == ATTR_DIAG):
            return True
    return False
