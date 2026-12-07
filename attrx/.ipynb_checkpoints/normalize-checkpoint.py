"""Нормализация имён атрибутов и значений + сравнение значений."""
import re

from .config import ATTR_SYNONYMS, COLOR_SYNONYMS, LOWER_ATTRS

_WS = re.compile(r"\s+")
_NUM_UNIT = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*[^\W\d_]{0,12}\.?$")


def fold(s):
    """Нижний регистр, ё -> е, одиночные пробелы."""
    return _WS.sub(" ", str(s).lower().replace("ё", "е")).strip()


def norm_attr_name(name):
    key = fold(name)
    if key.endswith("_search"):
        key = key[: -len("_search")].strip()
    return ATTR_SYNONYMS.get(key, key)


def norm_value(attr, value):
    v = _WS.sub(" ", str(value)).strip().strip(".;,")
    low = fold(v)
    if attr == "цвет":
        return COLOR_SYNONYMS.get(low, low)
    if attr in LOWER_ATTRS:
        return low
    return v


def numeric_part(value):
    """'6,7 дюйма' -> 6.7; для нечисловых значений None."""
    m = _NUM_UNIT.match(str(value).strip())
    return float(m.group(1).replace(",", ".")) if m else None


def values_match(pred, gold_values, attr):
    """Совпадает ли предсказание с любым из эталонных значений.
    Числа сравниваются без единиц измерения: '90 мм' == '90'."""
    p = norm_value(attr, pred)
    pn = numeric_part(p)
    for g in gold_values:
        gn_val = norm_value(attr, g)
        if fold(p) == fold(gn_val):
            return True
        gn = numeric_part(gn_val)
        if pn is not None and gn is not None and abs(pn - gn) < 1e-9:
            return True
    return False
