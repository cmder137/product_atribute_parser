"""Проверки значений: опора в тексте (evidence), справочник допустимых значений, статус.

Пороги и статусы — только из attrx.config (decide_status). Старые статусы
«accepted/review» и импорт несуществующего THRESHOLD удалены.

Формат справочника resources/dictionary.json (строит build_gold.py):
    {"бренд": ["Samsung", "Apple", ...], "цвет": ["черный", ...], ...}
В памяти: {attr: {свёрнутое_значение: каноническое_написание}}.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .config import decide_status, norm_attr_name
from .normalize import fold
from .textclean import is_null

log = logging.getLogger(__name__)

_WS = re.compile(r"\s+")


def fold_ws(s) -> str:
    """Мягкая свёртка с сохранением границ слов (для проверки фрагмента в тексте)."""
    if is_null(s):
        return ""
    return _WS.sub(" ", str(s).lower().replace("ё", "е")).strip()


def load_dictionary(path) -> dict | None:
    """None, если файла нет или он битый (вызывающий код решает, что делать)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.error("Справочник %s не прочитан: %s", p, e)
        return None
    out: dict = {}
    for attr, values in raw.items():
        table: dict[str, str] = {}
        for v in values if isinstance(values, list) else []:
            f = fold(v)
            if f and f not in table:
                table[f] = str(v)
        if table:
            out[norm_attr_name(attr)] = table
    return out


def has_dictionary_for(dictionary, attr: str) -> bool:
    return bool(dictionary) and attr in dictionary


def dictionary_lookup(dictionary, attr: str, value) -> str | None:
    """Каноническое написание из справочника или None (нет справочника / значения)."""
    if not dictionary or attr not in dictionary:
        return None
    return dictionary[attr].get(fold(value))


def value_in_text(value, text) -> bool:
    """Значение буквально присутствует в тексте (после свёртки регистра/ё/пунктуации)."""
    fv = fold(value)
    return bool(fv) and fv in fold(text)


def span_in_text(span, text) -> bool:
    """Evidence-фрагмент действительно взят из текста карточки."""
    fs = fold_ws(span)
    return len(fold(fs)) >= 2 and fs in fold_ws(text)


def find_span(candidate, text) -> str | None:
    """Найти candidate в тексте без учёта регистра/ё/пробелов и вернуть ДОСЛОВНЫЙ фрагмент текста.
    None — опоры нет (значение выдумано)."""
    if is_null(candidate) or is_null(text):
        return None
    cand = str(candidate).strip()
    if len(fold(cand)) < 2:
        return None
    t = str(text)
    low = t.lower().replace("ё", "е")
    parts = [re.escape(p) for p in fold_ws(cand).split(" ") if p]
    if not parts:
        return None
    m = re.search(r"\s*".join(parts), low)
    if not m:
        return None
    if len(low) == len(t):                 # lower() не изменил длину -> индексы совпадают
        return t[m.start():m.end()]
    return cand if value_in_text(cand, t) else None


def decide(confidence: float, has_span: bool) -> tuple[str, str]:
    """Совместимость со старым именем: статус и причина по правилам config."""
    return decide_status(float(confidence or 0.0), bool(has_span))
