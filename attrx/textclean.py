"""Очистка текста карточки перед извлечением.

Важно для правил: <br>/<li>/<p> превращаются в переносы строк (иначе блок
«• Ключ: значение» склеивается в одну строку), HTML-сущности раскрываются,
None/NaN/"nan" становятся пустой строкой (раньше «nan» мог стать брендом).
Длины подстрок не важны: source_span всегда берётся из ОЧИЩЕННОГО текста,
и проверка опоры (validate.span_in_text) идёт по нему же.
"""
from __future__ import annotations

import html
import re

_BLOCK_TAG = re.compile(r"<\s*(br|/p|p|/li|li|/div|div|/tr|tr|h\d|/h\d)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")
_SPACES = re.compile(r"[ \t   ]+")
_MANY_NL = re.compile(r"\n{3,}")
_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "−": "-"})
_NULLS = {"nan", "none", "null", "<na>", "nat"}


def is_null(x) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and x != x:
        return True
    return str(x).strip().lower() in _NULLS


def clean(x) -> str:
    """Текст карточки -> чистая строка с сохранёнными переносами строк."""
    if is_null(x):
        return ""
    s = str(x)
    if "<" in s and ">" in s:
        s = _BLOCK_TAG.sub("\n", s)
        s = _TAG.sub(" ", s)
    if "&" in s:
        s = html.unescape(html.unescape(s))          # двойное экранирование встречается в выгрузках
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _ZERO_WIDTH.sub("", s).translate(_DASHES)
    s = _SPACES.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = _MANY_NL.sub("\n\n", s)
    return s.strip()


def card_text(title, description, seller_text: str = "") -> str:
    """Полный текст карточки, по которому проверяется опора (evidence)."""
    return "\n".join(p for p in (clean(title), clean(description), seller_text or "") if p)
