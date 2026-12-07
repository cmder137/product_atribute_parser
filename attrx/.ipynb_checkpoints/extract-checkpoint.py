"""Извлечение атрибутов из одной карточки (правила и словари)."""
import re

from .config import MAX_VALUE_LEN, COLOR_SYNONYMS
from .normalize import norm_attr_name, norm_value
from .textclean import clean
from .validate import decide

LINE_RE = re.compile(r"^\s*[•\-\*·]\s*([^:\n]{2,60}):\s*(.+)$", re.M)
COLOR_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, COLOR_SYNONYMS), key=len, reverse=True)) + r")\b",
    re.I,
)


def extract_card(sku_id, title, description, use_block=True, dictionary=None):
    """Список словарей-предсказаний для одной карточки."""
    title_c, desc_c = clean(title), clean(description)
    full_text = title_c + "\n" + desc_c
    rows, seen = [], set()

    def add(attr, raw, conf, source, method):
        norm = norm_value(attr, raw)
        if not norm or attr in seen:
            return
        seen.add(attr)
        status, reason = decide(attr, norm, raw.strip(), conf, full_text, dictionary)
        rows.append({
            "sku_id": sku_id, "attribute": attr, "raw_value": raw.strip(),
            "normalized_value": norm, "confidence": conf, "source_text": source,
            "method": method, "status": status, "reason": reason,
        })

    if use_block:  # блок «Характеристики» — самый надёжный источник
        for m in LINE_RE.finditer(desc_c):
            name, val = m.group(1), m.group(2)
            if len(val) > MAX_VALUE_LEN:
                continue
            add(norm_attr_name(name), val, 0.95, m.group(0).strip(), "spec_block")

    if "цвет" not in seen:  # цвет из названия по словарю — слабее
        m = COLOR_WORD_RE.search(title_c)
        if m:
            add("цвет", m.group(1), 0.7, title_c, "title_dict")
    return rows
