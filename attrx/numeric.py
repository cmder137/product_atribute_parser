"""Контекстное извлечение числовых атрибутов: ОЗУ, накопитель, встроенная память,
ёмкость аккумулятора, диагональ экрана.

Почему отдельный модуль. «16 ГБ» без контекста — это и ОЗУ, и накопитель, и
встроенная память; правило «любые ГБ = встроенная память» системно теряло
обязательные поля ноутбука. Здесь атрибут выбирается по БЛИЖАЙШЕМУ к числу
ключевому слову, по паре «12/256 ГБ», по типу товара и по схеме категории:

    «ОЗУ 16 ГБ, SSD 512 ГБ»           -> 16 ГБ = ОЗУ, 512 ГБ = накопитель
    «16 ГБ ОЗУ SSD 512 ГБ»            -> то же (слово относится к ближайшему числу)
    «Galaxy A32 6/128Gb»              -> пара ОЗУ / встроенная память
    «iPhone 16 128 ГБ» (смартфон)     -> встроенная память (ОЗУ смартфона не бывает >= 64 ГБ)
    «слот microSD до 1 ТБ»            -> пропуск: расширяемая память — не характеристика
    «RTX 4060 8GB GDDR6»              -> пропуск: видеопамять

Канонический вид (единый для проекта, см. docs/schema_contract.md):
    память / накопитель  «256 ГБ», «1 ТБ»   (ТБ не переводим в ГБ: «1 ТБ» != «1024 ГБ» в карточках)
    аккумулятор          «5000 мАч»
    диагональ            «6.7"»              (для показа человеку: display_ru -> «6.7 дюйма»)

Уверенность — прозрачные эвристики; калибруется по weak-gold (tools/calibrate.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ATTR_RAM = "оперативная память"
ATTR_ROM = "встроенная память"
ATTR_SSD = "накопитель"
ATTR_BATTERY = "емкость аккумулятора"
ATTR_DIAG = "диагональ экрана"
MEMORY_ATTRS = (ATTR_RAM, ATTR_ROM, ATTR_SSD)
NUMERIC_ATTRS = (ATTR_RAM, ATTR_ROM, ATTR_SSD, ATTR_BATTERY, ATTR_DIAG)

CONF_KEYWORD = 0.92      # рядом с числом стоит слово-ярлык («ОЗУ», «SSD», «аккумулятор»)
CONF_PAIR = 0.88         # «12/256 ГБ»
CONF_UNIT = 0.86         # единица однозначно определяет атрибут (мАч, дюйм)
CONF_MAGNITUDE = 0.82    # определили по величине там, где другой вариант невозможен
CONF_SCHEMA = 0.82       # единственный атрибут памяти в схеме категории (флешка, карта памяти)
CONF_AMBIGUOUS = 0.70    # угадали, вариантов несколько -> ручная проверка


@dataclass(frozen=True)
class Hit:
    attribute: str
    value: str          # канонический вид
    span: str           # дословный фрагмент текста (evidence)
    confidence: float
    how: str            # keyword | pair | unit | magnitude | schema | ambiguous


def _num(s: str) -> float:
    return float(s.replace(" ", "").replace(" ", "").replace(",", "."))


def fmt_num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------
# Память / накопитель
# --------------------------------------------------------------------------
_MEM_UNIT = r"(?P<unit>гб|gb|gib|гбайт|гигабайт\w*|тб|tb|tib|тбайт|терабайт\w*)(?![a-zа-яё])"
_MEM_RE = re.compile(rf"(?<![\w.,])(?P<num>\d+(?:[.,]\d+)?)\s*{_MEM_UNIT}", re.I)
_PAIR_RE = re.compile(
    r"(?<![\w.,])(?P<a>\d{1,3})\s*(?:гб|gb)?\s*[/+]\s*(?P<b>\d{2,4}(?:[.,]\d+)?)\s*"
    r"(?P<unit>гб|gb|тб|tb)(?![a-zа-яё])", re.I)
_DELIM_RE = re.compile(r"[,;\n•|/]|\s[-–—]\s|\(|\)")

_KW = {
    ATTR_RAM: re.compile(r"озу|\bram\b|оператив\w*|ddr\d?x?|lpddr\d?x?", re.I),
    ATTR_SSD: re.compile(r"ssd|hdd|nvme|накопител\w*|твердотел\w*|жестк\w*\s+диск\w*|emmc|sata", re.I),
    ATTR_ROM: re.compile(r"встроенн\w*|внутренн\w*|\brom\b|\bпзу\b|storage|flash", re.I),
}
_SKIP_RE = re.compile(
    r"micro\s*sd|карт\w*\s+памят\w*|sd[- ]?карт\w*|слот\w*|облак\w*|cloud|icloud|google\s*one"
    r"|gddr\d?x?|vram|видеопамят\w*|видеокарт\w*|кэш\w*|cache", re.I)
_UPTO_RE = re.compile(r"(?:до|up\s*to|макс\w*|max)\.?\s*$", re.I)
_GPU_MODEL_RE = re.compile(r"(?:rtx|gtx|rx|arc|quadro)\s*\w?\d{3,4}\s*(?:ti|super|xt)?\s*$", re.I)

_RAM_SIZES = {1, 2, 3, 4, 6, 8, 10, 12, 16, 18, 20, 24, 32, 36, 48, 64, 96, 128}
_LAPTOP_RAM_SURE = {4, 6, 8, 12, 16, 18, 20, 24}


def _is_tb(unit: str) -> bool:
    return unit.lower().startswith(("т", "t"))


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    for m in _DELIM_RE.finditer(text, 0, start):
        left = m.end()
    m = _DELIM_RE.search(text, end)
    return left, (m.start() if m else len(text))


def _resolve_attr(attr: str, kind: str) -> str:
    if kind == "laptop" and attr == ATTR_ROM:
        return ATTR_SSD
    if kind == "smartphone" and attr == ATTR_SSD:
        return ATTR_ROM
    return attr


def _memory_hits(text: str, kind: str, schema: frozenset) -> list[Hit]:
    hits: list[Hit] = []
    covered: list[tuple[int, int]] = []

    # 1) пары «12/256 ГБ» (ОЗУ/ПЗУ или ОЗУ/SSD)
    for m in _PAIR_RE.finditer(text):
        ram = float(m.group("a"))
        rom_v = _num(m.group("b"))
        rom_gb = rom_v * (1000 if _is_tb(m.group("unit")) else 1)
        if int(ram) not in _RAM_SIZES or rom_gb < 16 or rom_gb <= ram:
            continue
        near = text[max(0, m.start() - 30):m.start()] + " " + text[m.end():m.end() + 30]
        if _SKIP_RE.search(near):
            continue
        second = ATTR_SSD if kind == "laptop" else ATTR_ROM
        unit2 = "ТБ" if _is_tb(m.group("unit")) else "ГБ"
        span = m.group(0)
        hits.append(Hit(ATTR_RAM, f"{fmt_num(ram)} ГБ", span, CONF_PAIR, "pair"))
        hits.append(Hit(second, f"{fmt_num(rom_v)} {unit2}", span, CONF_PAIR, "pair"))
        covered.append((m.start(), m.end()))

    # 2) одиночные «число + ГБ/ТБ»
    quants = [m for m in _MEM_RE.finditer(text) if not any(a <= m.start() < b for a, b in covered)]
    unlabeled: list[tuple[re.Match, float, bool]] = []
    for i, m in enumerate(quants):
        value = _num(m.group("num"))
        tb = _is_tb(m.group("unit"))
        gb = value * (1000 if tb else 1)
        if value <= 0 or gb > 64000:
            continue
        cl, cr = _clause_bounds(text, m.start(), m.end())
        left = max(cl, quants[i - 1].end()) if i > 0 and quants[i - 1].end() > cl else cl
        right = min(cr, quants[i + 1].start()) if i + 1 < len(quants) and quants[i + 1].start() < cr else cr
        before, after = text[left:m.start()], text[m.end():right]
        wide_before = text[max(0, m.start() - 30):m.start()]
        if (_SKIP_RE.search(wide_before) or _SKIP_RE.search(after[:30])
                or _UPTO_RE.search(before) or _GPU_MODEL_RE.search(before)):
            continue
        cands: list[tuple[int, int, str]] = []
        for attr, rx in _KW.items():
            b_all = list(rx.finditer(before))
            if b_all:
                cands.append((len(before) - b_all[-1].end(), 0, attr))
            a_first = rx.search(after)
            if a_first:
                cands.append((a_first.start(), 1, attr))
        cands = [c for c in cands if c[0] <= 25]
        val_txt = f"{fmt_num(value)} {'ТБ' if tb else 'ГБ'}"
        if cands:
            attr = _resolve_attr(min(cands)[2], kind)
            if attr == ATTR_RAM and (tb or value > 128):
                continue
            hits.append(Hit(attr, val_txt, m.group(0), CONF_KEYWORD, "keyword"))
        else:
            unlabeled.append((m, value, tb))

    # 3) без ярлыка: решаем по типу товара / схеме категории
    for m, value, tb in unlabeled:
        val_txt = f"{fmt_num(value)} {'ТБ' if tb else 'ГБ'}"
        span = m.group(0)
        if kind == "smartphone":
            if tb or value >= 64:
                hits.append(Hit(ATTR_ROM, val_txt, span, CONF_MAGNITUDE, "magnitude"))
            elif value == 32:
                hits.append(Hit(ATTR_ROM, val_txt, span, CONF_AMBIGUOUS, "ambiguous"))
            elif int(value) in _RAM_SIZES and value == int(value):
                hits.append(Hit(ATTR_RAM, val_txt, span, CONF_AMBIGUOUS, "ambiguous"))
        elif kind == "laptop":
            if tb or value >= 128:
                hits.append(Hit(ATTR_SSD, val_txt, span, CONF_MAGNITUDE, "magnitude"))
            elif int(value) in _LAPTOP_RAM_SURE and value == int(value):
                hits.append(Hit(ATTR_RAM, val_txt, span, CONF_MAGNITUDE, "magnitude"))
            elif int(value) in {32, 64}:
                hits.append(Hit(ATTR_RAM, val_txt, span, CONF_AMBIGUOUS, "ambiguous"))
        else:
            mem_in_schema = [a for a in MEMORY_ATTRS if a in schema]
            if len(unlabeled) == 1 and len(mem_in_schema) == 1:
                hits.append(Hit(mem_in_schema[0], val_txt, span, CONF_SCHEMA, "schema"))
            elif len(unlabeled) == 1:
                hits.append(Hit(ATTR_ROM, val_txt, span, CONF_AMBIGUOUS, "ambiguous"))
    return hits


# --------------------------------------------------------------------------
# Аккумулятор
# --------------------------------------------------------------------------
_BAT_RE = re.compile(
    r"(?<![\w.,])(?P<num>\d{1,3}(?:[  ]\d{3})+|\d{3,6})\s*"
    r"(?P<unit>[мm][аa]\s*[·.*\-]?\s*[чh]|мач)(?![a-zа-яё])", re.I)
_BAT_KW = re.compile(r"аккумулятор\w*|батаре\w*|[её]мкост\w*|capacity|battery|акб", re.I)


def _battery_hits(text: str, kind: str) -> list[Hit]:
    hits = []
    for m in _BAT_RE.finditer(text):
        v = _num(m.group("num"))
        if not 300 <= v <= 50000:
            continue
        near = _BAT_KW.search(text[max(0, m.start() - 40):m.start()])
        conf, how = (CONF_KEYWORD, "keyword") if near else (CONF_UNIT, "unit")
        hits.append(Hit(ATTR_BATTERY, f"{int(v)} мАч", m.group(0), conf, how))
    return hits


# --------------------------------------------------------------------------
# Диагональ
# --------------------------------------------------------------------------
_DIAG_UNIT_RE = re.compile(
    r"(?<![\w.,])(?P<num>\d{1,3}(?:[.,]\d{1,2})?)\s*-?\s*"
    r"(?P<unit>дюйм\w*|inch(?:es)?|[\"″”“]|'')", re.I)
_DIAG_KW_RE = re.compile(
    r"(?:диагонал\w*|экран\w*|дисплей\w*|display|screen)(?:\s*\([^)]{0,20}\))?\s*[:=\-–—]?\s*"
    r"(?P<num>\d{1,3}(?:[.,]\d{1,2})?)"
    r"(?![\d.,]*\s*(?:гб|gb|мп|mp|гц|hz|мач|mah|%|[xх×]\s*\d|ppi|нит|nit|мм|mm|см|cm|вт|w\b|кд))", re.I)
_DIAG_NEAR = re.compile(r"диагонал\w*|экран\w*|дисплей\w*|монитор\w*|display|screen", re.I)
_DIAG_RANGE = {"smartphone": (3.5, 8.5), "laptop": (10.0, 19.0)}


def _diag_ok(v: float, kind: str) -> bool:
    lo, hi = _DIAG_RANGE.get(kind, (1.0, 120.0))
    return lo <= v <= hi


def _diagonal_hits(text: str, kind: str) -> list[Hit]:
    hits, seen = [], set()
    for m in _DIAG_UNIT_RE.finditer(text):
        v = _num(m.group("num"))
        if not _diag_ok(v, kind):
            continue
        unit = m.group("unit").lower()
        if unit in ('"', "''", "″", "”", "“"):
            # кавычка после числа может быть закрывающей кавычкой названия — нужен контекст
            tail = text[m.end():m.end() + 2]
            if tail[:1].isalnum() and not tail[:1].isspace():
                continue
        near = _DIAG_NEAR.search(text[max(0, m.start() - 25):m.start()])
        conf = 0.90 if unit.startswith("дюйм") or unit.startswith("inch") else 0.88
        if near:
            conf = min(0.94, conf + 0.04)
        hits.append(Hit(ATTR_DIAG, f'{fmt_num(v)}"', m.group(0), conf, "unit"))
        seen.add(m.start("num"))
    for m in _DIAG_KW_RE.finditer(text):
        if m.start("num") in seen:
            continue
        v = _num(m.group("num"))
        if _diag_ok(v, kind):
            hits.append(Hit(ATTR_DIAG, f'{fmt_num(v)}"', m.group(0), 0.86, "keyword"))
    return hits


# --------------------------------------------------------------------------
# Публичный API
# --------------------------------------------------------------------------
def find_numeric(text: str, kind: str = "generic", schema=frozenset()) -> list[Hit]:
    """Все числовые атрибуты в тексте. kind: smartphone|laptop|generic; schema: атрибуты категории."""
    if not text:
        return []
    schema = frozenset(schema or ())
    return _memory_hits(text, kind, schema) + _battery_hits(text, kind) + _diagonal_hits(text, kind)


def canonicalize_raw(attr: str, raw, kind: str = "generic") -> str | None:
    """Канонический вид значения, пришедшего не из find_numeric (строки «Ключ: значение», LLM, gold).
    None — распарсить нельзя (вызывающий код понижает уверенность)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if attr in MEMORY_ATTRS:
        m = _MEM_RE.search(s)
        if m:
            return f"{fmt_num(_num(m.group('num')))} {'ТБ' if _is_tb(m.group('unit')) else 'ГБ'}"
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:мб|mb)(?![a-zа-яё])", s, re.I)
        if m:
            return f"{fmt_num(_num(m.group(1)))} МБ"
        if re.fullmatch(r"\d+(?:[.,]\d+)?", s):          # голое число: единица ГБ по умолчанию
            return f"{fmt_num(_num(s))} ГБ"
        return None
    if attr == ATTR_BATTERY:
        m = _BAT_RE.search(s)
        if m:
            return f"{int(_num(m.group('num')))} мАч"
        m = re.fullmatch(r"(\d{1,3}(?:[  ]\d{3})+|\d{2,6})", s)
        if m:
            return f"{int(_num(m.group(1)))} мАч"
        return None
    if attr == ATTR_DIAG:
        m = _DIAG_UNIT_RE.search(s)
        if m:
            return f'{fmt_num(_num(m.group("num")))}"'
        m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*(?:дюйм\w*|inch\w*|\"|″)?", s, re.I)
        if m:
            return f'{fmt_num(_num(m.group(1)))}"'
        return None
    return None


def display_ru(attr: str, canonical: str) -> str:
    """Для показа человеку: 6.7" -> «6.7 дюйма». Хранится и сравнивается канонический вид."""
    if attr == ATTR_DIAG and isinstance(canonical, str) and canonical.endswith('"'):
        num = canonical[:-1]
        try:
            v = float(num)
        except ValueError:
            return canonical
        if v != int(v):
            word = "дюйма"
        else:
            n = int(v)
            word = ("дюйм" if n % 10 == 1 and n % 100 != 11
                    else "дюйма" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "дюймов")
        return f"{num.replace('.', ',')} {word}"
    return canonical
