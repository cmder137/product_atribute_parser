"""Извлечение цвета: ё-безопасный поиск, составные цвета, контекст «Цвет:», отрицание.

Что исправлено относительно «последний цвет из текста по словарю без ё»:
  * «чёрный», «ЧЁРНЫЙ», «Чёрная» находятся (ё/е равнозначны; длины строк не меняются,
    поэтому source_span — точная подстрока текста);
  * «серо-голубой», «темно-синий» — один составной цвет, а не два разных;
  * «Цвет: белый» важнее случайного цвета в описании;
  * «не чёрный» не считается цветом;
  * два разных цвета в названии -> не угадываем, уверенность ниже порога auto;
  * английские названия (Black, Pink, royal green) переводятся в русский канон.

Канон: строчная форма мужского рода без ё («черный»). Синонимы («алый» -> «красный»)
берутся из attrx.config.COLOR_SYNONYMS. Если в справочнике категории (dictionary.json)
нет точной формы, но есть базовый цвет — extract подменяет на базовый (color_family).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HARD = r"(?:ый|ая|ое|ые|ой|ого|ую|ом|ым|ых|ому)"
_SOFT = r"(?:ий|яя|ее|ие|его|юю|им|их)"

# основа (без ё) -> (лемма, класс окончаний)
_STEMS = {
    "черн": ("черный", _HARD), "бел": ("белый", _HARD), "красн": ("красный", _HARD),
    "зелен": ("зеленый", _HARD), "желт": ("желтый", _HARD), "сер": ("серый", _HARD),
    "розов": ("розовый", _HARD), "фиолетов": ("фиолетовый", _HARD), "оранжев": ("оранжевый", _HARD),
    "коричнев": ("коричневый", _HARD), "бежев": ("бежевый", _HARD), "бирюзов": ("бирюзовый", _HARD),
    "золот": ("золотой", _HARD), "золотист": ("золотистый", _HARD), "серебрист": ("серебристый", _HARD),
    "серебрян": ("серебряный", _HARD), "голуб": ("голубой", _HARD), "лилов": ("лиловый", _HARD),
    "сиренев": ("сиреневый", _HARD), "графитов": ("графитовый", _HARD), "бордов": ("бордовый", _HARD),
    "салатов": ("салатовый", _HARD), "мятн": ("мятный", _HARD), "малинов": ("малиновый", _HARD),
    "песочн": ("песочный", _HARD), "кремов": ("кремовый", _HARD), "изумрудн": ("изумрудный", _HARD),
    "оливков": ("оливковый", _HARD), "кораллов": ("коралловый", _HARD), "персиков": ("персиковый", _HARD),
    "бронзов": ("бронзовый", _HARD), "медн": ("медный", _HARD), "прозрачн": ("прозрачный", _HARD),
    "разноцветн": ("разноцветный", _HARD), "хаки": ("хаки", r""), "син": ("синий", _SOFT),
    "алый": ("алый", r""), "ал": ("алый", r"(?:ая|ое|ые|ого|ую)"),
}
# базовое семейство для оттенков (используется, если точной формы нет в справочнике категории)
COLOR_FAMILY = {
    "алый": "красный", "бордовый": "красный", "малиновый": "красный", "коралловый": "красный",
    "изумрудный": "зеленый", "салатовый": "зеленый", "мятный": "зеленый", "оливковый": "зеленый",
    "хаки": "зеленый", "графитовый": "серый", "серебряный": "серебристый", "лиловый": "фиолетовый",
    "сиреневый": "фиолетовый", "песочный": "бежевый", "кремовый": "бежевый", "персиковый": "оранжевый",
    "бронзовый": "коричневый", "медный": "коричневый", "золотистый": "золотой",
}
_EN = {
    "black": "черный", "white": "белый", "red": "красный", "blue": "синий", "green": "зеленый",
    "yellow": "желтый", "gray": "серый", "grey": "серый", "silver": "серебристый", "gold": "золотой",
    "pink": "розовый", "purple": "фиолетовый", "violet": "фиолетовый", "orange": "оранжевый",
    "brown": "коричневый", "beige": "бежевый", "graphite": "графитовый", "turquoise": "бирюзовый",
    "navy": "синий", "cyan": "голубой", "lilac": "сиреневый", "mint": "мятный", "burgundy": "бордовый",
    "khaki": "хаки", "lavender": "сиреневый", "coral": "коралловый",
}
_COMPOUND = {
    r"rose\s*gold|розов\w+\s+золот\w+": "розовое золото",
    r"space\s*gr[ae]y|сер\w*\s+космос": "серый",
    r"light\s*blue|sky\s*blue": "голубой",
    r"dark\s*blue": "синий",
}
_MODS = r"(?:темно|т[её]мно|светло|ярко|бледно|черно|ч[её]рно|бело|серо|сине|красно|зелено|желто|ж[её]лто" \
        r"|розово|голубо|коричнево|бежево|фиолетово|оранжево|золотисто|серебристо|сизо|иссиня)"

_B_L = r"(?<![а-яёa-z])"
_B_R = r"(?![а-яёa-z])"
_NEG_RE = re.compile(r"(?:\bне|\bnot|\bno)\s*$", re.I)
_KEY_RE = re.compile(r"(?:цвет\w*|colou?r)\s*(?:\([^)]{0,20}\))?\s*[:=\-–—]\s*", re.I)
_COLOR_WORD_AFTER = re.compile(r"\s+(?:цвета|цвет|оттенка|colou?r)(?![а-яёa-z])", re.I)


def fold(s: str) -> str:
    return str(s).lower().replace("ё", "е")


def _yo(pattern: str) -> str:
    return pattern.replace("е", "[её]")


_cache: dict = {}


def _tables():
    if "rx" in _cache:
        return _cache
    try:
        from .config import COLOR_SYNONYMS
        syn = {fold(k): fold(v) for k, v in dict(COLOR_SYNONYMS).items() if k and v}
    except Exception:
        syn = {}
    word = sorted([_yo(stem) + rest for stem, (_, rest) in _STEMS.items()]
                  + [re.escape(k) for k in _EN] + [_yo(re.escape(k)) for k in syn if len(k) >= 3],
                  key=len, reverse=True)
    word_rx = "(?:" + "|".join(word) + ")"
    _cache["word"] = re.compile(_B_L + word_rx + _B_R, re.I)
    _cache["mod"] = re.compile(_B_L + "(?P<mod>" + _MODS + r")[-\s]?(?P<w>" + word_rx + ")" + _B_R, re.I)
    _cache["comp"] = {re.compile(_B_L + "(?:" + p + ")" + _B_R, re.I): v for p, v in _COMPOUND.items()}
    _cache["syn"] = syn
    _cache["rx"] = True
    return _cache


def _lemma(word: str) -> str | None:
    t = _tables()
    f = fold(word).strip()
    if f in t["syn"]:
        return t["syn"][f]
    if f in _EN:
        return _EN[f]
    best = None
    for stem, (lemma, rest) in _STEMS.items():
        if f.startswith(stem) and re.fullmatch(stem + rest, f) and (best is None or len(stem) > len(best[0])):
            best = (stem, lemma)
    return best[1] if best else None


_MOD_CANON = {"темно": "темно", "тёмно": "темно", "светло": "светло", "ярко": "ярко", "бледно": "бледно",
              "черно": "черно", "чёрно": "черно", "бело": "бело", "серо": "серо", "сине": "сине",
              "красно": "красно", "зелено": "зелено", "желто": "желто", "жёлто": "желто", "розово": "розово",
              "голубо": "голубо", "коричнево": "коричнево", "бежево": "бежево", "фиолетово": "фиолетово",
              "оранжево": "оранжево", "золотисто": "золотисто", "серебристо": "серебристо", "сизо": "сизо",
              "иссиня": "иссиня"}


def canonical_color(surface) -> str | None:
    """«Чёрная» -> «черный», «Тёмно-синий» -> «темно-синий», «BLACK» -> «черный», иначе None."""
    if surface is None:
        return None
    s = str(surface).strip()
    if not s:
        return None
    t = _tables()
    for rx, val in t["comp"].items():
        if rx.fullmatch(s):
            return val
    m = t["mod"].fullmatch(s)
    if m:
        base = _lemma(m.group("w"))
        mod = _MOD_CANON.get(fold(m.group("mod")), fold(m.group("mod")))
        return f"{mod}-{base}" if base else None
    return _lemma(s) if t["word"].fullmatch(s) else None


def color_family(canon: str) -> str:
    """Базовый цвет для оттенка/составного: «темно-синий» -> «синий», «алый» -> «красный»."""
    c = fold(canon or "")
    if "-" in c:
        c = c.split("-")[-1]
    return COLOR_FAMILY.get(c, c)


@dataclass(frozen=True)
class ColorHit:
    value: str
    span: str
    confidence: float
    how: str          # keyword | title | title_ambiguous | description


def find_colors(text: str) -> list[tuple[str, int, int]]:
    """Все не отрицаемые упоминания цвета: (канон, start, end), по порядку."""
    if not text:
        return []
    t = _tables()
    out: list[tuple[str, int, int]] = []
    taken: list[tuple[int, int]] = []

    def free(a, b):
        return not any(x < b and a < y for x, y in taken)

    for rx, val in t["comp"].items():
        for m in rx.finditer(text):
            if free(m.start(), m.end()):
                out.append((val, m.start(), m.end()))
                taken.append((m.start(), m.end()))
    for m in t["mod"].finditer(text):
        if not free(m.start(), m.end()):
            continue
        canon = canonical_color(m.group(0))
        if canon:
            out.append((canon, m.start(), m.end()))
            taken.append((m.start(), m.end()))
    for m in t["word"].finditer(text):
        if not free(m.start(), m.end()):
            continue
        if _NEG_RE.search(text[max(0, m.start() - 6):m.start()]):
            continue
        canon = _lemma(m.group(0))
        if canon:
            out.append((canon, m.start(), m.end()))
    return sorted(out, key=lambda x: x[1])


def color_candidates(text: str, field: str) -> list[ColorHit]:
    """Кандидаты цвета из одного поля (title | description)."""
    hits: list[ColorHit] = []
    if not text:
        return hits
    allc = find_colors(text)
    used: set[int] = set()
    for km in _KEY_RE.finditer(text):               # «Цвет: белый»
        for canon, s, e in allc:
            if km.end() <= s <= km.end() + 40:
                hits.append(ColorHit(canon, text[km.start():e], 0.92, "keyword"))
                used.add(s)
                break
    rest = []
    for canon, s, e in allc:
        if s in used:
            continue
        if _COLOR_WORD_AFTER.match(text, e):        # «корпус белого цвета» — явное указание цвета
            hits.append(ColorHit(canon, text[s:_COLOR_WORD_AFTER.match(text, e).end()], 0.88, "keyword"))
            used.add(s)
            continue
        rest.append((canon, s, e))
    if not rest:
        return hits
    distinct = {color_family(c[0]) for c in rest}
    canon, s, e = rest[0]
    if field == "title":
        if len(distinct) == 1:
            hits.append(ColorHit(canon, text[s:e], 0.85, "title"))
        else:
            hits.append(ColorHit(canon, text[s:e], 0.62, "title_ambiguous"))
    elif len(distinct) == 1:
        hits.append(ColorHit(canon, text[s:e], 0.65, "description"))
    return hits
