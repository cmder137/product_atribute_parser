"""Правила извлечения: строки «Ключ: значение», атрибуты продавца, бренд, модель, процессор.

Каждая функция возвращает и значение, и ДОСЛОВНЫЙ фрагмент текста (span), на который
оно опирается. Без span значение не может получить статус auto (config.decide_status).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import JUNK_ATTRS, MAX_VALUE_LEN, norm_attr_name
from .reference import BRAND_SOFT, brand_key

# --------------------------------------------------------------------------
# «• Ключ: значение» (блок характеристик в описании = атрибуты продавца)
# --------------------------------------------------------------------------
_BULLETS = "•\\-\\*·–—▪●◦►✓✔"
_SPEC_LINE = re.compile(
    rf"^\s*(?P<bullet>[{_BULLETS}]\s*)?(?P<key>[^:=\n]{{2,60}}?)\s*[:=]\s*(?P<val>[^\n]+?)\s*$", re.M)
_BULLET_DASH = re.compile(rf"^\s*[{_BULLETS}]\s*(?P<key>[^\n:=]{{2,40}}?)\s+[—–]\s+(?P<val>[^\n]+?)\s*$", re.M)
_KEY_BAD = re.compile(r"https?|www\.|[.!?]\s|\d{2,}:\d{2}")
_SPEC_HEAD = re.compile(r"^\s*(?:основные |технические |общие )?характеристики\s*:?\s*$", re.I)


@dataclass(frozen=True)
class SpecLine:
    key: str            # как в тексте
    attr: str           # канон
    value: str
    span: str           # строка целиком (без переносов)
    bullet: bool


def parse_spec_lines(text: str) -> list[SpecLine]:
    """Строки вида «• Ключ: значение», «Ключ = значение», «• Ключ — значение»."""
    out: list[SpecLine] = []
    if not text:
        return out
    seen = set()
    for rx in (_SPEC_LINE, _BULLET_DASH):
        for m in rx.finditer(text):
            key = m.group("key").strip(" \t-•*·")
            val = m.group("val").strip().strip(";,.").strip()
            if not key or not val or _KEY_BAD.search(key) or len(key.split()) > 7:
                continue
            if not re.search(r"[A-Za-zА-Яа-яЁё]", key):
                continue
            attr = norm_attr_name(key)
            if not attr or attr in JUNK_ATTRS:
                continue
            span = m.group(0).strip()
            if (attr, span) in seen:
                continue
            seen.add((attr, span))
            bullet = bool(m.groupdict().get("bullet")) or rx is _BULLET_DASH
            out.append(SpecLine(key, attr, val, span, bullet))
    return out


def strip_spec_block(text: str) -> str:
    """«Трудный режим»: убрать из описания блок характеристик (заголовок и строки
    «• Ключ: значение»), оставив свободный текст. Блок почти дословно дублирует
    эталон, поэтому без него видно, что пайплайн умеет на свободном тексте."""
    if not text:
        return ""
    out = []
    for line in text.split("\n"):
        if _SPEC_HEAD.match(line):
            continue
        if _SPEC_LINE.match(line) or _BULLET_DASH.match(line):
            continue
        out.append(line)
    return "\n".join(out).strip()


# --------------------------------------------------------------------------
# Атрибуты продавца (отдельное поле, если оно есть во входе)
# --------------------------------------------------------------------------
def parse_seller_attributes(obj) -> list[tuple[str, str]]:
    """dict | JSON | список пар | строки «ключ: значение» / «ключ=значение» через ; или перевод строки."""
    if obj is None or (isinstance(obj, float) and obj != obj):
        return []
    if isinstance(obj, dict):
        return [(str(k), str(v)) for k, v in obj.items() if v is not None and str(v).strip()]
    if isinstance(obj, (list, tuple)):
        out = []
        for it in obj:
            if isinstance(it, dict):
                k = it.get("name") or it.get("attr") or it.get("key") or it.get("@name")
                v = it.get("value") if "value" in it else it.get("#text")
                if k is not None and v is not None:
                    out.append((str(k), str(v)))
            elif isinstance(it, (list, tuple)) and len(it) == 2:
                out.append((str(it[0]), str(it[1])))
        return out
    s = str(obj).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return []
    if s[0] in "{[":
        try:
            return parse_seller_attributes(json.loads(s))
        except ValueError:
            pass
    out = []
    for part in re.split(r"[;\n]+", s):
        m = re.match(r"\s*([^:=]{1,60}?)\s*[:=]\s*(.+?)\s*$", part)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


# --------------------------------------------------------------------------
# Бренд и модель из названия
# --------------------------------------------------------------------------
_TOKEN = re.compile(r"[0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё&'’+.\-/]*")
_COMPAT_BEFORE = re.compile(r"(?:\bдля|\bfor|\bк|\bпод|\bсовместим\w*|\bcompatible\s+with)\s*$", re.I)
_LATIN = re.compile(r"[A-Za-z]")
_CYR = re.compile(r"[А-Яа-яЁё]")


@dataclass(frozen=True)
class BrandHit:
    value: str
    span: str
    confidence: float
    end: int            # позиция конца бренда в названии (для модели)


def find_brand(title: str, lexicon: dict) -> BrandHit | None:
    """Самое левое вхождение бренда из лексикона (n-граммы до 3 слов, приоритет длинным).
    Не берём бренд после «для/for/под» (это совместимость, а не производитель) и
    кириллические слова с маленькой буквы (нарицательные)."""
    if not title or not lexicon:
        return None
    toks = [m for m in _TOKEN.finditer(title)]
    compat_end = -1     # конец последнего бренда «для X»: «для Xiaomi Redmi» — Redmi тоже совместимость
    for i in range(len(toks)):
        for n in (3, 2, 1):
            if i + n > len(toks):
                continue
            a, b = toks[i].start(), toks[i + n - 1].end()
            surface = title[a:b].rstrip(".-/")
            key = brand_key(surface)
            hit = lexicon.get(key)
            if not hit:
                continue
            canon, count = hit
            if _COMPAT_BEFORE.search(title[max(0, a - 25):a]) or \
                    (compat_end >= 0 and not title[compat_end:a].strip()):
                compat_end = a + len(surface)
                break
            has_lat = bool(_LATIN.search(surface))
            if not has_lat:
                if not surface[:1].isupper() or i == 0:
                    continue        # первое слово названия — обычно тип товара
            if len(key) == 2 and surface != canon:
                continue            # LG/HP только точным регистром
            if key in BRAND_SOFT:
                conf = 0.70
            elif has_lat:
                conf = 0.90 if count >= 3 else 0.80
            else:
                conf = 0.84 if count >= 5 else 0.72
            return BrandHit(canon, surface, conf, a + len(surface))
    return None


_MODEL_STOP = {
    "kit", "wi-fi", "wifi", "lte", "cellular", "cell", "sim", "esim", "dual", "nfc", "intel", "amd", "core",
    "ryzen", "celeron", "pentium", "snapdragon", "mediatek", "helio", "dimensity", "exynos", "geforce", "rtx",
    "gtx", "radeon", "windows", "win", "dos", "linux", "android", "ios", "global", "eu", "ru", "rus", "ростест",
    "новый", "new", "черный", "белый", "for", "with", "and", "edition",
}
_UNITISH = re.compile(r"^\d+(?:[.,]\d+)?(?:gb|гб|tb|тб|mah|мач|w|вт|mm|мм|cm|см|kg|кг|g|г|l|л|ml|мл|hz|гц|mp|мп|\"|″)$", re.I)
_MEM_PAIR = re.compile(r"^\d{1,3}(?:gb|гб)?[/+]\d{2,4}(?:gb|гб|tb|тб)?$", re.I)
_UNIT_WORD = re.compile(r"^(?:gb|гб|tb|тб|mah|мач|дюйм\w*|inch\w*)$", re.I)


def find_model(title: str, brand: BrandHit | None, lexicon: dict | None = None,
               color_words=None) -> tuple[str, str, float] | None:
    """Модель = токены сразу после бренда до первого «стоп-признака»: кириллица, цвет,
    объём памяти/единицы, скобка/запятая, маркеры процессора/ОС. Не больше 5 токенов."""
    if not title or brand is None:
        return None
    rest_start = brand.end
    tail = title[rest_start:]
    got: list[re.Match] = []
    for m in _TOKEN.finditer(tail):
        gap = tail[(got[-1].end() if got else 0):m.start()]
        if got and re.search(r"[,;(|]", gap):
            break
        if not got and re.search(r"[,;(|]", gap):
            break
        tok = m.group(0).rstrip(".-/")
        low = tok.lower()
        is_spec = bool(_UNITISH.match(low) or _MEM_PAIR.match(low))
        after = tail[m.end():m.end() + 10]
        nxt = re.sub(r"[^\wа-яё]", "", after.strip().split(" ")[0].lower()) if after.strip() else ""
        # число в конце названия («Spark 20», «Aspire 3») — часть модели; единица после числа — спецификация
        if re.fullmatch(r"\d+(?:[.,]\d+)?", tok) and (_UNIT_WORD.match(nxt) or (after[:1] and after[:1] in '"″')):
            is_spec = True
        if is_spec:
            if got:
                break
            continue                        # «Silicon Power 32GB Touch 810»: пропускаем объём до модели
        base = re.split(r"[+/]", low)[0]
        if _CYR.search(tok) or low in _MODEL_STOP or base in _MODEL_STOP or (color_words and color_words(tok)):
            break
        if lexicon and brand_key(tok) in lexicon and len(tok) > 2 and got:
            break
        got.append(m)
        if len(got) >= 5:
            break
    if not got:
        return None
    a, b = got[0].start(), got[-1].end()
    surface = tail[a:b].rstrip(".-/")
    has_digit = any(ch.isdigit() for ch in surface)
    conf = 0.82 if has_digit else 0.72
    if lexicon and any(brand_key(t.group(0)) in lexicon for t in got if len(t.group(0)) > 2):
        conf = 0.62                         # внутри «модели» другой бренд: чехол «для iPhone»
    return surface, surface, conf


_CPU_RE = re.compile(
    r"(?P<cpu>(?:Intel\s+)?Core\s+Ultra\s+[579]\s*\d{3}[A-Z]{0,2}"
    r"|(?:Intel\s+)?Core\s+i[3579](?:[- ]\d{4,5}[A-Z]{0,3})?"
    r"|(?:Intel\s+)?(?:Celeron|Pentium(?:\s+(?:Silver|Gold))?)\s+[A-Z]?\d{3,5}[A-Z]{0,2}"
    r"|(?:Intel\s+)?N\d{2,3}\b"
    r"|(?:AMD\s+)?Ryzen\s+(?:AI\s+)?[3579](?:\s+PRO)?(?:\s+\d{3,4}[A-Z]{0,3})?"
    r"|(?:AMD\s+)?Athlon\s+\w+\s*\d{0,4}[A-Z]{0,2}"
    r"|Apple\s+M[1-5](?:\s+(?:Pro|Max|Ultra))?"
    r"|Snapdragon\s+X\s*(?:Elite|Plus)?(?:\s+X\d[\w-]*)?)", re.I)


def find_processor(text: str) -> tuple[str, str, float] | None:
    if not text:
        return None
    m = _CPU_RE.search(text)
    if not m:
        return None
    span = m.group("cpu").strip()
    value = re.sub(r"\s+", " ", span)
    conf = 0.86 if re.search(r"\d{3,}", value) or re.search(r"Apple\s+M\d", value, re.I) else 0.75
    return value, span, conf


def value_ok(value: str) -> bool:
    return bool(value) and len(value) <= MAX_VALUE_LEN
