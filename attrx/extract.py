"""Единая точка входа извлечения: текст карточки -> атрибуты с нормализацией,
уверенностью, опорой в тексте и статусом. Её используют run.py, run_baseline.py,
demo.py и tools/ablation.py — одинаковый код и одинаковые пороги везде.

Режимы (лестница для ablation: «что даёт каждый шаг»):
    spec    только явные пары «Ключ: значение» (блок характеристик/атрибуты продавца) + справочник
    rules   spec + бренд/модель по лексикону, числовые атрибуты по контексту, цвет, процессор
    hybrid  rules + LLM ТОЛЬКО для обязательных атрибутов, которых правила не нашли
            (или нашли с уверенностью < LLM_TRIGGER_CONF)

Гарантии выхода (контракт config.OUTPUT_SCHEMA, docs/schema_contract.md):
    * одна строка на атрибут карточки (лучший кандидат; несовместимые уверенные
      кандидаты -> manual/conflict; согласие независимых источников повышает уверенность);
    * у каждого значения есть source_span — дословный фрагмент текста карточки,
      иначе status=rejected/no_source_span;
    * мусорные атрибуты (JUNK_ATTRS) не выводятся, длинные «значения» -> rejected;
    * значения словарных атрибутов (DICT_ATTRS) сверяются со справочником: вне его — не выше manual;
    * для каждого обязательного атрибута без значения — строка status=missing
      (eval не считает её предсказанием; она идёт в очередь ручной проверки).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from . import config as C
from .colors import canonical_color, color_candidates, color_family, find_colors
from .config import decide_status, kind_of, norm_attr_name
from .normalize import fold, norm_value, values_match
from .numeric import MEMORY_ATTRS, NUMERIC_ATTRS, canonicalize_raw, find_numeric
from .reference import Reference, get_reference
from .rules import find_brand, find_model, find_processor, parse_seller_attributes, parse_spec_lines, strip_spec_block
from .textclean import clean, is_null
from .validate import dictionary_lookup, has_dictionary_for, span_in_text

log = logging.getLogger(__name__)

MODES = ("spec", "rules", "hybrid")
FIELD_PRIORITY = {"seller_attributes": 0, "description": 1, "title": 2, "llm": 3}
DICT_CAP = 0.75             # значение вне справочника -> максимум manual
LLM_BASE_CONF = 0.75        # LLM + проверенный span, без подтверждения -> manual
LLM_CONFIRMED_CONF = 0.85   # LLM + подтверждено справочником / парсером единиц / распознанным цветом -> auto
CALIBRATION_MIN_N = 30      # калибровка применяется, если в корзине >= N размеченных примеров
CALIBRATION_PRIOR_K = 30    # сила априорной (эвристической) уверенности при сглаживании


@dataclass
class Cand:
    attr: str
    raw: str
    value: str
    conf: float
    method: str
    field: str
    span: str
    hint: str = ""
    llm: bool = False
    too_long: bool = False


@dataclass
class CardResult:
    rows: list[dict] = field(default_factory=list)       # найденные атрибуты (auto/manual/rejected)
    missing: list[dict] = field(default_factory=list)    # обязательные без значения (status=missing)
    kind: str = "generic"
    category_name: str = ""
    required: list[str] = field(default_factory=list)
    llm_called: bool = False


def _s(x) -> str:
    return "" if is_null(x) else str(x)


def _compatible(a: str, b: str, attr: str) -> bool:
    fa, fb = fold(a), fold(b)
    if not fa or not fb:
        return False
    return fa == fb or fa in fb or fb in fa or values_match(a, [b], attr)


# --------------------------------------------------------------------------
# Кандидаты
# --------------------------------------------------------------------------
def _spec_candidates(lines, field_name: str, known: set, schema: frozenset) -> list[Cand]:
    out = []
    for ln in lines:
        known_attr = ln.attr in known or ln.attr in schema
        if known_attr:
            conf = 0.95 if ln.bullet else 0.90
        else:
            conf = 0.88 if ln.bullet else 0.70
        hint = ""
        if ln.attr == "гарантия" and not any(ch.isdigit() for ch in ln.value):
            conf, hint = 0.65, "warranty_without_period"
        out.append(Cand(ln.attr, ln.value, ln.value, conf, "spec_line", field_name, ln.span, hint))
    return out


def _seller_candidates(pairs, known: set, schema: frozenset) -> list[Cand]:
    out = []
    for k, v in pairs:
        attr = norm_attr_name(k.split("(")[0] if "(" in k and norm_attr_name(k) not in known else k)
        if not attr or attr in C.JUNK_ATTRS or not str(v).strip():
            continue
        conf = 0.92 if (attr in known or attr in schema) else 0.86
        out.append(Cand(attr, str(v), str(v), conf, "seller_attr", "seller_attributes", f"{k}: {v}"))
    return out


def _rule_candidates(title: str, desc: str, kind: str, schema: frozenset, ref: Reference) -> list[Cand]:
    out: list[Cand] = []
    lex = ref.brands
    brand = find_brand(title, lex)
    if brand:
        out.append(Cand("бренд", brand.span, brand.value, brand.confidence, "title_brand", "title", brand.span))
        # цвет после бренда (в т.ч. составной: «Rose Gold», «Space Gray») заканчивает модель
        tail_colors = find_colors(title[brand.end:])
        model_title = title[:brand.end + min(c[1] for c in tail_colors)] if tail_colors else title
        model = find_model(model_title, brand, lex, color_words=lambda t: canonical_color(t) is not None)
        if model:
            out.append(Cand("модель", model[0], model[1], model[2], "title_model", "title", model[0]))
    title_masked = title
    if brand:                       # цвет внутри названия бренда («Red Line», «Black Shark») — не цвет товара
        b0 = brand.end - len(brand.span)
        title_masked = title[:b0] + " " * len(brand.span) + title[brand.end:]
    for fname, text in (("title", title), ("description", desc)):
        if not text:
            continue
        color_text = title_masked if fname == "title" else text
        for h in find_numeric(text, kind, schema):
            conf = h.confidence
            if kind == "generic" and h.how in ("unit", "magnitude", "ambiguous") and h.attribute not in schema:
                conf = min(conf, 0.72)   # в «чужой» категории без ярлыка не уверены
            out.append(Cand(h.attribute, h.span, h.value, conf, f"numeric:{h.how}", fname, h.span))
        for ch in color_candidates(color_text, fname):
            out.append(Cand("цвет", ch.span, ch.value, ch.confidence, f"color:{ch.how}", fname, ch.span))
        if kind == "laptop" or "процессор" in schema:
            cpu = find_processor(text)
            if cpu:
                out.append(Cand("процессор", cpu[1], cpu[0], cpu[2], "processor", fname, cpu[1]))
    return out


# --------------------------------------------------------------------------
# Нормализация, справочник, калибровка
# --------------------------------------------------------------------------
def _normalize(c: Cand, kind: str, dictionary, calibration: dict) -> Cand | None:
    attr = c.attr
    if not attr or attr in C.JUNK_ATTRS:
        return None
    raw_value = _s(c.value).strip()
    if not raw_value:
        return None
    parsed_ok = False
    if attr in NUMERIC_ATTRS:
        v = canonicalize_raw(attr, raw_value, kind)
        if v:
            parsed_ok = True
        else:
            v = norm_value(attr, raw_value)
            c.conf = min(c.conf, 0.65)
            c.hint = c.hint or C.REASON_UNPARSED
    elif attr == "цвет":
        cc = canonical_color(raw_value)
        parsed_ok = cc is not None
        v = cc or norm_value(attr, raw_value)
    else:
        v = norm_value(attr, raw_value)
    if not v:
        return None

    # калибровка уверенности по weak-gold (табличная модель P(верно | атрибут, метод))
    bucket = calibration.get(f"{attr}|{c.method.split(':')[0]}") if calibration else None
    if bucket and bucket.get("n", 0) >= CALIBRATION_MIN_N:
        n, p = float(bucket["n"]), float(bucket["precision"])
        c.conf = round((n * p + CALIBRATION_PRIOR_K * c.conf) / (n + CALIBRATION_PRIOR_K), 4)

    dict_hit = False
    if dictionary and attr in C.DICT_ATTRS and has_dictionary_for(dictionary, attr):
        hit = dictionary_lookup(dictionary, attr, v)
        if hit is None and attr == "цвет":
            fam = color_family(v)
            hit = dictionary_lookup(dictionary, attr, fam)
            if hit is not None:
                c.conf = min(c.conf, 0.90)
        if hit is not None:
            v = hit.lower().replace("ё", "е") if attr in ("цвет", "материал", "страна", "назначение", "тип") else hit
            dict_hit = True
        else:
            c.conf = min(c.conf, DICT_CAP)
            c.hint = c.hint or C.REASON_NOT_IN_DICT
    if c.llm:
        c.conf = LLM_CONFIRMED_CONF if (parsed_ok or dict_hit) else LLM_BASE_CONF
    c.value = v
    c.too_long = len(v) > C.MAX_VALUE_LEN or len(_s(c.raw)) > C.MAX_VALUE_LEN * 2
    return c


def _resolve(cands: list[Cand], sku_id, cat_id: str, required: set, ref: Reference) -> dict[str, dict]:
    by_attr: dict[str, list[Cand]] = {}
    for c in cands:
        by_attr.setdefault(c.attr, []).append(c)
    rows: dict[str, dict] = {}
    for attr, lst in by_attr.items():
        lst.sort(key=lambda c: (-c.conf, FIELD_PRIORITY.get(c.field, 9), c.method))
        best = lst[0]
        conf, hint = best.conf, best.hint
        strong = [c for c in lst if c.conf >= C.THRESHOLD_AUTO and c.span]
        if any(not _compatible(best.value, c.value, attr) for c in strong[1:]):
            conf, hint = min(conf, C.THRESHOLD_AUTO - 0.05), C.REASON_CONFLICT
        else:
            agree_fields = {c.field for c in lst if c.span and _compatible(best.value, c.value, attr)}
            if len(agree_fields) >= 2 and not best.too_long:
                conf = min(0.97, conf + 0.03)         # согласие независимых источников
        status, reason = decide_status(conf, bool(best.span))
        if best.too_long:
            status, reason = C.STATUS_REJECTED, C.REASON_TOO_LONG
        elif hint and status != C.STATUS_AUTO and reason != C.REASON_NO_SPAN:
            reason = hint
        rows[attr] = {
            "sku_id": sku_id, "category_id": cat_id or "unknown", "attribute": attr,
            "raw_value": _s(best.raw)[:C.MAX_VALUE_LEN * 2], "normalized_value": best.value,
            "confidence": round(float(conf), 3), "source_field": best.field,
            "source_span": _s(best.span)[:200], "method": best.method, "status": status, "reason": reason,
            "required": attr in required, "priority": round(ref.weight(cat_id, attr), 6),
        }
    return rows


# --------------------------------------------------------------------------
# Публичный API
# --------------------------------------------------------------------------
def required_for(kind: str, cat_id: str, ref: Reference) -> list[str]:
    req = C.required_attrs(kind=kind)
    if kind == "generic":
        for a in ref.key_attrs(cat_id):
            if a not in req and a not in C.JUNK_ATTRS:
                req.append(a)
    return req


def extract_card_full(sku_id, title=None, description=None, seller_attributes=None, category_id=None,
                      category_name=None, dictionary="auto", use_llm: bool = False, mode: str | None = None,
                      llm=None, strip_spec: bool = False, reference: Reference | None = None) -> CardResult:
    mode = mode or ("hybrid" if use_llm else "rules")
    if mode not in MODES:
        raise ValueError(f"mode должен быть одним из {MODES}, получено {mode!r}")
    ref = reference or get_reference()
    if isinstance(dictionary, str) and dictionary == "auto":
        dictionary = ref.dictionary
    cat = _s(category_id).strip()
    if cat.endswith(".0") and cat[:-2].isdigit():
        cat = cat[:-2]
    cname = _s(category_name) or ref.category_name(cat)
    kind = kind_of(cname or cat)
    schema = ref.schema(cat)
    known = ref.known_attrs()
    calibration = ref.calibration

    title_c, desc_c = clean(title), clean(description)
    if strip_spec:
        desc_c = strip_spec_block(desc_c)
    sellers = parse_seller_attributes(seller_attributes)
    seller_text = "\n".join(f"{k}: {v}" for k, v in sellers)
    full_text = "\n".join(p for p in (title_c, desc_c, seller_text) if p)
    required = required_for(kind, cat, ref)
    req_set = set(required)

    cands: list[Cand] = []
    cands += _spec_candidates(parse_spec_lines(desc_c), "description", known, schema)
    cands += _seller_candidates(sellers, known, schema)
    if mode in ("rules", "hybrid"):
        cands += _rule_candidates(title_c, desc_c, kind, schema, ref)

    def finish(cs: list[Cand]) -> dict[str, dict]:
        ok = []
        for c in cs:
            c = _normalize(c, kind, dictionary, calibration)
            if c is None:
                continue
            if c.span and not span_in_text(c.span, full_text):
                c.span = ""          # опора не найдена в тексте карточки -> rejected/no_source_span
            ok.append(c)
        return _resolve(ok, sku_id, cat, req_set, ref)

    rows = finish(cands)

    def unresolved() -> list[str]:
        return [a for a in required
                if a not in rows or rows[a]["status"] == C.STATUS_REJECTED
                or float(rows[a]["confidence"]) < C.LLM_TRIGGER_CONF]

    llm_called = False
    if mode == "hybrid" and len(full_text) >= C.MIN_CARD_TEXT:
        if llm is None:
            from .llm import get_llm
            llm = get_llm()
        todo = unresolved()
        if todo and llm.available:
            allowed = {a: list(dictionary[a].values())[:30] for a in todo
                       if dictionary and a in dictionary and a in C.DICT_ATTRS}
            items = llm.extract(full_text, cname or cat, todo, allowed or None)
            llm_called = True
            for it in items:
                cands.append(Cand(it["attribute"], it["raw_value"], it["raw_value"], LLM_BASE_CONF,
                                  llm.method_name, "llm", it["source_span"], llm=True))
            if items:
                rows = finish(cands)

    low_info = len(full_text) < C.MIN_CARD_TEXT
    missing = []
    for a in required:
        if a in rows:
            continue
        missing.append({
            "sku_id": sku_id, "category_id": cat or "unknown", "attribute": a, "raw_value": "",
            "normalized_value": "", "confidence": 0.0, "source_field": "", "source_span": "",
            "method": "none", "status": C.STATUS_MISSING,
            "reason": C.REASON_LOW_INFO if low_info else C.REASON_NOT_FOUND,
            "required": True, "priority": round(ref.weight(cat, a), 6),
        })
    return CardResult(rows=[rows[a] for a in sorted(rows)], missing=missing, kind=kind,
                      category_name=cname, required=required, llm_called=llm_called)


def extract_card(sku_id, title=None, description=None, seller_attributes=None, category_id=None,
                 category_name=None, dictionary="auto", use_llm: bool = False, mode: str | None = None,
                 llm=None, strip_spec: bool = False, reference: Reference | None = None,
                 include_missing: bool = True) -> list[dict]:
    """Строки predictions для одной карточки (найденные + missing по обязательным атрибутам)."""
    res = extract_card_full(sku_id, title, description, seller_attributes, category_id, category_name,
                            dictionary=dictionary, use_llm=use_llm, mode=mode, llm=llm,
                            strip_spec=strip_spec, reference=reference)
    return res.rows + (res.missing if include_missing else [])


class AttributeExtractor:
    """Обёртка с привязанным справочником (для демо и отладки)."""

    def __init__(self, reference: Reference | None = None):
        self.reference = reference or get_reference()

    @property
    def brands_sorted(self) -> list[str]:
        return self.reference.brands_sorted

    @property
    def attr_keys(self) -> dict:
        self.reference.schema("")
        return {cid: frozenset(d) for cid, d in (self.reference._weights or {}).items()}

    def extract(self, **kwargs) -> list[dict]:
        kwargs.setdefault("reference", self.reference)
        return extract_card(**kwargs)

    def status(self) -> dict:
        return self.reference.status()


# --- совместимость со старыми скриптами (debug_init.py, demo.py старой версии) ---
_GLOBALS: dict = {"loaded": False, "brands_sorted": [], "attr_keys": {}}


def _ensure_globals() -> dict:
    if not _GLOBALS["loaded"]:
        ex = AttributeExtractor()
        _GLOBALS.update(loaded=True, brands_sorted=ex.brands_sorted, attr_keys=ex.attr_keys)
    return _GLOBALS


init_globals = _ensure_globals
