"""Единый источник настроек: пороги, статусы, схема выхода, алиасы атрибутов,
обязательные поля, справочные константы и параметры LLM.

Все модули (extract, io, validate, normalize, run.py, run_baseline.py, demo.py,
eval.py, build_gold.py, llm_layer.py) берут значения ОТСЮДА. Своих порогов и
статусов в других файлах нет — это и есть «демо = production».
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Пути (относительно корня репозитория, а не текущей папки запуска)
# ---------------------------------------------------------------------------
# ATTRX_ROOT — переопределение корня (тесты на синтетических данных, запуск из другой папки)
ROOT = Path(os.getenv("ATTRX_ROOT") or Path(__file__).resolve().parents[1]).resolve()
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
RESOURCES_DIR = ROOT / "resources"
OUTPUT_DIR = ROOT / "output"
CACHE_DIR = ROOT / "cache"

DICTIONARY_PATH = RESOURCES_DIR / "dictionary.json"
CALIBRATION_PATH = RESOURCES_DIR / "calibration.json"
ATTR_WEIGHTS_PATH = REPORTS_DIR / "attr_weights.csv"
CATEGORY_STATS_PATH = REPORTS_DIR / "category_stats.csv"
OFFERS_PATH = PROC_DIR / "offers.parquet"

# ---------------------------------------------------------------------------
# Пороги и статусы
# ---------------------------------------------------------------------------
THRESHOLD_AUTO = 0.80      # >= : значение уходит в каталог без человека
THRESHOLD_MANUAL = 0.60    # [MANUAL, AUTO) : очередь контент-менеджера; ниже — отклоняем
THRESHOLD = THRESHOLD_AUTO  # совместимость со старым кодом (validate.py импортировал THRESHOLD)
LLM_TRIGGER_CONF = 0.75    # LLM зовём для обязательного атрибута, если лучший кандидат ниже

STATUS_AUTO = "auto"
STATUS_MANUAL = "manual"
STATUS_REJECTED = "rejected"
STATUS_MISSING = "missing"
STATUSES = (STATUS_AUTO, STATUS_MANUAL, STATUS_REJECTED, STATUS_MISSING)
QUEUE_STATUSES = (STATUS_MANUAL, STATUS_MISSING)

# Причины (колонка reason). Полный список — docs/schema_contract.md
REASON_OK = "ok"
REASON_LOW_CONF = "low_confidence"
REASON_NO_SPAN = "no_source_span"
REASON_TOO_LONG = "value_too_long"
REASON_NOT_IN_DICT = "not_in_dictionary"
REASON_CONFLICT = "conflict"
REASON_UNPARSED = "unparsed_numeric"
REASON_NOT_FOUND = "not_found"
REASON_LOW_INFO = "low_information_card"

MAX_VALUE_LEN = 120        # длиннее — это фраза, а не значение характеристики
MIN_CARD_TEXT = 20         # короче — карточка «пустая», обязательные поля -> missing/low_information_card


def decide_status(confidence: float, has_span: bool) -> tuple[str, str]:
    """ЕДИНСТВЕННОЕ правило статуса: (status, reason)."""
    conf = float(confidence or 0.0)
    if not has_span:
        return STATUS_REJECTED, REASON_NO_SPAN          # нет опоры в тексте -> не верим
    if conf >= THRESHOLD_AUTO:
        return STATUS_AUTO, REASON_OK
    if conf >= THRESHOLD_MANUAL:
        return STATUS_MANUAL, REASON_LOW_CONF
    return STATUS_REJECTED, REASON_LOW_CONF


# ---------------------------------------------------------------------------
# Контракт выхода (predictions.csv) и очереди ручной проверки
# ---------------------------------------------------------------------------
OUTPUT_SCHEMA = [
    "sku_id", "category_id", "attribute", "raw_value", "normalized_value",
    "confidence", "source_field", "source_span", "method", "status", "reason",
]
QUEUE_SCHEMA = [
    "sku_id", "category_id", "attribute", "status", "reason", "candidate_value",
    "confidence", "source_span", "method", "required", "priority",
]
SOURCE_FIELDS = ("title", "description", "seller_attributes", "llm")

# ---------------------------------------------------------------------------
# Имена атрибутов: алиасы -> канон
# ---------------------------------------------------------------------------
ATTR_ALIASES: dict[str, set[str]] = {
    "бренд": {"бренд", "vendor", "brand", "производитель", "марка", "торговая марка"},
    "модель": {"модель", "model", "модель устройства"},
    "встроенная память": {"встроенная память", "встроенная память (rom)", "объем встроенной памяти",
                          "rom", "объем rom", "объем памяти", "память", "встроенная память, гб"},
    "оперативная память": {"оперативная память", "оперативная память (ram)", "объем оперативной памяти",
                           "ram", "озу", "объем озу", "оперативная память, гб"},
    "накопитель": {"накопитель", "объем ssd", "объем накопителя", "объем hdd", "ssd", "hdd",
                   "накопитель (ssd)", "объем твердотельного накопителя", "общий объем накопителей",
                   "емкость накопителя", "объем жесткого диска"},
    "диагональ экрана": {"диагональ экрана", "диагональ", "диагональ дисплея", "размер экрана",
                         "диагональ монитора", "диагональ экрана (дюйм)", "диагональ экрана, дюйм"},
    "емкость аккумулятора": {"емкость аккумулятора", "емкость батареи", "емкость аккумулятора (mah)",
                             "емкость аккумулятора, мач", "емкость аккумуляторной батареи"},
    "процессор": {"процессор", "модель процессора", "cpu", "тип процессора"},
    "цвет": {"цвет", "color", "colour", "цвет корпуса", "цвет производителя", "цвет товара"},
    "вес": {"вес", "weight", "вес товара", "вес нетто"},
    "гарантия": {"гарантия", "гарантийный срок", "срок гарантии"},
    "материал": {"материал", "материал изготовления", "материал изделия", "material"},
    "страна": {"страна", "страна производства", "страна-изготовитель", "страна изготовитель",
               "страна происхождения", "origin country", "country of origin"},
}
NAME_TO_CANON: dict[str, str] = {a: c for c, al in ATTR_ALIASES.items() for a in al}
CANON_TO_ALIASES = ATTR_ALIASES  # совместимость

_WS = re.compile(r"\s+")


def norm_attr_name(name) -> str:
    """Каноническое имя атрибута: lower, ё->е, без _search и хвостовых «:», по алиасам."""
    if name is None:
        return ""
    s = str(name)
    if s.strip().lower() in ("nan", "none", "null"):
        return ""
    s = s.lower().replace("ё", "е").strip().strip(":").strip()
    if s.endswith("_search"):
        s = s[:-7]
    s = _WS.sub(" ", s)
    return NAME_TO_CANON.get(s, s)


# Служебные/мусорные «атрибуты»: не характеристики товара (в каталог не идут)
JUNK_ATTRS = {
    "продавец", "поставщик", "код товара", "артикул", "артикул производителя", "код производителя",
    "штрихкод", "штрих-код", "gtin", "ean", "barcode", "упаковка", "тип упаковки", "вес упаковки",
    "размеры упаковки", "гарантийный талон", "инструкция", "потратить бонусы", "подборки",
    "топ коллекция", "дополнительно", "примечание", "описание", "доставка", "внимание", "важно",
    "характеристики", "основные характеристики", "общие характеристики", "сайт", "ссылка",
}

# Атрибуты, значения которых обязаны быть в справочнике (resources/dictionary.json):
# значение вне справочника не попадает в auto (максимум manual).
DICT_ATTRS = {"бренд", "цвет", "материал", "страна", "назначение", "тип"}
DICT_MIN_COUNT = 20        # build_gold.py: частота значения для попадания в справочник (строгий режим)

# ---------------------------------------------------------------------------
# Обязательные атрибуты
# ---------------------------------------------------------------------------
# Кейс: смартфон/ноутбук — списки из ТЗ. Остальные категории: бренд, модель +
# «ключевые характеристики категории» = топ атрибутов по трафиковому весу из
# reports/attr_weights.csv (строится из skus.pkl + query_clicks; см. attrx.reference).
REQUIRED_BY_KIND = {
    "smartphone": ["бренд", "модель", "встроенная память", "диагональ экрана", "емкость аккумулятора", "цвет"],
    "laptop": ["бренд", "процессор", "оперативная память", "накопитель", "диагональ экрана", "цвет"],
    "generic": ["бренд", "модель"],
}
REQUIRED_TOP_K = 3             # сколько ключевых атрибутов категории добавлять для generic
REQUIRED_MIN_COVERAGE = 0.5    # ...только те, что заполнены хотя бы у половины товаров категории
CASE_REQUIRED_ATTRS = sorted({a for v in REQUIRED_BY_KIND.values() for a in v})

_ACCESSORY_RE = re.compile(
    r"аксессуар|чехл|стекл|пленк|плёнк|сумк|рюкзак|зарядн|кабел|держател|ремешк|подставк|кронштейн"
    r"|запчаст|корпус|клавиатур|аккумулятор|батаре", re.I)


def kind_of(category_name) -> str:
    """smartphone | laptop | generic по названию категории (или по уже готовому kind)."""
    if category_name is None:
        return "generic"
    s = str(category_name).strip()
    if s in REQUIRED_BY_KIND:
        return s
    low = s.lower().replace("ё", "е")
    if not low or _ACCESSORY_RE.search(low):
        return "generic"
    if "смартфон" in low or "smartphone" in low:
        return "smartphone"
    if "ноутбук" in low or "ультрабук" in low or "laptop" in low or "notebook" in low:
        return "laptop"
    return "generic"


def required_attrs(category_name=None, kind=None) -> list[str]:
    """Обязательные атрибуты по типу (категорийные «ключевые» добавляет attrx.reference)."""
    k = kind if kind in REQUIRED_BY_KIND else kind_of(category_name)
    return list(REQUIRED_BY_KIND[k])


# ---------------------------------------------------------------------------
# Цвета: синонимы -> канон (ё и е равнозначны, см. attrx.colors)
# ---------------------------------------------------------------------------
COLOR_SYNONYMS = {
    "алый": "красный", "багровый": "красный", "багряный": "красный", "red": "красный",
    "black": "черный", "white": "белый", "blue": "синий", "green": "зеленый",
    "grey": "серый", "gray": "серый", "silver": "серебристый", "gold": "золотой",
    "pink": "розовый", "purple": "фиолетовый", "violet": "фиолетовый", "yellow": "желтый",
    "orange": "оранжевый", "brown": "коричневый", "beige": "бежевый", "navy": "синий",
    "cyan": "голубой", "turquoise": "бирюзовый", "graphite": "графитовый", "lilac": "сиреневый",
    "mint": "мятный", "burgundy": "бордовый", "khaki": "хаки",
}

# ---------------------------------------------------------------------------
# LLM (полное описание: docs/llm_integration.md)
# ---------------------------------------------------------------------------
PROMPT_VERSION = "v2"
SCHEMA_VERSION = "1"
LLM_CONFIG = {
    "model": os.getenv("LLM_MODEL", "ai-sage/GigaChat3-10B-A1.8B"),
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 300,
    "timeout_seconds": 25,
    "retry_attempts": 2,
    "response_format": None,          # шлюз поддерживает не у всех моделей; JSON проверяем сами
    "budget_rub": float(os.getenv("LLM_BUDGET_RUB", "30")),
    "max_calls": int(os.getenv("LLM_MAX_CALLS", "2000")),
    "max_consecutive_errors": 5,
    "cache_path": str(CACHE_DIR / "llm_cache.jsonl"),
    "max_text_chars": 2000,
}
# ₽ за 1 млн токенов (вход, выход) — таблица шлюза хакатона
LLM_PRICES_RUB = {
    "ai-sage/GigaChat3-10B-A1.8B": (12.20, 12.20),
    "openai/gpt-oss-120b": (15.86, 61.00),
    "GigaChat/GigaChat-3-Pro": (73.03, 176.39),
    "ai-sage/GigaChat3.5-432B-A28B-Reasoning": (96.22, 288.60),
}
