"""Справочные данные, производные от skus.pkl / query_clicks (ленивая загрузка, без
побочных эффектов при импорте).

    category_id -> название категории          reports/category_stats.csv (build_dataset.py)
    category_id -> схема и трафиковые веса      reports/attr_weights.csv   (build_dataset.py / run_block_6.py)
    допустимые значения атрибутов               resources/dictionary.json  (build_gold.py)
    лексикон брендов                            dictionary["бренд"] + data/processed/offers.parquet:vendor
    калибровка уверенности                      resources/calibration.json (tools/calibrate.py)

Если файла нет — пишем WARNING один раз и работаем без него (status() показывает,
что именно загружено; run.py кладёт это в output/*.stats.json — без «тихой деградации»).
"""
from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path

from . import config as C
from .config import norm_attr_name
from .validate import load_dictionary

log = logging.getLogger(__name__)

BRAND_STOP = {
    "нет", "нет бренда", "без бренда", "без марки", "noname", "no name", "no brand", "nobrand", "unknown",
    "other", "others", "другой", "другие", "другое", "прочие", "прочее", "китай", "china", "россия", "russia",
    "отечественный", "оригинал", "original", "generic", "oem", "new", "новый", "товар", "набор", "комплект",
    "подарок", "игрушка", "смартфон", "телефон", "ноутбук", "планшет", "монитор", "телевизор", "чехол",
    "стекло", "кабель", "зарядка", "наушники", "колонка", "мышь", "клавиатура", "стул", "шкаф", "стол",
    "кресло", "лампа", "часы", "сумка", "рюкзак", "кружка", "ручка", "тетрадь", "для", "with", "for",
    "the", "and", "set", "kit", "home", "black", "white", "red", "blue", "green", "gold", "silver", "pink",
    "черный", "белый", "красный", "синий", "серый", "зеленый", "памяти", "память", "гарантия",
}
BRAND_SOFT = {  # реальные бренды, совпадающие с частыми словами: только в manual
    "max", "pro", "plus", "ultra", "mini", "lite", "smart", "style", "classic", "premium", "eco", "kids",
    "baby", "art", "home", "sport", "air", "one", "go", "star", "best", "top", "fun", "happy", "magic",
    "мир", "дом", "сад", "лето", "весна", "луч", "заря", "радуга",
}
# Базовый лексикон брендов электроники и техники: работает, даже если данных ещё нет (демо, make smoke,
# новая VM). С данными его перекрывают vendor из offers.parquet и бренды справочника (их частоты больше).
# Intel/AMD/Nvidia сознательно не включены: в названиях ноутбуков это процессор/видеокарта, а не бренд;
# суббренды (Redmi, POCO, PlayStation) — тоже: в каталоге бренд у них Xiaomi / Sony.
SEED_BRANDS = (
    "Samsung", "Apple", "Xiaomi", "Huawei", "Honor", "Realme", "OnePlus", "Google", "Nokia",
    "Motorola", "ZTE", "Vivo", "OPPO", "Tecno", "Infinix", "Itel", "Meizu", "Alcatel", "BQ", "Blackview",
    "Doogee", "Ulefone", "Oukitel", "Sony", "Asus", "Acer", "Lenovo", "HP", "Dell", "MSI", "Gigabyte",
    "Microsoft", "Huawei", "Machenike", "Thunderobot", "Irbis", "Digma", "Prestigio", "LG", "Philips", "TCL",
    "Hisense", "Haier", "Sharp", "Toshiba", "Panasonic", "Hitachi", "Bosch", "Siemens", "Electrolux", "AEG",
    "Indesit", "Hotpoint", "Whirlpool", "Gorenje", "Beko", "Candy", "Midea", "Hyundai", "Ballu", "Zanussi",
    "Kuppersberg", "Weissgauff", "Maunfeld", "Liebherr", "Atlant", "Dyson", "Tefal", "Moulinex", "Rowenta",
    "Braun", "Philips", "Redmond", "Polaris", "Vitek", "Scarlett", "Kitfort", "Bork", "De'Longhi", "Krups",
    "Kenwood", "Smeg", "Garmin", "Amazfit", "Canon", "Nikon", "Fujifilm", "GoPro", "DJI", "JBL", "Marshall",
    "Bose", "Sennheiser", "Audio-Technica", "Yamaha", "Pioneer", "Logitech", "Razer", "HyperX", "SteelSeries",
    "Defender", "Sven", "A4Tech", "Genius", "Corsair", "Thermaltake", "Kingston", "Seagate", "Western Digital",
    "Transcend", "SanDisk", "Crucial", "ADATA", "Netac", "Silicon Power", "TP-Link", "Keenetic", "D-Link",
    "Mikrotik", "Epson", "Brother", "Kyocera", "Pantum", "Xerox", "Ricoh", "AOC", "BenQ", "ViewSonic", "iiyama",
    "Nintendo", "Baseus", "Ugreen", "Anker", "Hoco", "Borofone", "Ritmix", "Rombica",
)

_TOKEN = re.compile(r"[0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё&'’+.\-]*")
_HAS_LATIN = re.compile(r"[a-z]", re.I)
_HAS_CYR = re.compile(r"[а-яё]", re.I)


def brand_key(s) -> str:
    s = str(s).lower().replace("ё", "е").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip(" .,;:-\"'«»()[]")
    return s


def _cid(x) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    try:
        return str(int(float(s)))
    except ValueError:
        return s


class Reference:
    def __init__(self, root: Path | None = None, dictionary=None, use_offers: bool = True):
        self.root = Path(root) if root else C.ROOT
        self._dictionary_override = dictionary
        self.use_offers = use_offers
        self._names: dict | None = None
        self._weights: dict | None = None
        self._coverage: dict | None = None
        self._dictionary = None
        self._dict_loaded = False
        self._brands: dict | None = None
        self._calibration: dict | None = None
        self._known: set | None = None
        self.loaded: dict[str, str] = {}

    # ---------------- файлы ----------------
    def _path(self, p) -> Path:
        try:
            return self.root / Path(p).relative_to(C.ROOT)
        except ValueError:
            return Path(p)

    def _read_csv(self, p: Path) -> list[dict]:
        p = self._path(p)
        if not p.exists():
            self.loaded[p.name] = "missing"
            log.warning("Нет файла %s (создаётся командой make data) — работаем без него", p)
            return []
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.loaded[p.name] = f"{len(rows)} rows"
        return rows

    # ---------------- категории ----------------
    def category_name(self, cat_id) -> str:
        if self._names is None:
            self._names = {}
            for r in self._read_csv(C.CATEGORY_STATS_PATH):
                cid = _cid(r.get("category_id"))
                if cid and r.get("category_name"):
                    self._names[cid] = r["category_name"]
        return self._names.get(_cid(cat_id), "")

    def _load_weights(self) -> None:
        w: dict[str, dict[str, float]] = {}
        cov: dict[str, dict[str, float]] = {}
        main = self._path(C.ATTR_WEIGHTS_PATH)
        fb = self._path(C.REPORTS_DIR / "attr_weights_fallback.csv")
        # нет ни трафиковых, ни частотных весов: обязательные поля — только из REQUIRED_BY_KIND
        src = main if main.exists() or not fb.exists() else fb
        for r in self._read_csv(src):
            cid = _cid(r.get("category_id"))
            attr = norm_attr_name(r.get("attr") or r.get("attribute"))
            if not cid or not attr or attr in C.JUNK_ATTRS:
                continue
            try:
                val = float(r.get("normalized_weight") or r.get("final_weight") or 0)
            except ValueError:
                val = 0.0
            w.setdefault(cid, {})
            w[cid][attr] = w[cid].get(attr, 0.0) + val
            try:
                c = float(r.get("coverage")) if r.get("coverage") not in (None, "") else None
            except ValueError:
                c = None
            if c is not None:
                cov.setdefault(cid, {})[attr] = max(c, cov.get(cid, {}).get(attr, 0.0))
        self._weights, self._coverage = w, cov

    def weight(self, cat_id, attr: str) -> float:
        if self._weights is None:
            self._load_weights()
        return self._weights.get(_cid(cat_id), {}).get(attr, 0.0)

    def schema(self, cat_id) -> frozenset:
        """Атрибуты, которые реально заполняют в этой категории (схема категории)."""
        if self._weights is None:
            self._load_weights()
        return frozenset(self._weights.get(_cid(cat_id), {}))

    def key_attrs(self, cat_id, k: int = C.REQUIRED_TOP_K) -> list[str]:
        """«Ключевые характеристики категории»: топ-k по трафиковому весу среди заполненных
        хотя бы у REQUIRED_MIN_COVERAGE товаров категории."""
        if self._weights is None:
            self._load_weights()
        cid = _cid(cat_id)
        w = self._weights.get(cid, {})
        cov = self._coverage.get(cid, {})
        ranked = sorted(w.items(), key=lambda t: (-t[1], t[0]))
        out = [a for a, _ in ranked if (not cov or cov.get(a, 0.0) >= C.REQUIRED_MIN_COVERAGE)]
        return out[:k]

    def known_attrs(self) -> set:
        if self._known is None:
            if self._weights is None:
                self._load_weights()
            known = set(C.ATTR_ALIASES)
            for d in self._weights.values():
                known.update(d)
            self._known = known
        return self._known

    # ---------------- справочник значений ----------------
    @property
    def dictionary(self):
        if self._dictionary_override is not None:
            return self._dictionary_override
        if not self._dict_loaded:
            p = self._path(C.DICTIONARY_PATH)
            self._dictionary = load_dictionary(p)
            self.loaded[p.name] = (f"{len(self._dictionary)} attrs" if self._dictionary else "missing")
            if self._dictionary is None:
                log.warning("Справочник %s не найден: проверка по справочнику отключена", p)
            self._dict_loaded = True
        return self._dictionary

    # ---------------- бренды ----------------
    def _add_brand(self, raw: str, count: int, spellings: dict, counts: Counter) -> None:
        s = str(raw).strip()
        key = brand_key(s)
        if len(key) < 2 or len(key) > 40 or len(key.split()) > 4 or key in BRAND_STOP:
            return
        if not re.search(r"[a-zа-я]", key):
            return
        if not _HAS_LATIN.search(s) and s == s.lower():
            return                      # «отечественный», «китай» и прочие нарицательные
        if len(key) == 2 and not (s.isupper() and _HAS_LATIN.search(s)):
            return                      # 2 буквы — только аббревиатуры латиницей (LG, HP, BQ)
        counts[key] += count
        best = spellings.get(key)
        if best is None or count > best[1]:
            spellings[key] = (s, count)

    @property
    def brands(self) -> dict:
        """brand_key -> (каноническое написание, частота)."""
        if self._brands is None:
            spellings: dict = {}
            counts: Counter = Counter()
            d = self.dictionary or {}
            for v in (d.get("бренд") or {}).values():
                self._add_brand(v, 5, spellings, counts)
            for v in SEED_BRANDS:
                self._add_brand(v, 3, spellings, counts)
            n_offers = 0
            p = self._path(C.OFFERS_PATH)
            if self.use_offers and p.exists():
                try:
                    import pandas as pd
                    vc = pd.read_parquet(p, columns=["vendor"])["vendor"].dropna().astype(str).value_counts()
                    for v, c in vc.items():
                        self._add_brand(v, int(c), spellings, counts)
                    n_offers = len(vc)
                except Exception as e:      # нет pyarrow / битый файл — работаем по справочнику
                    log.warning("offers.parquet не прочитан (%r): бренды только из справочника", e)
            self._brands = {k: (spellings[k][0], counts[k]) for k in spellings}
            self.loaded["brands"] = (f"{len(self._brands)} (offers vendors: {n_offers}, "
                                    f"базовый лексикон: {len(set(SEED_BRANDS))})")
            if not self._brands:
                log.warning("Лексикон брендов пуст: бренд из названия не будет извлекаться "
                            "(нужен resources/dictionary.json или data/processed/offers.parquet)")
        return self._brands

    @property
    def brands_sorted(self) -> list[str]:
        """Детерминированный порядок (длинные раньше), для отладки и демо."""
        return sorted((v[0] for v in self.brands.values()), key=lambda s: (-len(s), s))

    # ---------------- калибровка ----------------
    @property
    def calibration(self) -> dict:
        if self._calibration is None:
            p = self._path(C.CALIBRATION_PATH)
            self._calibration = {}
            if p.exists():
                try:
                    self._calibration = json.loads(p.read_text(encoding="utf-8")).get("buckets", {})
                    self.loaded[p.name] = f"{len(self._calibration)} buckets"
                except (OSError, ValueError) as e:
                    log.warning("calibration.json не прочитан: %r", e)
        return self._calibration

    def status(self) -> dict:
        _ = (self.category_name(""), self.schema(""), self.dictionary, self.brands, self.calibration)
        return dict(self.loaded)


_REF: Reference | None = None


def get_reference() -> Reference:
    global _REF
    if _REF is None:
        _REF = Reference()
    return _REF


def set_reference(ref: Reference | None) -> None:
    global _REF
    _REF = ref
