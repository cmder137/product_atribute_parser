"""Ввод карточек и вывод предсказаний. Колонки выхода — config.OUTPUT_SCHEMA
(тот же контракт читают eval.py, demo.py и docs/schema_contract.md).

  * необязательные колонки category_id, category_name, seller_attributes читаются,
    если они есть во входе (раньше терялись);
  * схема проверяется ДО долгого прогона (fail-fast с понятной ошибкой);
  * батч по умолчанию 512 карточек — 20000 текстов не помещаются в 4 ГБ RAM рядом с pandas;
  * писатели — контекстные менеджеры, поддерживают .csv.gz; лишние ключи игнорируются.
"""
from __future__ import annotations

import csv
import gzip
import os
from pathlib import Path

from .config import OUTPUT_SCHEMA, QUEUE_SCHEMA, QUEUE_STATUSES, STATUS_REJECTED

PRED_FIELDS = OUTPUT_SCHEMA            # совместимость со старым именем
REQUIRED_COLUMNS = ["sku_id", "title", "description"]
OPTIONAL_COLUMNS = ["category_id", "category_name", "seller_attributes"]
REQUIRED = REQUIRED_COLUMNS            # совместимость


class InputError(Exception):
    pass


def _is_parquet(p: Path) -> bool:
    return p.suffix.lower() in (".parquet", ".pq")


def _columns(p: Path) -> list[str]:
    if _is_parquet(p):
        try:
            import pyarrow.parquet as pq
            return list(pq.ParquetFile(p).schema_arrow.names)
        except ImportError:
            import pandas as pd
            return list(pd.read_parquet(p).columns)
    import pandas as pd
    return list(pd.read_csv(p, nrows=0).columns)


def check_input(path) -> list[str]:
    """Проверка файла и схемы до начала прогона. Возвращает колонки, которые будем читать."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"Входной файл не найден: {p}")
    if p.stat().st_size == 0:
        raise InputError(f"Входной файл пуст: {p}")
    if not (_is_parquet(p) or p.name.endswith((".csv", ".csv.gz"))):
        raise InputError(f"Неподдерживаемый формат {p.name}: нужен .parquet или .csv")
    try:
        names = _columns(p)
    except Exception as e:  # битый parquet/csv
        raise InputError(f"Не удалось прочитать схему {p}: {e}") from e
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    if missing:
        raise InputError(f"Во входе нет обязательных колонок {missing}; есть: {names}")
    return REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in names]


def norm_sku(v):
    if v is None:
        return None
    try:
        f = float(v)
        if f != f:
            return None
        return int(f)
    except (TypeError, ValueError):
        try:
            return int(str(v).strip())
        except (TypeError, ValueError):
            return None


def iter_cards(path, batch_size: int = 512, sku_ids=None):
    """Батчи словарей {sku_id, title, description[, category_id, category_name, seller_attributes]}.
    sku_ids — множество id (любых типов: int/str/float), которыми ограничить чтение."""
    cols = check_input(path)
    p = Path(path)
    wanted = {norm_sku(x) for x in sku_ids} if sku_ids else None

    def emit(records):
        out = []
        for r in records:
            sku = norm_sku(r.get("sku_id"))
            if sku is None or (wanted is not None and sku not in wanted):
                continue
            r["sku_id"] = sku
            out.append(r)
        return out

    if _is_parquet(p):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None
        if pq is not None:
            for b in pq.ParquetFile(p).iter_batches(batch_size=batch_size, columns=cols):
                chunk = emit(b.to_pylist())
                if chunk:
                    yield chunk
            return
        import pandas as pd
        df = pd.read_parquet(p, columns=cols)
        for i in range(0, len(df), batch_size):
            chunk = emit(df.iloc[i:i + batch_size].to_dict("records"))
            if chunk:
                yield chunk
        return
    import pandas as pd
    for df in pd.read_csv(p, usecols=cols, chunksize=batch_size, dtype=str, keep_default_na=False):
        chunk = emit(df.to_dict("records"))
        if chunk:
            yield chunk


def read_sku_ids(path) -> set[int]:
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            v = norm_sku(line.strip().split(",")[0])
            if v is not None:
                ids.add(v)
    return ids


class CsvWriter:
    """with CsvWriter(path, fields) as w: w.write(row). Лишние ключи игнорируются, недостающие — пусто."""

    def __init__(self, path, fields=OUTPUT_SCHEMA):
        self.path = str(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        opener = gzip.open if self.path.endswith(".gz") else open
        self._f = opener(self.path, "wt", encoding="utf-8", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=list(fields), extrasaction="ignore", restval="")
        self._w.writeheader()
        self.rows = 0

    def write(self, row: dict) -> None:
        self._w.writerow(row)
        self.rows += 1

    def write_many(self, rows) -> int:
        n = 0
        for r in rows:
            self.write(r)
            n += 1
        return n

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def is_queue_row(r: dict) -> bool:
    """В очередь ручной проверки: manual, missing и отклонённые ОБЯЗАТЕЛЬНЫЕ атрибуты."""
    st = r.get("status")
    return st in QUEUE_STATUSES or (st == STATUS_REJECTED and bool(r.get("required")))


def queue_row(r: dict) -> dict:
    q = dict(r)
    q["candidate_value"] = r.get("normalized_value", "")
    q["required"] = int(bool(r.get("required")))
    return q


def write_records(path, records, fields=OUTPUT_SCHEMA) -> int:
    with CsvWriter(path, fields) as w:
        return w.write_many(records)


def write_manual_queue(path, records) -> int:
    rows = sorted((queue_row(r) for r in records if is_queue_row(r)),
                  key=lambda q: (-float(q.get("priority") or 0), -q["required"], str(q.get("sku_id"))))
    with CsvWriter(path, QUEUE_SCHEMA) as w:
        return w.write_many(rows)
