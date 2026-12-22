"""Local import, review and read-only analytics for electronics catalogs."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3

import pandas as pd

from agents import CATEGORY, process_card


def read_cards(content, filename):
    if filename.lower().endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(content))
    else:
        df = pd.read_csv(io.BytesIO(content), dtype=str, sep=None, engine="python",
                         keep_default_na=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    if not {"sku_id", "title"} <= set(df.columns):
        raise ValueError("Обязательные колонки: sku_id и title.")
    if df.empty:
        raise ValueError("Файл пуст.")
    df = df.fillna("")
    df["sku_id"] = df.sku_id.astype(str).str.strip()
    if df.sku_id.duplicated().any() or (df.sku_id == "").any() or (df.title.astype(str).str.strip() == "").any():
        raise ValueError("Нужны уникальные непустые sku_id и непустые названия.")
    for card in df.to_dict("records"):
        cat = str(card.get("category_id", ""))
        card["category_name"] = card.get("category_name") or CATEGORY.get(cat, "")
        if not card["category_name"]:
            title = str(card["title"]).lower()
            if "ноутбук" in title:
                card["category_name"] = "Ноутбуки"
            elif "смартфон" in title or "iphone" in title:
                card["category_name"] = "Смартфоны"
        yield card


def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS imports (
            id INTEGER PRIMARY KEY, fingerprint TEXT UNIQUE, name TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS cards (
            batch INTEGER REFERENCES imports, sku TEXT, title TEXT, supplier TEXT, category TEXT,
            trace TEXT, source TEXT, PRIMARY KEY (batch,sku));
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY, batch INTEGER, sku TEXT, attribute TEXT, proposed TEXT,
            confidence REAL, source_field TEXT, evidence TEXT, initial_status TEXT, reason TEXT,
            decision TEXT, final_value TEXT, UNIQUE(batch,sku,attribute),
            FOREIGN KEY (batch,sku) REFERENCES cards(batch,sku));
    """)
    return db


def import_cards(db, content, filename, model=None, extractor=None):
    mode = ("semantic-review-v2", model.name, model.endpoint) if model and model.available else "rules"
    if extractor and extractor.available:
        mode = (mode, "local-qwen", extractor.fingerprint)
    digest = hashlib.sha256(content + json.dumps(mode).encode()).hexdigest()
    existing = db.execute("SELECT id FROM imports WHERE fingerprint=?", (digest,)).fetchone()
    if existing:
        return existing[0]
    with db:
        batch = db.execute("INSERT OR IGNORE INTO imports(fingerprint,name) VALUES(?,?)",
                           (digest, filename))
        if not batch.rowcount:
            return db.execute("SELECT id FROM imports WHERE fingerprint=?", (digest,)).fetchone()[0]
        batch_id = batch.lastrowid
        for card in read_cards(content, filename):
            rows, trace = process_card(card, model, extractor)
            sku = card["sku_id"]
            db.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?)",
                       (batch_id, sku, card["title"], card.get("supplier") or "Не указан",
                        card["category_name"], json.dumps(trace, ensure_ascii=False),
                        json.dumps(card, ensure_ascii=False, default=str)))
            db.executemany("""INSERT INTO results
                (batch,sku,attribute,proposed,confidence,source_field,evidence,initial_status,reason,final_value)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                [(batch_id, sku, r["attribute"], r["normalized_value"], r["confidence"],
                  r["source_field"], r["source_span"], r["status"], r["reason"],
                  r["normalized_value"] if r["status"] == "auto" else "") for r in rows])
    return batch_id


def report(db, batch):
    return pd.read_sql_query("""SELECT r.*, c.title, c.supplier, c.category FROM results r
        JOIN cards c USING(batch,sku) WHERE batch=? ORDER BY r.id""", db, params=[batch])


def review(db, row_id, decision, value):
    if decision not in {"confirmed", "corrected", "skipped"}:
        raise ValueError("Неизвестное действие.")
    with db:
        row = db.execute("SELECT proposed FROM results WHERE id=?", (row_id,)).fetchone()
        if not row:
            raise ValueError("Строка отсутствует.")
        final = {"confirmed": row[0], "corrected": value.strip(), "skipped": ""}[decision]
        if decision != "skipped" and not final:
            raise ValueError("Введите значение или оставьте поле пустым через «Пропустить».")
        updated = db.execute("""UPDATE results SET decision=?, final_value=?
            WHERE id=? AND decision IS NULL AND initial_status!='auto'""", (decision, final, row_id))
        if not updated.rowcount:
            raise ValueError("Строка уже обработана. Обновите очередь.")


def pending(frame):
    return frame[(frame.initial_status != "auto") & frame.decision.isna()]


def summary(frame):
    queued = pending(frame)
    return {"Карточек": int(frame.sku.nunique()), "Атрибутов": len(frame),
            "Принято автоматически": int((frame.initial_status == "auto").sum()),
            "Передано на проверку": int((frame.initial_status != "auto").sum()),
            "Осталось проверить": len(queued), "Карточек в очереди": int(queued.sku.nunique()),
            "Решений менеджера": int(frame.decision.notna().sum())}
