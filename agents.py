"""Two cooperating agents for smartphone and laptop attributes."""
import re

from attrx.colors import find_colors
from attrx.config import kind_of
from attrx.extract import extract_card_full
from attrx.normalize import norm_value
from attrx.numeric import NUMERIC_ATTRS, canonicalize_raw, find_numeric
from attrx.rules import parse_seller_attributes
from attrx.textclean import clean
from model_client import ModelError

CATEGORY = {"761": "Смартфоны", "914": "Смартфоны", "987": "Ноутбуки"}
ACCESSORY = re.compile(r"\b(?:чехл\w*|чехол\w*|сумк\w*|кабел\w*)\b", re.I)
TRAINED_ATTRIBUTES = {"бренд", "модель", "цвет", "процессор", *NUMERIC_ATTRS}


def fields(card):
    pairs = parse_seller_attributes(card.get("seller_attributes"))
    return {"title": clean(card.get("title")), "description": clean(card.get("description")),
            "seller_attributes": "\n".join(f"{k}: {v}" for k, v in pairs)}


class ParsingAgent:
    def propose(self, card):
        cat = str(card.get("category_id", ""))
        result = extract_card_full(card["sku_id"], card.get("title"), card.get("description"),
                                   card.get("seller_attributes"), cat,
                                   card.get("category_name") or CATEGORY.get(cat), mode="rules")
        return result.rows + result.missing

    def search_device_color(self, sources):
        candidates = []
        for field, source in sources.items():
            for clause in re.split(r"[.!?;\n]", source):
                if ACCESSORY.search(clause) or not re.search(r"цвет корпуса|цвет\s*:", clause, re.I):
                    continue
                for color, start, end in find_colors(clause):
                    candidates.append((color, field, clause[start:end], clause.strip()))
        return candidates

    def clarify(self, card, requests, model):
        # One clarification round for all unresolved fields of a card.
        return model.ask(
            'Проверь только запрошенные поля основного устройства. Для каждого найденного значения '
            'верни {"items":[{"attribute":"...", "source_field":"title или description или seller_attributes", '
            '"raw_value":"дословное значение","source_span":"дословная цитата с контекстом"}]}. '
            'Пропусти поля без явного подтверждения. Учитывай аксессуары и отрицания.',
            {"fields": fields(card), "requests": requests})


class QualityAgent:
    def inspect(self, row, sources):
        if not row["source_span"]:
            return row
        field = row["source_field"]
        source = sources.get(field, "")
        span = row["source_span"]
        if span.casefold() not in source.casefold():
            return {**row, "status": "manual", "reason": "unconfirmed_source"}
        if row["attribute"] == "цвет":
            clauses = [c for c in re.split(r"[.!?;\n]", source) if span.casefold() in c.casefold()]
            if any(ACCESSORY.search(c) for c in clauses):
                return {**row, "status": "manual", "reason": "accessory_context"}
        return row

    def check_meaning(self, rows, sources, model):
        proposed = {r["attribute"]: {"value": r["normalized_value"], "field": r["source_field"],
                                     "evidence": r["source_span"], "status": r["status"]}
                    for r in rows if r["normalized_value"] and r["source_span"]
                    and r["reason"] not in {"conflict", "accessory_context", "unconfirmed_source"}}
        if not proposed:
            return rows, []
        verdict = model.ask(
            'Ты агент проверки. Проверь каждое предложение по всем исходным полям: принадлежность основному '
            'устройству, цитату, единицы, отрицания, сравнения с другими моделями, виртуальную память, '
            'аксессуары и противоречия. Не используй внешние знания. Верни '
            '{"supported":["название поля"],"doubt":[{"attribute":"название поля","reason":"краткое объяснение"}]}. '
            'Отнеси каждый предложенный атрибут ровно к одному списку. Используй только переданные атрибуты.',
            {"sources": sources, "proposals": proposed})
        supported, doubt = verdict.get("supported"), verdict.get("doubt")
        if not isinstance(supported, list) or not isinstance(doubt, list):
            raise ModelError("Неверный формат ответа агента проверки.")
        confirmed = {a for a in supported if isinstance(a, str) and a in proposed}
        concerns = {item["attribute"]: item["reason"][:300] for item in doubt if isinstance(item, dict)
                    and isinstance(item.get("attribute"), str) and item["attribute"] in proposed
                    and isinstance(item.get("reason"), str) and item["reason"].strip()}
        if confirmed & concerns.keys() or confirmed | concerns.keys() != proposed.keys():
            raise ModelError("Агент проверки не дал однозначный ответ по всем предложениям.")
        revised = []
        for row in rows:
            attr = row["attribute"]
            if attr in concerns:
                row = {**row, "status": "manual", "reason": "semantic_doubt"}
            elif attr in confirmed and row["reason"] == "llm_proposal":
                row = {**row, "reason": "llm_supported"}
            elif attr in confirmed and row["reason"] == "local_proposal":
                row = {**row, "reason": "local_supported"}
            revised.append(row)
        notes = [f"ИИ: {attr} — {reason}" for attr, reason in concerns.items()]
        notes.append(f"ИИ-проверка: подтверждено {len(confirmed)}, сомнений {len(concerns)}.")
        return revised, notes

    def assess_reply(self, row, item, sources):
        # A model may locate evidence; a manager decides previously ambiguous fields.
        if row["reason"] == "conflict" or not isinstance(item, dict):
            return row
        field, raw, span = (item.get(k) for k in ("source_field", "raw_value", "source_span"))
        if not all(isinstance(s, str) and s.strip() for s in (field, raw, span)):
            return row
        if span not in sources.get(field, "") or raw not in span:
            return row
        value = norm_value(row["attribute"], raw)
        if not value:
            return row
        revised = {**row, "normalized_value": value, "raw_value": raw, "source_field": field,
                   "source_span": span, "method": "llm", "status": "manual", "reason": "llm_proposal",
                   "confidence": 0.0}
        return self.inspect(revised, sources)

    def assess_local(self, row, prediction, sources, category):
        """Only traceable local proposals can reach the human review queue."""
        attr = row["attribute"]
        if row["status"] == "auto" or row["reason"] == "conflict":
            return row, None
        status = prediction.get("status")
        evidence = prediction.get("evidence")
        if status == "missing" and prediction.get("value") is None and evidence == []:
            return row, f"Qwen: {attr} — значение не найдено."
        if not isinstance(evidence, list) or not evidence or not all(
                isinstance(e, dict) and isinstance(e.get("field"), str)
                and isinstance(e.get("quote"), str) and e["quote"].strip()
                and e["quote"] in sources.get(e["field"], "") for e in evidence):
            return row, f"Qwen: {attr} — отклонена неподтверждённая цитата."
        if status == "conflict" and prediction.get("value") is None:
            if len({(e["field"], e["quote"]) for e in evidence}) >= 2:
                quotes = " / ".join(e["quote"] for e in evidence[:2])
                return {**row, "status": "manual", "reason": "local_disagreement"}, f"Qwen: {attr} — возможный конфликт: {quotes}"
            return row, f"Qwen: {attr} — недостаточно цитат для конфликта."
        value = prediction.get("value")
        if status != "found" or not isinstance(value, str) or not value.strip():
            return row, f"Qwen: {attr} — некорректный ответ."
        value = norm_value(attr, value)
        if not value:
            return row, f"Qwen: {attr} — пустое нормализованное значение."
        for e in evidence:
            quote = e["quote"]
            if attr in NUMERIC_ATTRS:
                canonical = canonicalize_raw(attr, value)
                supported = bool(canonical and (canonicalize_raw(attr, quote) == canonical or any(
                    hit.attribute == attr and hit.value == canonical
                    for hit in find_numeric(quote, kind_of(category)))))
            elif attr == "цвет":
                supported = any(color == value for color, _, _ in find_colors(quote))
            else:
                supported = value.casefold() in quote.casefold()
            if not supported:
                continue
            if row["normalized_value"] and row["normalized_value"].casefold() != value.casefold():
                return {**row, "status": "manual", "reason": "local_disagreement"}, (
                    f"Qwen: {attr} — предложено {value}; правило: {row['normalized_value']}. Цитата: {quote}")
            revised = {**row, "normalized_value": value, "raw_value": quote, "source_field": e["field"],
                       "source_span": quote, "method": "local_qwen", "status": "manual",
                       "reason": "local_proposal", "confidence": 0.0}
            return self.inspect(revised, sources), f"Qwen: {attr} — предложено {value}."
        return row, f"Qwen: {attr} — значение не согласуется с цитатой."


def process_card(card, model=None, extractor=None, requested_attribute=None):
    parser, reviewer = ParsingAgent(), QualityAgent()
    sources = fields(card)
    proposals = parser.propose(card)
    rows = [reviewer.inspect(r, sources) for r in proposals]
    pending = {r["attribute"]: r["reason"] for r in rows if r["status"] != "auto" and r["required"]}
    trace = ["Извлечение по правилам", "Проверка источников, контекста и конфликтов"]
    if "цвет" in pending and pending["цвет"] != "conflict":
        candidates = parser.search_device_color(sources)
        if len({c[0] for c in candidates}) == 1:
            color, field, raw, context = candidates[0]
            row = next(r for r in rows if r["attribute"] == "цвет")
            # Retain explicit conflicts and negations for human review.
            if not re.search(r"\bне\b", context, re.I) and (
                    not row["normalized_value"] or row["normalized_value"] == color or
                    row["reason"] == "accessory_context"):
                revised = reviewer.inspect({**row, "normalized_value": color, "raw_value": raw,
                    "source_field": field, "source_span": context, "status": "auto",
                    "reason": "explicit_device_color", "method": "context_retry", "confidence": 0.85}, sources)
                rows[rows.index(row)] = revised
                trace.append("Контролёр запросил цвет корпуса. Агент нашёл явное указание: " + context)
                if revised["status"] == "auto":
                    del pending["цвет"]

    if extractor and extractor.available:
        category = card.get("category_name") or CATEGORY.get(str(card.get("category_id")), "")
        for i, row in enumerate(rows):
            attr = row["attribute"]
            if (row["status"] == "auto" or row["reason"] == "conflict" or attr not in TRAINED_ATTRIBUTES
                    or (attr != requested_attribute if requested_attribute else attr not in pending)):
                continue
            try:
                prediction = extractor.predict(category, sources, attr)
                rows[i], note = reviewer.assess_local(row, prediction, sources, category)
                if note:
                    trace.append(note)
                if rows[i]["reason"] in {"local_proposal", "local_disagreement"}:
                    pending.pop(attr, None)
            except ModelError as exc:
                trace.append(str(exc))
                break
    if pending:
        trace.append("Контролёр запросил уточнение: " + ", ".join(pending))
    if model and model.available:
        try:
            if pending:
                items = parser.clarify(card, pending, model).get("items")
                if not isinstance(items, list):
                    raise ModelError("Неверный формат списка предложений.")
                found = {i["attribute"]: i for i in items if isinstance(i, dict)
                         and isinstance(i.get("attribute"), str) and i["attribute"] in pending}
                rows = [reviewer.assess_reply(r, found.get(r["attribute"]), sources) for r in rows]
            rows, notes = reviewer.check_meaning(rows, sources, model)
            trace.extend(notes)
            trace.append("Повторная проверка цитат и контекста после ответа модели")
        except ModelError as exc:
            trace.append(str(exc))
    return rows, trace

