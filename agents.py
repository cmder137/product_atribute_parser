"""Two cooperating agents for smartphone and laptop attributes."""
import re

from attrx.colors import find_colors
from attrx.extract import extract_card_full
from attrx.normalize import norm_value
from attrx.rules import parse_seller_attributes
from attrx.textclean import clean
from model_client import ModelError

CATEGORY = {"761": "Смартфоны", "914": "Смартфоны", "987": "Ноутбуки"}
ACCESSORY = re.compile(r"\b(?:чехл\w*|чехол\w*|сумк\w*|кабел\w*)\b", re.I)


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
        proposed = {r["attribute"]: {"value": r["normalized_value"], "evidence": r["source_span"]}
                    for r in rows if r["reason"] == "llm_proposal"}
        if not proposed:
            return rows
        verdict = model.ask(
            'Ты проверяешь принадлежность значения основному устройству, единицы и отрицания. '
            'Перечисли только полностью подтверждённые поля: {"supported":["название поля"]}.',
            {"sources": sources, "proposals": proposed})
        supported = verdict.get("supported", [])
        if not isinstance(supported, list):
            supported = []
        return [{**r, "reason": "llm_supported" if r["attribute"] in supported else "semantic_doubt"}
                if r["attribute"] in proposed else r for r in rows]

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


def process_card(card, model=None):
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

    if pending:
        trace.append("Контролёр запросил уточнение: " + ", ".join(pending))
        if model and model.available:
            try:
                items = parser.clarify(card, pending, model).get("items")
                if not isinstance(items, list):
                    raise ModelError("Неверный формат списка предложений.")
                found = {i["attribute"]: i for i in items if isinstance(i, dict)
                         and isinstance(i.get("attribute"), str) and i["attribute"] in pending}
                rows = [reviewer.assess_reply(r, found.get(r["attribute"]), sources) for r in rows]
                rows = reviewer.check_meaning(rows, sources, model)
                trace.append("Повторная проверка цитат после ответа модели")
            except ModelError as exc:
                trace.append(str(exc))
    return rows, trace

