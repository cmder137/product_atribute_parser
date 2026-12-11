"""Evaluate a requested attribute using the same task definition for rules and models."""
import argparse
import time
from collections import Counter
from pathlib import Path

from agents import process_card
from training.corpus import DATA, read_lines, write_json


def rules(row):
    inp = row["input"]
    rows, _ = process_card({**inp, "sku_id": row["sku"], "category_name": inp["category"]})
    result = next((r for r in rows if r["attribute"] == inp["attribute"]), {})
    if result.get("reason") == "conflict":
        return {"status": "conflict", "value": None, "evidence": []}
    if not result.get("normalized_value"):
        return {"status": "missing", "value": None, "evidence": []}
    return {"status": "found", "value": result["normalized_value"],
            "evidence": [{"field": result["source_field"], "quote": result["source_span"]}]}


def score(rows, predictions):
    counts = Counter()
    errors = []
    for row, pred in zip(rows, predictions, strict=True):
        gold = row["target"]
        counts["total"] += 1
        correct_status = pred.get("status") == gold["status"]
        counts["status_ok"] += correct_status
        found = pred.get("status") == "found"
        expected = gold["status"] == "found"
        match = found and expected and pred.get("value") == gold["value"]
        counts["predicted_found"] += found
        counts["expected_found"] += expected
        counts["matched_values"] += match
        counts["missing_total"] += gold["status"] == "missing"
        counts["conflict_total"] += gold["status"] == "conflict"
        counts["missing_ok"] += correct_status and gold["status"] == "missing"
        counts["conflict_ok"] += correct_status and gold["status"] == "conflict"
        # Strict reference span agreement. Alternative correct spans may score lower.
        evidence = pred.get("evidence")
        fields = ("title", "description", "seller_attributes")
        structure = isinstance(evidence, list) and all(
            isinstance(e, dict) and e.get("field") in fields and isinstance(e.get("quote"), str)
            and bool(e["quote"]) for e in evidence)
        valid = (set(pred) == {"status", "value", "evidence"} and structure and
                 ((found and isinstance(pred["value"], str) and bool(pred["value"]) and bool(evidence))
                  or (pred["status"] == "missing" and pred["value"] is None and evidence == [])
                  or (pred["status"] == "conflict" and pred["value"] is None and len(evidence) >= 2)))
        counts["valid_schema"] += bool(valid)
        counts["json_objects"] += "invalid_output" not in pred
        counts["unsupported_found"] += found and not (structure and evidence and all(
            e["quote"] in row["input"][e["field"]] for e in evidence))
        spans_match = isinstance(evidence, list) and len(evidence) == len(gold["evidence"]) and all(
            e in evidence for e in gold["evidence"])
        exact = correct_status and pred.get("value") == gold["value"] and spans_match
        counts["strict_answer_ok"] += exact
        if not exact:
            errors.append({"sku": row["sku"], "attribute": row["input"]["attribute"],
                           "expected": gold, "prediction": pred})
    def ratio(a, b):
        return round(a / b, 4) if b else None
    return {"counts": dict(counts), "status_accuracy": ratio(counts["status_ok"], len(rows)),
            "schema_valid_rate": ratio(counts["valid_schema"], len(rows)),
            "json_object_rate": ratio(counts["json_objects"], len(rows)),
            "unsupported_found_rate": ratio(counts["unsupported_found"], counts["predicted_found"]),
            "value_precision": ratio(counts["matched_values"], counts["predicted_found"]),
            "value_recall": ratio(counts["matched_values"], counts["expected_found"]),
            "value_f1": ratio(2 * counts["matched_values"], counts["predicted_found"] + counts["expected_found"]),
            "strict_answer_accuracy": ratio(counts["strict_answer_ok"], len(rows)), "errors": errors}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("training/results/rules-validation.json"))
    args = ap.parse_args()
    validation = [r for r in read_lines(DATA / "sft/validation.jsonl") if r["origin"] != "weak_title"]
    start = time.monotonic()
    result = score(validation, map(rules, validation))
    result["seconds"] = round(time.monotonic() - start, 3)
    write_json(args.output, result)
