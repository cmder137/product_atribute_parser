"""Evaluate a requested attribute using the same task definition for rules and models."""
import argparse
import json
from hashlib import sha256
from tempfile import NamedTemporaryFile
import time
from collections import Counter
from pathlib import Path

from agents import process_card
from training.corpus import DATA, SYSTEM, read_lines, write_json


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
    statuses = ("found", "missing", "conflict")
    confusion = {status: Counter() for status in statuses}
    errors = []
    for row, pred in zip(rows, predictions, strict=True):
        gold = row["target"]
        counts["total"] += 1
        correct_status = pred.get("status") == gold["status"]
        predicted = pred.get("status")
        confusion[gold["status"]][predicted if predicted in statuses else "invalid"] += 1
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
        exact = bool(valid) and correct_status and pred.get("value") == gold["value"] and spans_match
        counts["strict_answer_ok"] += exact
        if not exact:
            errors.append({"sku": row["sku"], "attribute": row["input"]["attribute"],
                           "expected": gold, "prediction": pred})
    def ratio(a, b):
        return round(a / b, 4) if b else None
    per_status = {}
    for status in statuses:
        tp = confusion[status][status]
        actual = sum(confusion[status].values())
        predicted = sum(c[status] for c in confusion.values())
        per_status[status] = {"support": actual, "precision": ratio(tp, predicted),
                              "recall": ratio(tp, actual), "f1": ratio(2 * tp, actual + predicted)}
    f1s = [v["f1"] or 0.0 for v in per_status.values()]
    return {"counts": dict(counts), "status_accuracy": ratio(counts["status_ok"], len(rows)),
            "per_status": per_status, "status_macro_f1": round(sum(f1s) / len(f1s), 4),
            "status_confusion": {status: dict(c) for status, c in confusion.items()},
            "schema_valid_rate": ratio(counts["valid_schema"], len(rows)),
            "json_object_rate": ratio(counts["json_objects"], len(rows)),
            "unsupported_found_rate": ratio(counts["unsupported_found"], counts["predicted_found"]),
            "value_precision": ratio(counts["matched_values"], counts["predicted_found"]),
            "value_recall": ratio(counts["matched_values"], counts["expected_found"]),
            "value_f1": ratio(2 * counts["matched_values"], counts["predicted_found"] + counts["expected_found"]),
            "strict_answer_accuracy": ratio(counts["strict_answer_ok"], len(rows)), "errors": errors}


def detailed_score(rows, predictions):
    result = score(rows, predictions)
    result["by_origin"] = {}
    for origin in sorted({r["origin"] for r in rows}):
        subset = [(r, p) for r, p in zip(rows, predictions, strict=True) if r["origin"] == origin]
        metrics = score([r for r, _ in subset], [p for _, p in subset])
        metrics.pop("errors")
        result["by_origin"][origin] = metrics
    return result


def evaluation_rows(split):
    return [r for r in read_lines(DATA / f"sft/{split}.jsonl") if r["origin"] != "weak_title"]


def baseline(rows, output, profile, evaluate_one):
    # Each completed observation survives interruption. A changed profile or input has its own cache key.
    partial = output / "partial"
    partial.mkdir(exist_ok=True)
    observations = []
    for i, row in enumerate(rows, 1):
        signature = json.dumps([profile, SYSTEM, row], sort_keys=True, ensure_ascii=False).encode()
        path = partial / (sha256(signature).hexdigest() + ".json")
        if path.exists():
            observation = json.loads(path.read_text(encoding="utf8"))
        else:
            observation = evaluate_one(row)
            with NamedTemporaryFile(mode="w", encoding="utf8", dir=partial, delete=False) as temp:
                json.dump(observation, temp, ensure_ascii=False)
            Path(temp.name).replace(path)
        observations.append(observation)
        print(f"Validation {i}/{len(rows)}", flush=True)
    predictions = [o["predictions"][0] for o in observations]
    result = {
        **profile, "validation_examples": len(rows), "examples": [[r["sku"], r["input"]["attribute"]] for r in rows],
        "seconds": round(sum(o["seconds"] for o in observations), 2),
        "validation_loss": sum(o["validation_loss"] for o in observations) / len(rows),
        **detailed_score(rows, predictions), "predictions": predictions}
    write_json(output / "report.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    validation = evaluation_rows(args.split)
    start = time.monotonic()
    result = detailed_score(validation, list(map(rules, validation)))
    result["split"] = args.split
    result["seconds"] = round(time.monotonic() - start, 3)
    write_json(args.output or Path(f"local/rules-{args.split}.json"), result)
