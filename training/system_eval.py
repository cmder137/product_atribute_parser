"""Evaluate the actual catalog pipeline on the frozen, explicitly labelled holdout."""
import argparse
from collections import Counter
from contextlib import closing
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from time import monotonic

from agents import process_card
from assistant_agent import answer, explain
from catalog import connect, import_cards, pending, report, review, summary
from local_extractor import LocalExtractor
from model_client import ModelError
from training.corpus import DATA, ROOT, write_json
from training.evaluate import detailed_score, evaluation_rows

ARCHIVE = ROOT / "training/results/full-5070"
DEFAULT_OUTPUT = ROOT / "local/system-benchmark"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    rows = evaluation_rows("test")
    profile = {"test_sha256": sha256((DATA / "sft/test.jsonl").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "adapter_sha256": LocalExtractor().fingerprint,
               "examples": [[r["sku"], r["input"]["attribute"]] for r in rows],
               "agents_sha256": sha256((ROOT / "agents.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    path = output / "protocol.json"
    if path.exists() and read_json(path) != profile:
        raise ValueError("Данные или код эксперимента изменились. Выберите новый каталог.")
    write_json(path, profile)
    return rows


class CachedExtractor:
    def __init__(self, output, live=None):
        self.output = output / "local-predictions"
        self.output.mkdir(exist_ok=True)
        self.live = live
        self.available = True
        self.fingerprint = LocalExtractor().fingerprint
        self.observations = []

    def predict(self, category, sources, attribute):
        inp = {"category": category, **sources, "attribute": attribute}
        signature = sha256(json.dumps(inp, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = self.output / f"{signature}.json"
        if path.exists():
            observation = read_json(path)
        else:
            if self.live is None:
                raise RuntimeError("Не найден сохранённый локальный ответ для этого входа.")
            start = monotonic()
            prediction = self.live.predict(category, sources, attribute)
            observation = {"input": inp, "prediction": prediction, "seconds": round(monotonic() - start, 3)}
            write_json(path, observation)
        self.observations.append(observation)
        return observation["prediction"]


class MeasuredModel:
    def __init__(self, model):
        self.model = model
        self.available = model.available
        self.endpoint, self.name = model.endpoint, model.name
        self.calls = []

    def ask(self, instruction, data):
        start = monotonic()
        call = {"purpose": "review" if "proposals" in data else
                "clarify" if "requests" in data else "assistant",
                "input_chars": len(instruction) + len(json.dumps(data, ensure_ascii=False))}
        try:
            result = self.model.ask(instruction, data)
            call["ok"] = True
            call["output_chars"] = len(json.dumps(result, ensure_ascii=False))
            return result
        except ModelError as exc:
            call.update(ok=False, error=str(exc))
            raise
        finally:
            call["seconds"] = round(monotonic() - start, 3)
            self.calls.append(call)


def candidate(row):
    if row.get("reason") == "conflict":
        return {"status": "conflict", "value": None, "evidence": []}
    if not row.get("normalized_value"):
        return {"status": "missing", "value": None, "evidence": []}
    return {"status": "found", "value": row["normalized_value"],
            "evidence": [{"field": row["source_field"], "quote": row["source_span"]}]}


def observe(example, extractor=None, model=None):
    inp = example["input"]
    card = {**inp, "sku_id": example["sku"], "category_name": inp["category"]}
    if extractor:
        extractor.observations.clear()
    measured = MeasuredModel(model) if model else None
    start = monotonic()
    rows, trace = process_card(card, measured, extractor, requested_attribute=inp["attribute"])
    elapsed = monotonic() - start
    if measured and any(not call["ok"] for call in measured.calls):
        raise ModelError(next(call["error"] for call in measured.calls if not call["ok"]))
    if extractor and extractor.live and extractor.live.failed:
        raise ModelError("Локальная модель недоступна; эксперимент можно продолжить повторным запуском.")
    row = next((r for r in rows if r["attribute"] == inp["attribute"]), {})
    local = list(extractor.observations) if extractor else []
    return {"sku": example["sku"], "attribute": inp["attribute"], "prediction": candidate(row),
            "initial_status": row.get("status", "missing"), "reason": row.get("reason", "not_found"),
            "method": row.get("method", "none"), "trace": trace,
            "local_calls": len(local), "local_seconds": round(sum(o["seconds"] for o in local), 3),
            "cloud_calls": measured.calls if measured else [],
            "elapsed_seconds": round(elapsed, 3)}


def summarize(rows, observations, *, replay=False):
    predictions = [o["prediction"] for o in observations]
    metrics = detailed_score(rows, predictions)
    automatic = [(r, o) for r, o in zip(rows, observations, strict=True) if o["initial_status"] == "auto"]
    correct_auto = sum(r["target"]["status"] == "found" and
                       r["target"]["value"] == o["prediction"]["value"] for r, o in automatic)
    reviewed = [(r, o) for r, o in zip(rows, observations, strict=True) if o["initial_status"] != "auto"]
    calls = [call for o in observations for call in o["cloud_calls"]]
    metrics["workflow"] = {
        "auto": len(automatic), "correct_auto": correct_auto, "incorrect_auto": len(automatic) - correct_auto,
        "auto_precision": round(correct_auto / len(automatic), 4) if automatic else None,
        "manual": len(reviewed), "manual_fraction": round(len(reviewed) / len(rows), 4),
        "correct_value_in_queue": sum(r["target"]["status"] == "found" and
                                      r["target"]["value"] == o["prediction"]["value"] for r, o in reviewed),
        "reasons": dict(Counter(o["reason"] for _, o in reviewed)),
        "local_calls": sum(o["local_calls"] for o in observations),
        "local_seconds": round(sum(o["local_seconds"] for o in observations), 3),
        "cloud_calls": len(calls), "cloud_seconds": round(sum(c["seconds"] for c in calls), 3),
        "cloud_input_chars": sum(c["input_chars"] for c in calls),
        "cloud_output_chars": sum(c.get("output_chars", 0) for c in calls),
        "semantic_checks_completed": sum(any(t.startswith("ИИ-проверка:") for t in o["trace"]) for o in observations),
        "semantic_checks_invalid": sum(any("Агент проверки не дал" in t or
                                          "Неверный формат ответа агента проверки" in t for t in o["trace"])
                                       for o in observations),
        "elapsed_seconds": round(sum(o["elapsed_seconds"] for o in observations), 3),
        "local_replayed": replay}
    if replay:
        metrics["workflow"]["estimated_serial_seconds"] = round(
            metrics["workflow"]["elapsed_seconds"] + metrics["workflow"]["local_seconds"], 3)
    metrics["observations"] = observations
    return metrics


def run_stage(rows, output, stage, extractor=None, model=None, progress=print):
    directory = output / stage
    directory.mkdir(exist_ok=True)
    observations = []
    for i, row in enumerate(rows, 1):
        path = directory / f"{i:03d}.json"
        if path.exists():
            result = read_json(path)
        else:
            result = observe(row, extractor, model)
            write_json(path, result)
        observations.append(result)
        progress(f"{stage}: {i}/{len(rows)}")
    result = summarize(rows, observations, replay=bool(extractor and extractor.live is None))
    if model:
        public_name = model.name[6:].partition("/")[2] if model.name.startswith("gpt://") else model.name
        result["cloud"] = {"endpoint": model.endpoint, "model": public_name}
    write_json(output / f"{stage}.json", result)
    return result


def offline(output=DEFAULT_OUTPUT, progress=print):
    rows = prepare(output)
    run_stage(rows, output, "rules", progress=progress)
    with LocalExtractor() as live:
        if not live.available:
            raise ModelError("Не найдено окружение локальной Qwen.")
        run_stage(rows, output, "rules-local", CachedExtractor(output, live), progress=progress)
    if not (output / "workflow-local.json").is_file():
        workflow(None, output, progress)


def cloud(model, output=DEFAULT_OUTPUT, progress=print):
    rows = prepare(output)
    if not (output / "rules-local.json").is_file():
        raise ValueError("Сначала завершите локальный эксперимент.")
    if not model.available:
        raise ModelError("Подключите LLM в настройках.")
    profile = {"endpoint": model.endpoint, "model": model.name}
    path = output / "cloud-profile.json"
    if path.exists() and read_json(path) != profile:
        raise ValueError("Для другой облачной модели нужен новый эксперимент.")
    write_json(path, profile)
    result = run_stage(rows, output, "rules-local-cloud", CachedExtractor(output), model, progress)
    if not (output / "workflow.json").is_file():
        workflow(model, output, progress)
    return result


def workflow(model, output, progress=print):
    """Exercise import, both agents, manager review, reporting and export in an isolated DB."""
    cards = [
        {"sku_id": "SYS-01", "title": "Смартфон Xiaomi Redmi Note 12 8/256 ГБ",
         "description": "Экран 6,5 дюйма. Аккумулятор 5000 мАч. Упаковка белая. Телефон выполнен в черном цвете.",
         "seller_attributes": "", "category_name": "Смартфоны", "supplier": "Поставщик А"},
        {"sku_id": "SYS-02", "title": "Смартфон Samsung Galaxy S24 8/256 ГБ черный",
         "description": "Экран 6,2 дюйма. Аккумулятор 4000 мАч.", "seller_attributes": "Цвет: белый",
         "category_name": "Смартфоны", "supplier": "Поставщик Б"},
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(cards[0]))
    writer.writeheader()
    writer.writerows(cards)
    content = stream.getvalue().encode("utf-8-sig")
    measured = MeasuredModel(model) if model else None
    progress("Проверка импорта и очереди (2 карточки)")
    with closing(connect(":memory:")) as db, LocalExtractor() as live:
        extractor = CachedExtractor(output, live)
        batch = import_cards(db, content, "system-test.csv", measured, extractor)
        frame = report(db, batch)
        before = summary(frame)
        color = frame[(frame.sku == "SYS-01") & (frame.attribute == "цвет")].iloc[0]
        conflict = frame[(frame.sku == "SYS-02") & (frame.attribute == "цвет")].iloc[0]
        checks = {"two_cards_imported": before["Карточек"] == 2,
                  "local_proposal_in_queue": color.initial_status != "auto" and color.proposed == "черный",
                  "conflict_in_queue": conflict.initial_status != "auto" and conflict.reason == "conflict"}
        traces = [json.loads(row[0]) for row in db.execute("SELECT trace FROM cards ORDER BY sku")]
        checks["local_model_called"] = bool(extractor.observations)
        if model:
            checks["llm_review_completed"] = any(any(t.startswith("ИИ-проверка:") for t in trace) for trace in traces)
        if color.initial_status != "auto":
            review(db, int(color.id), "corrected", "черный")
        updated = report(db, batch)
        after = summary(updated)
        checks["manager_decision_persisted"] = (
            updated.loc[updated.id == color.id, "final_value"].item() == "черный"
            and after["Осталось проверить"] == before["Осталось проверить"] - 1)
        checks["reimport_preserves_review"] = (
            import_cards(db, content, "system-test.csv", measured, extractor) == batch
            and summary(report(db, batch)) == after)
        exported = list(csv.DictReader(io.StringIO(updated.to_csv(index=False))))
        checks["csv_export_matches"] = (len(exported) == len(updated)
                                        and any(r["sku"] == "SYS-01" and r["attribute"] == "цвет"
                                                and r["final_value"] == "черный" for r in exported))
        questions = [
            ("Сколько карточек обработано?", "Сводка по выбранным карточкам", after),
            ("Почему значения остались на ручной проверке?", "Причины текущей очереди",
             pending(updated).reason.value_counts().rename("Количество").reset_index().to_dict("records")),
            ("Какие решения принял менеджер?", "Решения менеджера",
             updated.decision.dropna().value_counts().rename("Количество").reset_index().to_dict("records")),
        ]
        answers = []
        for question, expected_title, expected in questions:
            progress("Проверка помощника: " + question)
            mode, title, data = answer(question, updated, measured)
            serialized = data if isinstance(data, dict) else data.to_dict("records")
            explanation = None
            if measured:
                try:
                    explanation = explain(question, title, data, measured)
                except ModelError as exc:
                    explanation = str(exc)
            answers.append({"question": question, "title": title, "mode": mode, "expected_title": expected_title,
                            "report_correct": title == expected_title and serialized == expected,
                            "report": serialized, "answer": explanation})
        if measured and any(not c["ok"] for c in measured.calls):
            raise ModelError(next(c["error"] for c in measured.calls if not c["ok"]))
        result = {"checks": checks, "before": before, "after": after,
                  "local_predictions": extractor.observations, "cloud_calls": measured.calls if measured else [],
                  "assistant": answers, "traces": traces}
        write_json(output / ("workflow.json" if model else "workflow-local.json"), result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    offline(args.output)
