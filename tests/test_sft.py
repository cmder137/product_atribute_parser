import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from training.corpus import DATA, SPLITS, read_lines, validate
from training.evaluate import baseline, score
from training.scenarios import generate


class CorpusTests(unittest.TestCase):
    def test_baseline_recovers_completed_examples_after_interruption(self):
        rows = read_lines(DATA / "sft/validation.jsonl")[:2]
        answers = [{"predictions": [r["target"]], "validation_loss": 1.2, "seconds": 3.0} for r in rows]
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            with self.assertRaises(InterruptedError):
                baseline(rows, output, {}, Mock(side_effect=[answers[0], InterruptedError()]))
            remaining = Mock(return_value=answers[1])
            baseline(rows, output, {}, remaining)
            remaining.assert_called_once_with(rows[1])
            report = json.loads((output / "report.json").read_text(encoding="utf8"))
            self.assertEqual(report["strict_answer_accuracy"], 1)
            self.assertEqual(report["seconds"], 6)

    def test_evidence_and_split_isolation(self):
        owners = {}
        for split in SPLITS:
            rows = read_lines(DATA / f"sft/{split}.jsonl")
            self.assertEqual({r["target"]["status"] for r in rows}, {"found", "missing", "conflict"})
            for row in rows:
                validate(row)
                for key in (("brand", row["group"]), ("sku", row["sku"]),
                            ("title", row["input"]["title"].strip().casefold())):
                    self.assertEqual(owners.setdefault(key, split), split)

    def test_synthetic_cases_are_reproducible_and_train_only(self):
        generated = generate()
        rows = [r for r in read_lines(DATA / "sft/train.jsonl") if r["origin"] == "synthetic_train"]
        self.assertEqual(len(generated), len(rows))
        for source, saved in zip(generated, rows, strict=True):
            source["group"] = source.pop("brand").casefold()
            self.assertEqual(source, saved)
        signatures = {json.dumps(r["input"], sort_keys=True) for r in rows}
        self.assertEqual(len(signatures), len(rows))
        for split in ("validation", "test"):
            held_out = read_lines(DATA / f"sft/{split}.jsonl")
            self.assertFalse(any(r["origin"] == "synthetic_train" for r in held_out))
            self.assertFalse(signatures.intersection(json.dumps(r["input"], sort_keys=True) for r in held_out))
            for status in ("found", "missing", "conflict"):
                self.assertGreaterEqual(sum(r["origin"] == "authored_challenge" and
                                            r["target"]["status"] == status for r in held_out), 8)
        for status in ("missing", "conflict"):
            self.assertGreaterEqual(sum(r["target"]["status"] == status for r in rows), 500)

    def test_unsupported_and_malformed_evidence(self):
        row = next(r for r in read_lines(DATA / "sft/validation.jsonl") if r["target"]["status"] == "found")
        for evidence in ([{"field": "title", "quote": "invented citation"}], [], [None]):
            pred = {**row["target"], "evidence": evidence}
            result = score([row], [pred])
            self.assertEqual(result["unsupported_found_rate"], 1)
            self.assertEqual(result["strict_answer_accuracy"], 0)

    def test_missing_answer_requires_explicit_null(self):
        row = next(r for r in read_lines(DATA / "sft/validation.jsonl") if r["target"]["status"] == "missing")
        result = score([row], [{"status": "missing", "evidence": []}])
        self.assertEqual(result["status_accuracy"], 1)
        self.assertEqual(result["strict_answer_accuracy"], 0)
