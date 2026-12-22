from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.system_eval import CachedExtractor, observe, summarize


class LocalStub:
    failed = False

    def predict(self, category, sources, attribute):
        return {"status": "found", "value": "черный",
                "evidence": [{"field": "description", "quote": "телефон черный"}]}


class CloudStub:
    available = True
    name, endpoint = "test", "local"

    def ask(self, instruction, data):
        if "requests" in data:
            return {"items": []}
        return {"supported": list(data["proposals"]), "doubt": []}


class SystemEvaluationTests(unittest.TestCase):
    def test_measured_replay_and_manual_metrics(self):
        example = {"sku": "fixture", "origin": "synthetic",
                   "input": {"category": "Смартфоны", "title": "Смартфон Xiaomi",
                             "description": "Белая коробка. Сам телефон черный.",
                             "seller_attributes": "", "attribute": "цвет"},
                   "target": {"status": "found", "value": "черный",
                              "evidence": [{"field": "description", "quote": "телефон черный"}]}}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            local = observe(example, CachedExtractor(output, LocalStub()))
            self.assertEqual(local["method"], "local_qwen")
            self.assertEqual(local["initial_status"], "manual")
            replay = observe(example, CachedExtractor(output), CloudStub())
            self.assertEqual(replay["reason"], "local_supported")
            self.assertEqual(replay["prediction"], local["prediction"])
            metrics = summarize([example], [replay], replay=True)
            self.assertEqual(metrics["workflow"]["correct_value_in_queue"], 1)
            self.assertEqual(metrics["workflow"]["auto"], 0)
            self.assertEqual(metrics["workflow"]["cloud_calls"], 2)
            self.assertTrue(metrics["workflow"]["local_replayed"])
            with self.assertRaises(RuntimeError):
                CachedExtractor(output).predict("Смартфоны", {"title": "other"}, "цвет")
