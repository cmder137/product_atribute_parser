import json
from pathlib import Path
import unittest

from agents import process_card
from assistant_agent import answer
from catalog import connect, import_cards, pending, report, review, summary

ROOT = Path(__file__).resolve().parents[1]


class ModelStub:
    available, name, endpoint = True, "test", "local"

    def ask(self, instruction, data):
        if "tools" in data:
            return {"tool": "reasons"}
        if "proposals" in data:
            return {"supported": list(data["proposals"]), "doubt": []}
        return {"items": [{"attribute": "емкость аккумулятора", "source_field": "title",
                           "raw_value": "7000 мАч", "source_span": "7000 мАч"}]}


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.db = connect(":memory:")
        self.addCleanup(self.db.close)
        self.demo = (ROOT / "examples/electronics.csv").read_bytes()

    def test_demo_review_persists_on_reimport(self):
        batch = import_cards(self.db, self.demo, "demo.csv")
        initial = report(self.db, batch)
        conflict = initial[(initial.sku == "DEMO-01") & (initial.attribute == "цвет")].iloc[0]
        self.assertEqual(conflict.reason, "conflict")
        self.assertEqual(conflict.final_value, "")
        review(self.db, int(conflict.id), "corrected", "черный")
        self.assertEqual(batch, import_cards(self.db, self.demo, "renamed.csv"))
        updated = report(self.db, batch)
        self.assertEqual(len(pending(updated)), len(pending(initial)) - 1)
        self.assertEqual(updated.loc[updated.id == conflict.id, "final_value"].item(), "черный")
        with self.assertRaises(ValueError):
            review(self.db, int(conflict.id), "skipped", "")

    def test_duplicate_ids_roll_back(self):
        with self.assertRaises(ValueError):
            import_cards(self.db, b"sku_id,title\n1,A\n1,B\n", "bad.csv")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM imports").fetchone()[0], 0)

    def test_accessory_and_unsupported_model_claim(self):
        rows, trace = process_card({"sku_id": "1", "category_name": "Смартфоны",
                                    "title": "Смартфон Xiaomi", "description": "В комплекте белый чехол."}, ModelStub())
        attrs = {r["attribute"]: r for r in rows}
        self.assertNotEqual(attrs["цвет"]["status"], "auto")
        self.assertEqual(attrs["емкость аккумулятора"]["status"], "missing")
        self.assertIn("Повторная проверка", trace[-1])

    def test_assistant_counts_only_current_scope(self):
        frame = report(self.db, import_cards(self.db, self.demo, "sample.csv"))
        scoped = frame[frame.supplier == "Поставщик А"]
        _, _, grouped = answer("Почему?", scoped, ModelStub())
        self.assertEqual(int(grouped["Количество"].sum()), summary(scoped)["Осталось проверить"])

    def test_training_splits(self):
        titles = set()
        for name in ("train", "validation", "test"):
            lines = (ROOT / "data/training" / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
            self.assertTrue(lines)
            for line in lines:
                _, question, expected = json.loads(line)["messages"]
                card = json.loads(question["content"])
                self.assertNotIn(card["title"], titles)
                titles.add(card["title"])
                attrs = json.loads(expected["content"])
                self.assertEqual(set(attrs), set(card["attributes"]))
                for value in attrs.values():
                    self.assertIn(value["evidence"], card["title"])


if __name__ == "__main__":
    unittest.main()
