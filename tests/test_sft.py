import unittest

from training.corpus import DATA, SPLITS, read_lines, validate
from training.evaluate import score


class CorpusTests(unittest.TestCase):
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

    def test_unsupported_and_malformed_evidence(self):
        row = next(r for r in read_lines(DATA / "sft/validation.jsonl") if r["target"]["status"] == "found")
        for evidence in ([{"field": "title", "quote": "invented citation"}], [], [None]):
            pred = {**row["target"], "evidence": evidence}
            result = score([row], [pred])
            self.assertEqual(result["unsupported_found_rate"], 1)
            self.assertEqual(result["strict_answer_accuracy"], 0)
