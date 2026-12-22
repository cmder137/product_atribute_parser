import unittest

from agents import QualityAgent, process_card


class LocalStub:
    available = True

    def predict(self, category, sources, attribute):
        if attribute == "емкость аккумулятора":
            return {"status": "found", "value": "4800 мАч",
                    "evidence": [{"field": "description", "quote": "4800 мАч"}]}
        return {"status": "missing", "value": None, "evidence": []}


class LocalExtractionTests(unittest.TestCase):
    def test_local_evidence_must_be_literal_and_match_value(self):
        reviewer = QualityAgent()
        row = {"attribute": "емкость аккумулятора", "normalized_value": "", "status": "missing",
               "reason": "not_found", "source_span": "", "source_field": "", "confidence": 0}
        sources = {"title": "Смартфон Xiaomi", "description": "Батарея телефона 4800 мАч."}
        valid = {"status": "found", "value": "4800 мАч",
                 "evidence": [{"field": "description", "quote": "4800 мАч"}]}
        proposal, _ = reviewer.assess_local(row, valid, sources, "Смартфоны")
        self.assertEqual(proposal["normalized_value"], "4800 мАч")
        self.assertEqual(proposal["status"], "manual")
        self.assertEqual(proposal["reason"], "local_proposal")
        for invalid in ({**valid, "value": "5000 мАч"},
                        {**valid, "evidence": [{"field": "title", "quote": "4800 мАч"}]}):
            result, _ = reviewer.assess_local(row, invalid, sources, "Смартфоны")
            self.assertEqual(result, row)
        for status, reason in (("auto", "ok"), ("manual", "conflict")):
            original = {**row, "status": status, "reason": reason}
            result, _ = reviewer.assess_local(original, valid, sources, "Смартфоны")
            self.assertEqual(result, original)

    def test_local_extraction_runs_for_unresolved_attribute(self):
        card = {"sku_id": "1", "category_name": "Смартфоны", "title": "Смартфон Xiaomi",
                "description": "Характеристики аккумулятора уточняются."}
        rows, trace = process_card(card, extractor=LocalStub(), requested_attribute="емкость аккумулятора")
        # An invented citation cannot create a proposal for an unresolved attribute.
        row = next(r for r in rows if r["attribute"] == "емкость аккумулятора")
        self.assertNotEqual(row["status"], "auto")
        self.assertTrue(any("отклонена неподтверждённая цитата" in text for text in trace))
