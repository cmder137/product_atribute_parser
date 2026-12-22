"""Build evidence-backed weak SFT examples from a trusted product catalog export."""
import argparse
import hashlib
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents import CATEGORY, ParsingAgent
from attrx.config import norm_attr_name
from attrx.normalize import norm_value


def key(value):
    return re.sub(r"\W+", "", str(value).casefold().replace("ё", "е"))


def canonical_values(offer):
    values = defaultdict(set)
    for name, value in [("бренд", offer.get("vendor")), ("модель", offer.get("model"))]:
        if value:
            values[name].add(key(value))
    params = offer.get("param", [])
    for p in params if isinstance(params, list) else [params]:
        name = norm_attr_name(p.get("@name", "").removesuffix("_search"))
        value = p.get("#text")
        if value:
            unit = p.get("@unit", "")
            values[name].add(key(norm_value(name, str(value))))
            if unit:
                values[name].add(key(norm_value(name, f"{value} {unit}")))
    return values


def prepare(source, target):
    # The trusted local export is a plain dictionary; refuse pickles that import classes.
    class PlainData(pickle.Unpickler):
        def find_class(self, module, name):
            raise ValueError("Expected a plain YML dictionary")
    with (source / "skus.pkl").open("rb") as f:
        offers = PlainData(f).load()["yml_catalog"]["shop"]["offers"]["offer"]
    titles = {str(r["sku_id"]): r["title"] for r in
              pq.read_table(source / "sku_desc.parquet", columns=["sku_id", "title"]).to_pylist()}
    data = {"train": [], "validation": [], "test": []}
    seen_titles = set()
    for offer in sorted(offers, key=lambda o: o["@id"]):
        sku = offer["@id"]
        title = titles.get(str(sku), "")
        category = CATEGORY.get(str(offer["categories"]["categoryId"]))
        if not category or not title or key(title) in seen_titles:
            continue
        card = {"sku_id": sku, "title": title, "category_name": category}
        facts = canonical_values(offer)
        answer = {}
        for r in ParsingAgent().propose(card):
            attr, value, span = r["attribute"], r["normalized_value"], r["source_span"]
            if span and span in title and key(value) in facts.get(attr, set()) and r["status"] == "auto":
                answer[attr] = {"value": value, "evidence": span}
        if not answer:
            continue
        seen_titles.add(key(title))
        group = key(offer.get("vendor") or "") + "/" + key(offer.get("model") or title)
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
        split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
        question = {"category": category, "title": title, "attributes": sorted(answer)}
        data[split].append({"messages": [
            {"role": "system", "content": "Извлеки запрошенные свойства устройства. Верни JSON: атрибут → value и дословная evidence."},
            {"role": "user", "content": json.dumps(question, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]})
    target.mkdir(parents=True, exist_ok=True)
    for split, examples in data.items():
        with (target / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for sample in examples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(split, len(examples))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--output", type=Path, default=Path("data/training"))
    args = ap.parse_args()
    prepare(args.source, args.output)
