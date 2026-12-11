"""Build the attribute-level SFT corpus from the original export and reviewed examples."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle

import pyarrow.parquet as pq

from agents import CATEGORY
from attrx.textclean import clean
from tools.prepare_training import key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = ("train", "validation", "test")
SYSTEM = (
    'Извлеки запрошенный атрибут основного устройства. Верни только JSON с ключами '
    'status, value, evidence. Для found укажи нормализованное значение и дословную цитату '
    'в формате [{"field":"title","quote":"..."}]. Поля источника: title, description, seller_attributes. '
    'Для missing верни null и []. Для conflict верни null и две противоречащие цитаты. '
    'Не используй знания о модели, цвет аксессуара или характеристики дополнительных устройств. '
    'Память указывай в ГБ или ТБ, батарею в мАч, диагональ в дюймах с символом ".'
)


def split_for(brand):
    if brand in {"huawei", "msi", "vivo"}:
        return "validation"
    if brand in {"honor", "lenovo", "realme"}:
        return "test"
    return "train"


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def validate(row):
    inp, target = row["input"], row["target"]
    evidence, value, status = target["evidence"], target["value"], target["status"]
    valid = ((status == "found" and isinstance(value, str) and value and len(evidence) >= 1)
             or (status == "missing" and value is None and evidence == [])
             or (status == "conflict" and value is None and len(evidence) >= 2))
    if not valid or any(e["field"] not in {"title", "description", "seller_attributes"}
                        or not e["quote"] or e["quote"] not in inp[e["field"]] for e in evidence):
        raise ValueError(f"Invalid label or quotation: {row['sku']} / {inp['attribute']}")


class PlainData(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected plain catalog data")


def build(raw, output):
    descriptions = pq.read_table(raw / "sku_desc.parquet").to_pylist()
    cards = {str(row["sku_id"]): row for row in descriptions}
    with (raw / "skus.pkl").open("rb") as stream:
        offers = PlainData(stream).load()["yml_catalog"]["shop"]["offers"]["offer"]
    vendors = {str(o["@id"]): o["vendor"].strip().casefold() for o in offers}
    if len(cards) != len(descriptions) or len(vendors) != len(offers) or cards.keys() != vendors.keys():
        raise ValueError("Source SKU sets are inconsistent")
    by_title = defaultdict(list)
    for sku, card in cards.items():
        by_title[key(card["title"])].append(sku)
    rows = read_lines(DATA / "labels/electronics.jsonl")
    curated = set()
    for row in rows:
        sku, inp = row["sku"], row["input"]
        if row["origin"] == "source_excerpt":
            source = cards[sku]
            if inp["title"] != source["title"] or inp["description"] not in clean(source["description"]):
                raise ValueError(f"Excerpt mismatch: {sku}")
            curated.add((key(inp["title"]), inp["attribute"]))
            row["group"] = vendors[sku]
        else:
            row["group"] = row.pop("brand").casefold()
    for split in SPLITS:
        for sample in read_lines(DATA / "training" / f"{split}.jsonl"):
            _, question, answer = sample["messages"]
            inp = json.loads(question["content"])
            title = inp["title"]
            matches = by_title[key(title)]
            if not matches or len({vendors[s] for s in matches}) > 1:
                continue
            sku = next((s for s in matches if cards[s]["title"] == title), matches[0])
            for attribute, fact in json.loads(answer["content"]).items():
                if (key(title), attribute) in curated:
                    continue
                rows.append({"sku": sku, "group": vendors[sku], "origin": "weak_title",
                             "input": {"category": inp["category"], "title": title, "description": "",
                                       "seller_attributes": "", "attribute": attribute},
                             "target": {"status": "found", "value": fact["value"],
                                        "evidence": [{"field": "title", "quote": fact["evidence"]}]}})
    counts = {}
    output.mkdir(parents=True, exist_ok=True)
    owners = {}
    for split in SPLITS:
        part = [r for r in rows if split_for(r["group"]) == split]
        for row in part:
            validate(row)
            title = key(row["input"]["title"])
            if owners.setdefault(title, split) != split:
                raise ValueError("Title leakage between splits")
        with (output / f"{split}.jsonl").open("w", encoding="utf8", newline="\n") as stream:
            for row in part:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = {"source_cards": sum(split_for(v) == split for v in vendors.values()),
                         "examples": len(part), "origin": dict(Counter(r["origin"] for r in part)),
                         "status": dict(Counter(r["target"]["status"] for r in part)),
                         "groups": sorted({r["group"] for r in part})}
    audit = {"source_cards": len(cards), "unique_normalized_titles": len(by_title),
             "empty_titles": sum(not clean(c["title"]) for c in descriptions),
             "empty_descriptions": sum(not clean(c["description"]) for c in descriptions),
             "categories": dict(Counter(CATEGORY[str(o["categories"]["categoryId"])] for o in offers)),
             "splits": counts}
    write_json(output / "audit.json", audit)
    return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA / "raw")
    ap.add_argument("--output", type=Path, default=DATA / "sft")
    args = ap.parse_args()
    print(json.dumps(build(args.raw, args.output), ensure_ascii=False, indent=2))
