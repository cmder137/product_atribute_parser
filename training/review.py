"""Export a blind validation sample or compare a second annotation by SKU and attribute."""
import argparse
import json
from pathlib import Path
from random import Random

from training.corpus import DATA, read_lines, validate
from training.evaluate import score


def sample(challenge=False):
    origins = {"authored_challenge"} if challenge else {"source_excerpt", "authored_scenario"}
    pool = [r for r in read_lines(DATA / "sft/validation.jsonl") if r["origin"] in origins]
    rng = Random(42)
    rng.shuffle(pool)
    return [r for status, n in (("found", 6), ("missing", 2), ("conflict", 2))
            for r in [x for x in pool if x["target"]["status"] == status][:n]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "compare"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--challenge", action="store_true", help="Review the new independently written scenarios")
    args = parser.parse_args()
    rows = sample(args.challenge)
    if args.action == "export":
        args.path.parent.mkdir(parents=True, exist_ok=True)
        with args.path.open("x", encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps({"sku": row["sku"], "input": row["input"], "target": None},
                                   ensure_ascii=False) + "\n")
    else:
        entries = read_lines(args.path)
        labels = {(r["sku"], r["input"]["attribute"]): r for r in entries}
        if len(entries) != len(rows) or set(labels) != {(r["sku"], r["input"]["attribute"]) for r in rows}:
            parser.error("The completed file must contain the original sample exactly once")
        predictions = []
        for row in rows:
            other = labels[row["sku"], row["input"]["attribute"]]
            if other["input"] != row["input"] or not isinstance(other.get("target"), dict):
                parser.error(f"Incomplete or modified review input for {row['sku']}")
            validate(other)
            predictions.append(other["target"])
        print(json.dumps(score(rows, predictions), ensure_ascii=False, indent=2))
