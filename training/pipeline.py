"""Run training, holdout evaluation and package the transferable results."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

from training.corpus import DATA, ROOT, SYSTEM, write_json
from training.evaluate import evaluation_rows


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_report(path):
    return json.loads(path.read_text(encoding="utf8"))


def run_module(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)],
                   cwd=ROOT, check=True)


def validate_training(output):
    report = read_report(output / "report.json")
    config = read_report(output / "run_config.json")
    history = read_report(output / "training_history.json")
    weights = digest(output / "adapter/adapter_model.safetensors")
    expected_data = {split: digest(DATA / f"sft/{split}.jsonl") for split in ("train", "validation")}
    if (report.get("mode") != "train" or report.get("run") != config
            or config.get("data_sha256") != expected_data
            or config.get("system_prompt_sha256") != sha256(SYSTEM.encode()).hexdigest()
            or report.get("training") != history
            or report.get("adapter_sha256") != weights or history.get("adapter_sha256") != weights):
        raise ValueError("Training results do not match the current corpus or saved adapter. "
                         "Use a new run directory.")
    return weights


def prepare_test(output, weights):
    test_dir = output / "test"
    test_dir.mkdir(exist_ok=True)
    manifest = {"adapter_sha256": weights, "test_sha256": digest(DATA / "sft/test.jsonl"),
                "system_prompt_sha256": sha256(SYSTEM.encode()).hexdigest(),
                "evaluation_code_sha256": {name: digest(Path(__file__).with_name(name))
                                           for name in ("evaluate.py", "run.py")}}
    path = test_dir / "manifest.json"
    if path.exists():
        if read_report(path) != manifest:
            raise ValueError("Existing test results refer to a different adapter or test corpus.")
    elif any(test_dir.iterdir()):
        raise ValueError("Test directory contains results without a manifest.")
    else:
        write_json(path, manifest)
    return test_dir


def run_tests(test_dir, adapter, weights):
    rows = evaluation_rows("test")
    examples = [[r["sku"], r["input"]["attribute"]] for r in rows]
    stages = (
        ("Rules", test_dir / "rules-test.json", "training.evaluate",
         ["--split", "test", "--output", test_dir / "rules-test.json"]),
        ("Base model", test_dir / "base/report.json", "training.run",
         ["--mode", "baseline", "--device", "cuda", "--split", "test", "--output", test_dir / "base"]),
        ("Fine-tuned model", test_dir / "adapter/report.json", "training.run",
         ["--mode", "evaluate", "--device", "cuda", "--split", "test", "--adapter", adapter,
          "--output", test_dir / "adapter"]),
    )
    for label, path, module, args in stages:
        if path.exists():
            print(f"Already completed: {label}", flush=True)
        else:
            print(f"Testing: {label}", flush=True)
            run_module(module, *args)
        report = read_report(path)
        if report.get("split") != "test" or report.get("counts", {}).get("total") != len(rows):
            raise ValueError(f"Unexpected test report: {path}")
        if module == "training.run" and report.get("examples") != examples:
            raise ValueError(f"Wrong examples in test report: {path}")
        if label == "Fine-tuned model" and report.get("adapter_sha256") != weights:
            raise ValueError(f"Wrong adapter in test report: {path}")


def pack_results(output, test_dir):
    archive = output.with_name(output.name + "-results.zip")
    files = {
        "report.json": output / "report.json",
        "training_history.json": output / "training_history.json",
        "run_config.json": output / "run_config.json",
        "rules-test.json": test_dir / "rules-test.json",
        "base-test.json": test_dir / "base/report.json",
        "adapter-test.json": test_dir / "adapter/report.json",
        "test_manifest.json": test_dir / "manifest.json",
    }
    adapter = output / "adapter"
    files.update({p.relative_to(output).as_posix(): p for p in adapter.rglob("*") if p.is_file()})
    # Publish only a complete, readable archive. Previous results survive a packaging failure.
    with NamedTemporaryFile(dir=archive.parent, suffix=".zip", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as zip_file:
            for name, source in sorted(files.items()):
                zip_file.write(source, name)
        with ZipFile(temporary) as zip_file:
            if zip_file.testzip() is not None:
                raise ValueError("Archive integrity check failed.")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def pipeline(output):
    output = output.resolve()
    print("[1/3] Full LoRA training", flush=True)
    if (output / "report.json").exists():
        print("Training already completed.", flush=True)
    else:
        run_module("training.run", "--mode", "train", "--device", "cuda",
                   "--epochs", 3, "--batch-size", 4, "--gradient-accumulation", 4,
                   "--checkpoint-steps", 100, "--resume", "--output", output)
    weights = validate_training(output)
    print("[2/3] Holdout evaluation", flush=True)
    test_dir = prepare_test(output, weights)
    run_tests(test_dir, output / "adapter", weights)
    print("[3/3] Creating archive", flush=True)
    archive = pack_results(output, test_dir)
    print(f"Transfer this file: {archive}", flush=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local/full-5070")
    args = parser.parse_args()
    try:
        pipeline(args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Pipeline stopped: {exc}\n")
