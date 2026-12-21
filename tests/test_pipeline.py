from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training.corpus import DATA, SYSTEM, write_json
from training.evaluate import evaluation_rows
from training.pipeline import digest, pipeline


class PipelineTests(unittest.TestCase):
    def test_interruption_resume_and_archive(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "full-5070"
            archive = output.with_name(output.name + "-results.zip")
            calls = []
            examples = [[r["sku"], r["input"]["attribute"]] for r in evaluation_rows("test")]
            weights = b"fixture adapter"
            checksum = sha256(weights).hexdigest()
            fail = True

            def fake_module(module, *args):
                mode = args[args.index("--mode") + 1] if "--mode" in args else "rules"
                calls.append(mode)
                target = Path(args[args.index("--output") + 1])
                if mode == "train":
                    config = {"data_sha256": {s: digest(DATA / f"sft/{s}.jsonl")
                                              for s in ("train", "validation")},
                              "system_prompt_sha256": sha256(SYSTEM.encode()).hexdigest()}
                    history = {"adapter_sha256": checksum}
                    adapter = target / "adapter"
                    adapter.mkdir(parents=True)
                    (adapter / "adapter_model.safetensors").write_bytes(weights)
                    write_json(adapter / "adapter_config.json", {})
                    write_json(target / "run_config.json", config)
                    write_json(target / "training_history.json", history)
                    write_json(target / "report.json", {"mode": "train", "run": config, "training": history,
                                                        "adapter_sha256": checksum})
                    (target / "checkpoints").mkdir()
                    (target / "checkpoints/optimizer.pt").write_bytes(b"excluded")
                    return
                if mode == "evaluate" and fail:
                    raise subprocess.CalledProcessError(1, module)
                report = {"split": "test", "counts": {"total": len(examples)}, "examples": examples}
                if mode == "evaluate":
                    report["adapter_sha256"] = checksum
                write_json(target if mode == "rules" else target / "report.json", report)

            with patch("training.pipeline.run_module", side_effect=fake_module):
                with self.assertRaises(subprocess.CalledProcessError):
                    pipeline(output)
                self.assertFalse(archive.exists())
                self.assertEqual(calls, ["train", "rules", "baseline", "evaluate"])
                fail = False
                self.assertEqual(pipeline(output), archive.resolve())
                self.assertEqual(calls, ["train", "rules", "baseline", "evaluate", "evaluate"])
                pipeline(output)
                self.assertEqual(len(calls), 5)
            with ZipFile(archive) as result:
                self.assertEqual(set(result.namelist()), {
                    "adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                    "report.json", "training_history.json", "run_config.json", "rules-test.json",
                    "base-test.json", "adapter-test.json", "test_manifest.json"})
                self.assertEqual(result.read("adapter/adapter_model.safetensors"), weights)
                self.assertIsNone(result.testzip())
            (output / "adapter/adapter_model.safetensors").write_bytes(b"different adapter")
            with self.assertRaises(ValueError):
                pipeline(output)
