"""Optional trained Qwen inference in an isolated Python process."""
from hashlib import file_digest
from contextlib import suppress
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

from model_client import ModelError

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT / "training/results/full-5070/adapter"


class LocalExtractor:
    def __init__(self):
        candidates = [ROOT / ".venv-training/Scripts/python.exe", ROOT / "local/train-env/Scripts/python.exe"]
        self.python = next((p for p in candidates if p.is_file()), None)
        self.process = None
        self.responses = Queue()
        self.reader = None
        self.log = None
        self.failed = False

    @property
    def available(self):
        return bool(not self.failed and self.python and (ADAPTER / "adapter_model.safetensors").is_file())

    @property
    def fingerprint(self):
        with (ADAPTER / "adapter_model.safetensors").open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _read_responses(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def _start(self):
        if not self.available:
            raise ModelError("Не найдено окружение обучения или веса локальной Qwen.")
        (ROOT / "local").mkdir(exist_ok=True)
        self.log = (ROOT / "local/local-extractor.log").open("a", encoding="utf8")
        try:
            self.process = subprocess.Popen([str(self.python), "-u", "-m", "training.infer"],
                                            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, encoding="utf8",
                                            env={**os.environ, "PYTHONUTF8": "1"},
                                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except OSError as exc:
            self.close()
            self.failed = True
            raise ModelError("Не удалось запустить локальную Qwen.") from exc
        self.reader = Thread(target=self._read_responses, daemon=True)
        self.reader.start()

    def predict(self, category, sources, attribute):
        if self.process is None:
            self._start()
        try:
            self.process.stdin.write(json.dumps({"category": category, **sources, "attribute": attribute},
                                                ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            line = self.responses.get(timeout=240)
            if line is None:
                raise ValueError("worker stopped")
            result = json.loads(line)
            if not isinstance(result, dict) or "error" in result:
                raise ValueError("worker failed")
            return result
        except (OSError, ValueError, Empty) as exc:
            self.close()
            self.failed = True
            raise ModelError("Локальная Qwen не ответила. См. local/local-extractor.log.") from exc

    def close(self):
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.reader:
                self.reader.join(timeout=5)
            with suppress(OSError):
                self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
            self.responses = Queue()
        if self.log:
            self.log.close()
            self.log = None
