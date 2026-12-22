"""JSON-lines worker for the verified RTX 5070 adapter."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import sys

from training.run import MODEL, REVISION, prompt_tokens, file_digest_for
from training.corpus import ROOT, SYSTEM


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = ROOT / "training/results/full-5070"
    adapter = folder / "adapter"
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    config = report["run"]
    if (file_digest_for(adapter / "adapter_model.safetensors") != report["adapter_sha256"]
            or config["model"] != MODEL or config["revision"] != REVISION
            or sha256(SYSTEM.encode()).hexdigest() != config["system_prompt_sha256"]):
        raise ValueError("Adapter or prompt differs from the training report")
    local = ROOT / "local/qwen"
    source = MODEL
    options = {"revision": REVISION}
    if (local / "model.safetensors").is_file():
        if file_digest_for(local / "model.safetensors") != "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe":
            raise ValueError("Local base weights differ from the pinned model")
        source, options = local, {"local_files_only": True}
    device = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 4 * 2**30 else "cpu"
    dtype = torch.float32 if device == "cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    torch.set_num_threads(3)
    with redirect_stdout(sys.stderr):
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        if (sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest() != config["tokenizer_sha256"]
                or sha256(tokenizer.chat_template.encode()).hexdigest() != config["chat_template_sha256"]):
            raise ValueError("Tokenizer differs from the training report")
        base = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype,
                                                    device_map={"": device}, **options)
        model = PeftModel.from_pretrained(base, adapter, device_map={"": device}).eval()
    for line in sys.stdin:
        try:
            inp = json.loads(line)
            prefix = prompt_tokens(tokenizer, {"input": inp})
            if len(prefix) + 120 > 1024:
                result = {"status": "missing", "value": None, "evidence": []}
            else:
                ids = torch.tensor([prefix], device=model.device)
                with torch.inference_mode(), redirect_stdout(sys.stderr):
                    tokens = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                            max_new_tokens=120, pad_token_id=tokenizer.eos_token_id,
                                            use_cache=True)
                result = json.loads(tokenizer.decode(tokens[0, ids.size(1):], skip_special_tokens=True))
                if not isinstance(result, dict):
                    raise ValueError("Expected a JSON object")
        except (ValueError, TypeError) as exc:
            print(f"Invalid prediction: {exc}", file=sys.stderr)
            result = {"status": "invalid", "value": None, "evidence": []}
        except RuntimeError as exc:
            print(f"Inference error: {exc}", file=sys.stderr)
            result = {"error": "inference failed"}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
