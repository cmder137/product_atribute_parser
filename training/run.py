"""Supervised fine-tuning with a PEFT adapter, one card attribute per sequence."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from training.corpus import DATA, SYSTEM, read_lines, write_json
from training.evaluate import baseline, detailed_score, evaluation_rows, rules, score

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def prompt_tokens(tokenizer, row):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(row["input"], ensure_ascii=False)}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def tensors(tokenizer, row, device):
    prefix = prompt_tokens(tokenizer, row)
    answer = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
    suffix = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(suffix) > 1024:
        raise ValueError(f"Example exceeds the 1024-token profile: {row['sku']}")
    ids = torch.tensor([prefix + suffix], device=device)
    return ids, len(suffix)


def loss_for(model, tokenizer, row):
    ids, count = tensors(tokenizer, row, model.device)
    # Only assistant tokens, including its EOS, contribute to the causal loss.
    logits = model(input_ids=ids, logits_to_keep=count + 1, use_cache=False).logits[:, :-1]
    return torch.nn.functional.cross_entropy(logits.reshape(count, -1).float(), ids[0, -count:])


@torch.inference_mode()
def measure(model, tokenizer, rows):
    started = time.monotonic()
    model.eval()
    losses, predictions = [], []
    for row in rows:
        losses.append(loss_for(model, tokenizer, row).item())
        prefix = torch.tensor([prompt_tokens(tokenizer, row)], device=model.device)
        tokens = model.generate(prefix, attention_mask=torch.ones_like(prefix), do_sample=False,
                                max_new_tokens=120, pad_token_id=tokenizer.eos_token_id, use_cache=True)
        text = tokenizer.decode(tokens[0, prefix.size(1):], skip_special_tokens=True)
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError
        except (ValueError, TypeError):
            obj = {"invalid_output": text}
        predictions.append(obj)
    result = {"validation_loss": sum(losses) / len(losses)}
    result.update(score(rows, predictions))
    result["predictions"] = predictions
    result["seconds"] = round(time.monotonic() - started, 2)
    return result


def three_statuses(rows):
    return [next(r for r in rows if r["target"]["status"] == s) for s in ("found", "missing", "conflict")]


def smoke_examples(rows, size, seed):
    if size == 3:
        return three_statuses(rows)
    if not 3 <= size <= len(rows):
        raise ValueError("--smoke-size must be between 3 and the train corpus size")
    rng = random.Random(seed)
    buckets = {s: [r for r in rows if r["target"]["status"] == s] for s in ("found", "missing", "conflict")}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    examples = []
    while len(examples) < size:
        for bucket in buckets.values():
            if bucket and len(examples) < size:
                examples.append(bucket.pop())
    return examples


def run(args):
    start = time.monotonic()
    smoke = args.mode == "smoke"
    existing = {p.name for p in args.output.iterdir()} if args.output.exists() else set()
    resumable_evaluation = args.mode in {"baseline", "evaluate"} and existing == {"partial"}
    if existing and not (resumable_evaluation or (args.mode == "train" and args.resume)):
        raise ValueError(f"Choose an empty output directory: {args.output}")
    if args.mode == "evaluate" and not args.adapter:
        raise ValueError("--mode evaluate requires --adapter")
    if args.adapter and args.mode != "evaluate":
        raise ValueError("--adapter is only used in evaluate mode")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.")
    if args.nf4 and args.device != "cuda":
        raise ValueError("--nf4 requires CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    dtype = torch.float32 if args.device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    source = args.model_path or MODEL
    if args.model_path:
        with (source / "model.safetensors").open("rb") as weights:
            if file_digest(weights, "sha256").hexdigest() != "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe":
                raise ValueError("The supplied weights differ from the pinned model revision")
    kwargs = {"revision": REVISION} if not args.model_path else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    options = {"torch_dtype": dtype, "device_map": {"": args.device}, "low_cpu_mem_usage": True}
    if args.nf4:
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(source, **options, **kwargs)
    train = read_lines(DATA / "sft/train.jsonl")
    val = evaluation_rows(args.split if args.mode in {"baseline", "evaluate"} else "validation")
    if smoke:
        train, val = smoke_examples(train, args.smoke_size, args.seed), three_statuses(val)
    else:
        random.Random(args.seed).shuffle(train)
    profile = {
            "model": MODEL, "revision": REVISION, "device": str(base.device), "dtype": str(dtype),
            "nf4": args.nf4, "seed": args.seed, "threads": args.threads, "max_new_tokens": 120,
            "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "accelerate", "peft")},
            "tokenizer_sha256": sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            "chat_template_sha256": sha256(tokenizer.chat_template.encode()).hexdigest(),
            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None}
    if args.mode in {"baseline", "evaluate"}:
        if args.adapter:
            config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf8"))
            if config["base_model_name_or_path"] != MODEL or config["revision"] != REVISION:
                raise ValueError("Adapter must belong to the pinned base model")
            profile["adapter_sha256"] = file_digest_for(args.adapter / "adapter_model.safetensors")
            base = PeftModel.from_pretrained(base, args.adapter, device_map={"": args.device})
        baseline(val, args.output, {**profile, "split": args.split},
                 lambda row: measure(base, tokenizer, [row]))
        return
    if args.mode == "train":
        full_training(base, tokenizer, train, val, args, profile, dtype, start)
        return
    print(f"Base evaluation: {len(val)} examples", flush=True)
    before = measure(base, tokenizer, val)
    if args.nf4:
        base = prepare_model_for_kbit_training(base)
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                        bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, config)
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4)
    losses = []
    accumulation = 1 if smoke else 8
    model.train()
    for first in range(0, len(train), accumulation):
        batch = train[first:first + accumulation]
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for row in batch:
            loss = loss_for(model, tokenizer, row)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            (loss / len(batch)).backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total / len(batch))
        if smoke or len(losses) % 25 == 0:
            print(f"Step {len(losses)}: loss {losses[-1]:.4f}", flush=True)
        if not smoke and len(losses) % 100 == 0:
            model.save_pretrained(args.output / f"step-{len(losses)}", save_embedding_layers=False)
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    # Reload weights from disk onto the original base after removing the in-memory adapter.
    base = model.unload()
    restored = PeftModel.from_pretrained(base, adapter, device_map={"": args.device})
    after = measure(restored, tokenizer, val)
    if not math.isfinite(after["validation_loss"]):
        raise ValueError("Non-finite validation loss")
    report = {"mode": args.mode, "model": MODEL, "revision": REVISION,
              "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
              "system": platform.system(), "python": platform.python_version(),
              "versions": {pkg: version(pkg) for pkg in ["torch", "transformers", "peft", "accelerate"]},
              "dtype": str(dtype), "nf4": args.nf4, "seed": args.seed, "train_examples": len(train),
              "training_statuses": dict(Counter(r["target"]["status"] for r in train)),
              "training_examples": [[r["sku"], r["input"]["attribute"]] for r in train] if smoke else None,
              "trainable_parameters": sum(p.numel() for p in parameters), "optimizer_steps": len(losses),
              "loss_by_step": losses, "validation_skus": [r["sku"] for r in val],
              "rules_same_examples": score(val, map(rules, val)),
              "validation_attributes": [r["input"]["attribute"] for r in val],
              "before": before, "after_reload": after, "seconds": round(time.monotonic() - start, 1),
              "adapter_sha256": sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20) if args.device == "cuda" else None}
    write_json(args.output / "report.json", report)
    print(args.output / "report.json", flush=True)


def file_digest_for(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def full_training(base, tokenizer, train, validation, args, profile, dtype, started):
    from training.full import fit, prepare_run, training_profile

    config = training_profile(args, profile, train, validation)
    resume = prepare_run(args.output, config, args.resume)
    base_output = args.output / "base-validation"
    base_output.mkdir(exist_ok=True)
    before = baseline(validation, base_output, {**profile, "split": "validation"},
                      lambda row: measure(base, tokenizer, [row]))
    adapter = args.output / "adapter"
    history_path = args.output / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf8"))
        if history["adapter_sha256"] != file_digest_for(adapter / "adapter_model.safetensors"):
            raise ValueError("Saved adapter differs from the completed training history")
    else:
        if args.nf4:
            base = prepare_model_for_kbit_training(base)
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                               target_modules=["q_proj", "v_proj"], bias="none",
                                               task_type="CAUSAL_LM"))
        model.peft_config["default"].base_model_name_or_path = MODEL
        model.peft_config["default"].revision = REVISION
        history = fit(model, tokenizer, train, validation, args, resume, dtype)
        base = model.unload()
        del model
    restored = PeftModel.from_pretrained(base, adapter, device_map={"": args.device})
    adapted_output = args.output / "adapter-validation"
    adapted_output.mkdir(exist_ok=True)
    after = baseline(validation, adapted_output, {**profile, "split": "validation",
                     "adapter_sha256": history["adapter_sha256"]},
                     lambda row: measure(restored, tokenizer, [row]))
    write_json(args.output / "report.json", {
        "mode": "train", "run": config, "training": history,
        "rules_same_examples": detailed_score(validation, list(map(rules, validation))),
        "before": before, "after_reload": after, "adapter_sha256": history["adapter_sha256"],
        "seconds_this_invocation": round(time.monotonic() - started, 1),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20) if args.device == "cuda" else None})
    print(args.output / "report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "baseline", "train", "evaluate"], default="smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--nf4", action="store_true", help="Use QLoRA with bitsandbytes on CUDA")
    parser.add_argument("--model-path", type=Path, help="Local snapshot of the pinned Qwen model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--smoke-size", type=int, default=3, help="Training examples in the smoke experiment")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoint-steps", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Resume an existing full-training run")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--adapter", type=Path, help="Saved adapter directory for evaluate mode")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.gradient_accumulation, args.checkpoint_steps, args.threads) < 1:
        parser.error("Training sizes, intervals and thread count must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite")
    run(args)
