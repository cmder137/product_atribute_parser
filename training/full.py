"""Full LoRA training with resumable Trainer checkpoints and validation selection."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

from training.corpus import DATA, SYSTEM, write_json


class EvaluateLastStep(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        # Include the last checkpoint in the validation comparison even between intervals.
        if state.global_step == state.max_steps:
            control.should_evaluate = True
        return control


def tokenize_rows(rows, tokenizer):
    encoded = []
    longest = 0
    for row in rows:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(row["input"], ensure_ascii=False)}]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        suffix = tokenizer.encode(json.dumps(row["target"], ensure_ascii=False, separators=(",", ":")),
                                  add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = prefix + suffix
        if len(ids) > 1024:
            raise ValueError(f"Example exceeds 1024 tokens: {row['sku']}")
        longest = max(longest, len(ids))
        encoded.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                        "labels": [-100] * len(prefix) + suffix})
    print(f"Tokenized {len(rows)} examples; longest: {longest} tokens", flush=True)
    return encoded


def training_profile(args, profile, train, validation):
    return {**profile, "system_prompt_sha256": sha256(SYSTEM.encode()).hexdigest(),
            "data_sha256": {name: sha256((DATA / f"sft/{name}.jsonl").read_bytes()).hexdigest()
                            for name in ("train", "validation")},
            "train_size": len(train), "train_statuses": dict(Counter(r["target"]["status"] for r in train)),
            "validation_size": len(validation), "epochs": args.epochs, "batch_size": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation, "learning_rate": args.learning_rate,
            "checkpoint_steps": args.checkpoint_steps, "max_length": 1024,
            "optimizer": {"name": "adamw_torch", "weight_decay": 0.01,
                          "scheduler": "cosine", "warmup_ratio": 0.05, "max_grad_norm": 1.0},
            "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ("full.py", "run.py")},
            "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": ["q_proj", "v_proj"]}}


def prepare_run(output, config, resume):
    manifest = output / "run_config.json"
    if manifest.exists():
        if not resume or json.loads(manifest.read_text(encoding="utf8")) != config:
            raise ValueError("Existing run differs from these settings; choose a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("The output directory contains files from another run")
        write_json(manifest, config)
    if (output / "report.json").exists():
        raise ValueError("Training already finished; use a new output directory for another experiment")
    required = {"adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                "scheduler.pt", "rng_state.pth", "trainer_state.json"}
    if config.get("dtype") == "torch.float16":
        required.add("scaler.pt")
    candidates = sorted((p for p in (output / "checkpoints").glob("checkpoint-*")
                         if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()),
                        key=lambda p: int(p.name.removeprefix("checkpoint-")), reverse=True)
    for candidate in candidates:
        if not required.issubset({f.name for f in candidate.iterdir() if f.is_file() and f.stat().st_size}):
            continue
        try:
            state = json.loads((candidate / "trainer_state.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if state.get("global_step") != int(candidate.name.removeprefix("checkpoint-")):
            continue
        print(f"Resuming {candidate}", flush=True)
        return str(candidate)
    return None


def fit(model, tokenizer, train, validation, args, resume, dtype):
    import torch

    model.config.use_cache = False
    tokenizer.padding_side = "right"
    train_data = tokenize_rows(train, tokenizer)
    val_data = tokenize_rows(validation, tokenizer)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine", warmup_ratio=0.05,
            optim="adamw_torch", weight_decay=0.01, max_grad_norm=1.0,
            bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16, use_cpu=args.device == "cpu",
            seed=args.seed, data_seed=args.seed, dataloader_num_workers=0,
            logging_steps=10, logging_first_step=True,
            eval_strategy="steps", eval_steps=args.checkpoint_steps,
            save_strategy="steps", save_steps=args.checkpoint_steps, save_total_limit=3,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            prediction_loss_only=True, label_names=["labels"], report_to=[], save_safetensors=True,
        ),
        train_dataset=train_data, eval_dataset=val_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
        callbacks=[EvaluateLastStep()],
    )
    trainer.train(resume_from_checkpoint=resume)
    if trainer.state.best_metric is None or not math.isfinite(trainer.state.best_metric):
        raise ValueError("No finite validation loss was recorded")
    adapter = args.output / "adapter"
    trainer.model.save_pretrained(adapter, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    with (adapter / "adapter_model.safetensors").open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    history = {"optimizer_steps": trainer.state.global_step,
               "best_validation_loss": trainer.state.best_metric,
               "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
               "adapter_sha256": digest,
               "history": trainer.state.log_history}
    write_json(args.output / "training_history.json", history)
    return history
