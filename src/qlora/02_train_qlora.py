#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a QLoRA adapter on metric-conditioned patch data")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler", type=str, default="cosine")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target module names",
    )
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true")
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--bf16", dest="bf16", action="store_true")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", type=str, default="")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.set_defaults(load_in_4bit=True, bf16=True, gradient_checkpointing=True)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = line.strip()
            if not row:
                continue
            rows.append(json.loads(row))
    return rows


@dataclass
class EncodedSample:
    input_ids: List[int]
    labels: List[int]


def encode_prompt_response(
    tokenizer: Any,
    prompt: str,
    response: str,
    *,
    max_length: int,
) -> EncodedSample:
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    response_ids = tokenizer(response, add_special_tokens=False).input_ids
    if tokenizer.eos_token_id is not None:
        response_ids = response_ids + [tokenizer.eos_token_id]

    if len(response_ids) >= max_length:
        response_ids = response_ids[:max_length]
        prompt_ids = []
    else:
        max_prompt_len = max_length - len(response_ids)
        prompt_ids = prompt_ids[-max_prompt_len:]

    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids

    return EncodedSample(input_ids=input_ids, labels=labels)


def build_dataset(rows: List[dict], tokenizer: Any, max_length: int) -> List[dict]:
    encoded: List[dict] = []
    for row in rows:
        prompt = str(row.get("prompt", ""))
        response = str(row.get("response", ""))
        if not prompt or not response:
            continue
        sample = encode_prompt_response(tokenizer, prompt, response, max_length=max_length)
        if not sample.input_ids:
            continue
        encoded.append({"input_ids": sample.input_ids, "labels": sample.labels})
    return encoded


class CausalDataCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: List[dict]) -> Dict[str, Any]:
        import torch

        pad_id = self.tokenizer.pad_token_id
        max_len = max(len(item["input_ids"]) for item in features)

        input_ids = []
        attention_mask = []
        labels = []
        for item in features:
            ids = item["input_ids"]
            lbs = item["labels"]
            pad_n = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbs + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.train_jsonl.exists():
        raise RuntimeError(f"train dataset not found: {args.train_jsonl}")
    if args.val_jsonl is not None and not args.val_jsonl.exists():
        raise RuntimeError(f"val dataset not found: {args.val_jsonl}")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Missing QLoRA dependencies. Install src/qlora/requirements_qlora.txt first."
        ) from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if args.load_in_4bit:
        compute_dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    target_modules = [token.strip() for token in args.target_modules.split(",") if token.strip()]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_config)

    train_rows = read_jsonl(args.train_jsonl)
    val_rows = read_jsonl(args.val_jsonl) if args.val_jsonl else []

    encoded_train = build_dataset(train_rows, tokenizer, args.max_length)
    encoded_val = build_dataset(val_rows, tokenizer, args.max_length) if val_rows else []

    if not encoded_train:
        raise RuntimeError("No train samples left after tokenization/filtering")

    train_dataset = Dataset.from_list(encoded_train)
    eval_dataset = Dataset.from_list(encoded_val) if encoded_val else None

    data_collator = CausalDataCollator(tokenizer)
    has_eval = eval_dataset is not None and len(eval_dataset) > 0

    use_bf16 = bool(args.bf16 and torch.cuda.is_available())
    use_fp16 = bool((not use_bf16) and torch.cuda.is_available())

    training_kwargs = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": args.save_total_limit,
        "save_strategy": "steps",
        "report_to": "none",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "dataloader_num_workers": args.num_workers,
        "remove_unused_columns": False,
        "optim": "paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        "seed": args.seed,
    }

    # transformers 5.x renamed `evaluation_strategy` -> `eval_strategy`.
    eval_strategy_value = "steps" if has_eval else "no"
    arg_names = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in arg_names:
        training_kwargs["eval_strategy"] = eval_strategy_value
    else:
        training_kwargs["evaluation_strategy"] = eval_strategy_value

    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    if args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        trainer.train()

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    trainable_params = 0
    total_params = 0
    for _, param in model.named_parameters():
        count = param.numel()
        total_params += count
        if param.requires_grad:
            trainable_params += count

    run_config = vars(args).copy()
    run_config["train_samples"] = len(encoded_train)
    run_config["val_samples"] = len(encoded_val)
    run_config["trainable_params"] = trainable_params
    run_config["total_params"] = total_params
    run_config["trainable_ratio"] = float(trainable_params) / float(total_params) if total_params else 0.0
    run_config["train_jsonl"] = str(args.train_jsonl)
    run_config["val_jsonl"] = str(args.val_jsonl) if args.val_jsonl else ""

    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    print(
        "[train] done "
        f"train_samples={len(encoded_train)} "
        f"val_samples={len(encoded_val)} "
        f"trainable={trainable_params}/{total_params}"
    )


if __name__ == "__main__":
    main()
