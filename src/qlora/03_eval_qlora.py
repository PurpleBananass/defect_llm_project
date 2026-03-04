#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List

import sys

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from metrics_extractor_basic import compute_metrics_from_text
from patch_runner import apply_patch, extract_unified_diff, validate_unified_diff


PROJECT_ROOT = SRC_ROOT.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "qlora" / "eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate QLoRA adapter on metric-conditioned patch generation")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true")
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--bf16", dest="bf16", action="store_true")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.set_defaults(load_in_4bit=True, bf16=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = line.strip()
            if not row:
                continue
            yield json.loads(row)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            count += 1
    return count


def set_seed(seed: int) -> None:
    try:
        import random

        random.seed(seed)
    except Exception:
        pass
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


def build_metrics_result(metrics_used: List[dict], before: Dict[str, float], after: Dict[str, float]) -> dict:
    details = []
    passed = 0
    for metric in metrics_used:
        name = str(metric.get("metric", "")).lower()
        if not name:
            continue

        before_value = float(before.get(name, 0.0))
        after_value = float(after.get(name, 0.0))
        target = float(metric.get("after", after_value))
        direction = str(metric.get("direction", ""))

        moved_correct = (after_value > before_value) if direction == "increase" else (after_value < before_value)
        before_distance = abs(target - before_value)
        after_distance = abs(target - after_value)
        toward_target = after_distance < before_distance
        ok = moved_correct and toward_target
        if ok:
            passed += 1

        details.append(
            {
                "metric": name,
                "before": before_value,
                "after": after_value,
                "target": target,
                "direction": direction,
                "moved_correct_direction": moved_correct,
                "toward_target": toward_target,
                "passed": ok,
            }
        )

    total = len(details)
    return {
        "passed": bool(total > 0 and passed == total),
        "passed_count": passed,
        "total_count": total,
        "pass_ratio": float(passed) / float(total) if total else 0.0,
        "details": details,
    }


def apply_patch_to_before_code(file_path: str, before_code: str, generated_text: str) -> tuple[bool, str, str, str]:
    with tempfile.TemporaryDirectory(prefix="qlora_eval_") as tmp:
        repo_root = Path(tmp)
        target = repo_root / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(before_code, encoding="utf-8")

        import subprocess

        subprocess.run(["git", "-C", str(repo_root), "init"], capture_output=True, text=True, check=False)

        patch_result = apply_patch(repo_root, generated_text)
        if not patch_result.applied:
            return False, patch_result.reason, patch_result.patch_text, ""

        patched_code = target.read_text(encoding="utf-8", errors="ignore")
        return True, "ok", patch_result.patch_text, patched_code


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.adapter_dir.exists():
        raise RuntimeError(f"adapter dir not found: {args.adapter_dir}")
    if not args.test_jsonl.exists():
        raise RuntimeError(f"test dataset not found: {args.test_jsonl}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Missing evaluation dependencies. Install src/qlora/requirements_qlora.txt first."
        ) from exc

    output_jsonl = args.output_jsonl
    if output_jsonl is None:
        output_jsonl = DEFAULT_OUTPUT_DIR / "predictions.jsonl"
    summary_json = args.summary_json
    if summary_json is None:
        summary_json = output_jsonl.with_suffix(".summary.json")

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

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    model.eval()

    predictions: List[dict] = []

    total = 0
    diff_valid = 0
    patch_apply_pass = 0
    metrics_pass = 0

    for row in read_jsonl(args.test_jsonl):
        if args.max_samples > 0 and total >= args.max_samples:
            break
        total += 1

        prompt = str(row.get("prompt", ""))
        before_code = str(row.get("before_code", ""))
        file_path = str(row.get("file_path", ""))
        metrics_used = list(row.get("metrics_used", []))

        if not prompt or not before_code or not file_path or not metrics_used:
            continue

        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(model.device) for k, v in encoded.items()}

        do_sample = args.temperature > 0.0
        generate_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": do_sample,
            "top_p": args.top_p,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = args.temperature

        with torch.no_grad():
            output = model.generate(**encoded, **generate_kwargs)

        gen_ids = output[0][encoded["input_ids"].shape[-1] :]
        raw_generated = tokenizer.decode(gen_ids, skip_special_tokens=True)
        diff_text = extract_unified_diff(raw_generated)

        is_valid, valid_reason = validate_unified_diff(diff_text)
        if is_valid:
            diff_valid += 1

        applied, apply_reason, patch_text, patched_code = apply_patch_to_before_code(
            file_path=file_path,
            before_code=before_code,
            generated_text=diff_text,
        )
        if applied:
            patch_apply_pass += 1

        metric_result = {
            "passed": False,
            "passed_count": 0,
            "total_count": len(metrics_used),
            "pass_ratio": 0.0,
            "details": [],
        }
        if applied:
            before_metrics = compute_metrics_from_text(before_code)
            after_metrics = compute_metrics_from_text(patched_code)
            metric_result = build_metrics_result(metrics_used, before_metrics, after_metrics)
            if metric_result["passed"]:
                metrics_pass += 1

        predictions.append(
            {
                "id": row.get("id"),
                "commit": row.get("commit"),
                "file_path": file_path,
                "valid_diff": is_valid,
                "diff_valid_reason": valid_reason,
                "patch_apply_pass": applied,
                "patch_apply_reason": apply_reason,
                "metrics_pass": metric_result["passed"],
                "metrics": metric_result,
                "generated_diff": diff_text,
                "reference_diff": row.get("response", ""),
                "metrics_used": metrics_used,
            }
        )

        if total % 25 == 0:
            print(
                f"[eval] processed={total} diff_valid={diff_valid} apply_pass={patch_apply_pass} metrics_pass={metrics_pass}",
                flush=True,
            )

    write_jsonl(output_jsonl, predictions)

    summary = {
        "total": total,
        "diff_valid": diff_valid,
        "patch_apply_pass": patch_apply_pass,
        "metrics_pass": metrics_pass,
        "diff_valid_rate": (diff_valid / total) if total else 0.0,
        "patch_apply_rate": (patch_apply_pass / total) if total else 0.0,
        "metrics_pass_rate": (metrics_pass / total) if total else 0.0,
        "output_jsonl": str(output_jsonl),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print(
        "[eval] done "
        f"total={total} "
        f"diff_valid={diff_valid} "
        f"apply_pass={patch_apply_pass} "
        f"metrics_pass={metrics_pass}"
    )
    print(f"[eval] outputs -> {output_jsonl}")


if __name__ == "__main__":
    main()
