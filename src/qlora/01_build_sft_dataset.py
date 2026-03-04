#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from common import SYSTEM_PROMPT, build_patch_prompt, derive_metric_targets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "qlora" / "sft"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build metric-conditioned SFT dataset from mined historical diffs")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--project-release", type=str, required=True)
    parser.add_argument("--max-constraints", type=int, default=6)
    parser.add_argument("--min-constraints", type=int, default=1)
    parser.add_argument("--min-abs-metric-delta", type=float, default=0.0)
    parser.add_argument("--max-source-chars", type=int, default=120000)
    parser.add_argument("--max-diff-chars", type=int, default=30000)
    parser.add_argument("--max-changed-lines", type=int, default=300)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-strategy", choices=["time", "hash"], default="time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--include-noneditable", action="store_true")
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


def looks_like_unified_diff(text: str) -> bool:
    lines = text.splitlines()
    has_headers = any(line.startswith("--- ") for line in lines) and any(line.startswith("+++ ") for line in lines)
    has_hunk = any(line.startswith("@@") for line in lines)
    has_fence = any(line.strip().startswith("```") for line in lines)
    return has_headers and has_hunk and not has_fence


def changed_lines_count(diff_text: str) -> int:
    changed = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") or line.startswith("-"):
            changed += 1
    return changed


def canonical_record_id(record: dict) -> str:
    raw = f"{record.get('commit','')}::{record.get('file_path','')}::{record.get('changed_lines', 0)}"
    digest = hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{record.get('project_release','unknown')}:{digest}"


def build_example(
    record: dict,
    *,
    max_constraints: int,
    min_constraints: int,
    min_abs_metric_delta: float,
    max_source_chars: int,
    max_diff_chars: int,
    max_changed_lines: int,
    editable_only: bool,
) -> Dict[str, Any] | None:
    before_code = str(record.get("before_code", ""))
    diff_text = str(record.get("unified_diff", "")).strip()
    if not before_code or not diff_text:
        return None
    if len(before_code) > max_source_chars or len(diff_text) > max_diff_chars:
        return None
    if not looks_like_unified_diff(diff_text):
        return None

    changed_lines = int(record.get("changed_lines", changed_lines_count(diff_text)))
    if changed_lines > max_changed_lines:
        return None

    metrics_before = record.get("metrics_before") or {}
    metrics_after = record.get("metrics_after") or {}
    metric_deltas = record.get("editable_metric_deltas") or record.get("metric_deltas") or {}

    targets = derive_metric_targets(
        metrics_before,
        metrics_after,
        metric_deltas,
        max_constraints=max_constraints,
        min_abs_delta=min_abs_metric_delta,
        editable_only=editable_only,
    )
    if len(targets) < min_constraints:
        return None

    file_path = str(record.get("file_path", ""))
    if not file_path:
        return None

    prompt = build_patch_prompt(file_path=file_path, source_code=before_code, targets=targets)
    response = diff_text + "\n"

    sample_id = str(record.get("id") or canonical_record_id(record))
    return {
        "id": sample_id,
        "project_release": record.get("project_release"),
        "project": record.get("project"),
        "commit": record.get("commit"),
        "commit_ts": int(record.get("commit_ts", 0)),
        "file_path": file_path,
        "changed_lines": changed_lines,
        "metrics_used": [target.to_json() for target in targets],
        "prompt": prompt,
        "response": response,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        "before_code": before_code,
    }


def dedupe_records(records: List[dict]) -> List[dict]:
    seen = set()
    out = []
    for row in records:
        dedupe_key = (row.get("commit"), row.get("file_path"), row.get("response"))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        out.append(row)
    return out


def sort_for_split(records: List[dict], strategy: str, seed: int) -> List[dict]:
    if strategy == "time":
        return sorted(records, key=lambda item: (int(item.get("commit_ts", 0)), str(item.get("id", ""))))

    def stable_hash(value: str) -> int:
        payload = f"{seed}:{value}".encode("utf-8", errors="ignore")
        return int(hashlib.sha1(payload).hexdigest(), 16)

    return sorted(records, key=lambda item: stable_hash(str(item.get("id", ""))))


def split_records(records: List[dict], train_ratio: float, val_ratio: float) -> tuple[List[dict], List[dict], List[dict]]:
    n = len(records)
    if n == 0:
        return [], [], []
    if n < 3:
        return records, [], []

    train_n = max(1, int(n * train_ratio))
    val_n = max(1, int(n * val_ratio))

    if train_n + val_n >= n:
        val_n = max(1, n - train_n - 1)
        if val_n <= 0:
            val_n = 1
            train_n = n - 2

    test_n = n - train_n - val_n
    if test_n <= 0:
        test_n = 1
        if train_n > val_n:
            train_n -= 1
        else:
            val_n -= 1

    train = records[:train_n]
    val = records[train_n : train_n + val_n]
    test = records[train_n + val_n :]
    return train, val, test


def aggregate_metric_counts(records: List[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in records:
        for m in row.get("metrics_used", []):
            metric = str(m.get("metric", ""))
            if not metric:
                continue
            counts[metric] = counts.get(metric, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def main() -> None:
    args = parse_args()
    if not args.input_jsonl.exists():
        raise RuntimeError(f"input JSONL not found: {args.input_jsonl}")

    all_examples: List[dict] = []
    for record in read_jsonl(args.input_jsonl):
        if args.max_records > 0 and len(all_examples) >= args.max_records:
            break
        if str(record.get("project_release", "")) != args.project_release:
            continue
        example = build_example(
            record,
            max_constraints=args.max_constraints,
            min_constraints=args.min_constraints,
            min_abs_metric_delta=args.min_abs_metric_delta,
            max_source_chars=args.max_source_chars,
            max_diff_chars=args.max_diff_chars,
            max_changed_lines=args.max_changed_lines,
            editable_only=not args.include_noneditable,
        )
        if example is not None:
            all_examples.append(example)

    all_examples = dedupe_records(all_examples)
    all_examples = sort_for_split(all_examples, args.split_strategy, args.seed)
    train, val, test = split_records(all_examples, args.train_ratio, args.val_ratio)

    out_root = args.out_dir / args.project_release
    out_root.mkdir(parents=True, exist_ok=True)

    train_path = out_root / "train.jsonl"
    val_path = out_root / "val.jsonl"
    test_path = out_root / "test.jsonl"

    train_n = write_jsonl(train_path, train)
    val_n = write_jsonl(val_path, val)
    test_n = write_jsonl(test_path, test)

    stats = {
        "project_release": args.project_release,
        "input_jsonl": str(args.input_jsonl),
        "split_strategy": args.split_strategy,
        "counts": {"total": len(all_examples), "train": train_n, "val": val_n, "test": test_n},
        "avg_changed_lines": (
            sum(int(row.get("changed_lines", 0)) for row in all_examples) / len(all_examples)
            if all_examples
            else 0.0
        ),
        "metric_frequency": aggregate_metric_counts(all_examples),
        "output_files": {"train": str(train_path), "val": str(val_path), "test": str(test_path)},
    }
    metadata_path = out_root / "metadata.json"
    metadata_path.write_text(json.dumps(stats, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"[dataset] total={len(all_examples)} train={train_n} val={val_n} test={test_n}")
    print(f"[dataset] metadata -> {metadata_path}")


if __name__ == "__main__":
    main()
