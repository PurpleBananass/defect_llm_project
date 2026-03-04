#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from candidate_selector import CandidateRecord, select_best_candidate
from compile_gate import run_compile
from constraint_sanitizer import SanitizedConstraint, sanitize_constraints
from llm_client import LLMClient
from metric_verifier import run_metrics_command, verify_metrics
from patch_runner import (
    WorktreeSession,
    apply_patch,
    build_unified_diff_from_sources,
    extract_code_content,
)
from prompt_builder import build_fullfile_prompt, build_patch_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS_PATH = PROJECT_ROOT / "data" / "llm_prompts" / "final_prompts_RandomForest.json"
DEFAULT_TAGS_PATH = PROJECT_ROOT / "src" / "resolved_tags.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "llm_fixes_v2"
DEFAULT_HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical_dataset"
DEFAULT_REPOS_DIR = PROJECT_ROOT / "repos"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pilot patch-only LLM pipeline for Deflip")
    parser.add_argument("--project_release", type=str, required=True, help="e.g., activemq@0")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model", type=str, default="qwen2.5-coder:7b")
    parser.add_argument("--llm-provider", choices=["openai", "ollama", "openai_compatible"], default="ollama")
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--llm-api-key", type=str, default=None)
    parser.add_argument("--llm-timeout-sec", type=float, default=90.0)
    parser.add_argument("--max_attempts", type=int, default=3)
    parser.add_argument("--max_source_chars", type=int, default=120000)
    parser.add_argument("--metrics-cmd-template", type=str, required=True)
    parser.add_argument("--prompts-path", type=Path, default=DEFAULT_PROMPTS_PATH)
    parser.add_argument("--tags-path", type=Path, default=DEFAULT_TAGS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--baseline-source", choices=["dataset", "extractor"], default="dataset")
    parser.add_argument("--release-dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "release_dataset")
    return parser.parse_args()


def validate_metrics_template(template: str) -> None:
    if "/ABS/PATH/" in template:
        raise RuntimeError(
            "metrics-cmd-template still contains placeholder '/ABS/PATH/'. "
            "Replace it with a real extractor script path."
        )
    if "{file_path}" not in template:
        raise RuntimeError("metrics-cmd-template must include {file_path} placeholder")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dirs(base_out: Path, project_release: str) -> dict[str, Path]:
    root = base_out / project_release
    patches = root / "patches"
    logs = root / "logs"
    root.mkdir(parents=True, exist_ok=True)
    patches.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return {"root": root, "patches": patches, "logs": logs}


def parse_prompt_idx(prompt_id: str) -> int:
    try:
        return int(prompt_id.rsplit("_", 1)[1])
    except Exception:  # noqa: BLE001
        return 10**9


def select_prompts(prompts: list[dict], project_release: str, limit: int) -> list[dict]:
    project = project_release.split("@", 1)[0]
    prefix = f"{project_release}_"
    filtered = [
        entry
        for entry in prompts
        if entry.get("project") == project and str(entry.get("id", "")).startswith(prefix)
    ]
    filtered = sorted(filtered, key=lambda item: parse_prompt_idx(str(item.get("id", ""))))
    return filtered[:limit]


def resolve_tag(tags_map: dict[str, str], project_release: str) -> str:
    if project_release not in tags_map:
        raise RuntimeError(f"release tag not found for {project_release}")
    return tags_map[project_release]


def csv_escape_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=True)


def serialize_constraint(constraint: SanitizedConstraint) -> dict[str, Any]:
    return asdict(constraint)


def load_dataset_baselines(project_release: str, release_dataset_dir: Path) -> dict[int, dict[str, float]]:
    test_csv = release_dataset_dir / project_release / "test.csv"
    if not test_csv.exists():
        raise RuntimeError(f"dataset baseline file not found: {test_csv}")

    baselines: dict[int, dict[str, float]] = {}
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return baselines
        idx_col = reader.fieldnames[0]
        for row in reader:
            raw_idx = row.get(idx_col, "")
            try:
                idx = int(float(str(raw_idx)))
            except (TypeError, ValueError):
                continue

            metric_map: dict[str, float] = {}
            for key, raw_value in row.items():
                if key in (idx_col, "target"):
                    continue
                try:
                    metric_map[key.lower()] = float(raw_value)
                except (TypeError, ValueError):
                    continue
            baselines[idx] = metric_map
    return baselines


def process_single_entry(
    entry: dict,
    project_release: str,
    repo_root: Path,
    tag: str,
    historical_csv_path: Path,
    metrics_cmd_template: str,
    llm_client: LLMClient,
    paths: dict[str, Path],
    max_attempts: int,
    max_source_chars: int,
    baseline_source: str = "extractor",
    baseline_metrics: Optional[dict[str, float]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt_id = str(entry["id"])
    file_rel_path = str(entry["file"])
    raw_constraints = list(entry.get("instructions", []))

    sanitized = sanitize_constraints(raw_constraints, historical_csv_path)
    sanitized_constraints = sanitized.constraints
    dropped_constraints = [asdict(item) for item in sanitized.dropped]

    base_result = {
        "id": prompt_id,
        "file": file_rel_path,
        "tag": tag,
        "constraints_raw": csv_escape_json(raw_constraints),
        "constraints_used": csv_escape_json([serialize_constraint(item) for item in sanitized_constraints]),
        "dropped_constraints": csv_escape_json(dropped_constraints),
        "attempt_count": 0,
        "patch_apply_pass": False,
        "compile_pass": False,
        "metrics_pass": False,
        "metric_pass_ratio": 0.0,
        "chosen_attempt": "",
        "fail_reason": "",
    }

    log_payload: dict[str, Any] = {
        "id": prompt_id,
        "project_release": project_release,
        "file": file_rel_path,
        "tag": tag,
        "constraints_raw": raw_constraints,
        "constraints_used": [serialize_constraint(item) for item in sanitized_constraints],
        "dropped_constraints": dropped_constraints,
        "attempts": [],
    }

    if not sanitized_constraints:
        base_result["fail_reason"] = "no_actionable_constraints"
        return base_result, log_payload

    attempt_dir = paths["patches"] / prompt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)

    attempts: list[CandidateRecord] = []
    before_metrics: Optional[dict[str, float]] = None

    with WorktreeSession(repo_root, tag) as wt:
        assert wt.path is not None
        file_abs = wt.path / file_rel_path
        if not file_abs.exists():
            base_result["fail_reason"] = "file_missing_in_tagged_repo"
            return base_result, log_payload

        source_text = file_abs.read_text(encoding="utf-8", errors="ignore")
        if len(source_text) > max_source_chars:
            base_result["fail_reason"] = f"source_too_large:{len(source_text)}"
            return base_result, log_payload

        if baseline_source == "dataset":
            if baseline_metrics is None:
                base_result["fail_reason"] = "before_metrics_error:dataset_baseline_missing"
                log_payload["before_metrics_meta"] = {"source": "dataset"}
                log_payload["before_metrics_error"] = "dataset_baseline_missing"
                return base_result, log_payload
            before_metrics = baseline_metrics
            before_error = None
            before_meta = {"source": "dataset_test_csv"}
        else:
            before_metrics, before_error, before_meta = run_metrics_command(
                metrics_cmd_template,
                file_path=file_abs,
                repo_root=wt.path,
                tag=tag,
            )
        log_payload["before_metrics_meta"] = before_meta
        log_payload["before_metrics_error"] = before_error
        if before_error is not None or before_metrics is None:
            base_result["fail_reason"] = f"before_metrics_error:{before_error}"
            return base_result, log_payload

        for attempt_idx in range(1, max_attempts + 1):
            prompt = build_patch_prompt(file_rel_path, source_text, sanitized_constraints)
            llm_result = llm_client.generate_diff(prompt)

            attempt_log: dict[str, Any] = {
                "attempt_idx": attempt_idx,
                "llm_finish_reason": llm_result.finish_reason,
                "llm_token_usage": llm_result.token_usage,
                "llm_api_error": llm_result.api_error,
                "llm_error_classification": llm_result.error_classification,
                "llm_complete_diff": llm_result.is_complete_diff,
            }

            candidate = CandidateRecord(
                attempt_idx=attempt_idx,
                patch_apply_pass=False,
                compile_pass=False,
                metrics_pass=False,
                metric_pass_ratio=0.0,
                metric_pass_count=0,
                total_metrics=len(sanitized_constraints),
                diff_bytes=0,
                changed_lines=0,
                fail_reason="unknown",
            )

            if llm_result.api_error:
                candidate.fail_reason = f"llm_api_error:{llm_result.error_classification}"
                attempts.append(candidate)
                attempt_log["fail_reason"] = candidate.fail_reason
                log_payload["attempts"].append(attempt_log)
                continue

            patch_apply = apply_patch(wt.path, llm_result.output_text)
            candidate.diff_bytes = patch_apply.diff_bytes
            candidate.changed_lines = patch_apply.changed_lines
            candidate.patch_apply_pass = patch_apply.applied

            if patch_apply.patch_text:
                (attempt_dir / f"attempt_{attempt_idx}.patch").write_text(
                    patch_apply.patch_text,
                    encoding="utf-8",
                )

            attempt_log["patch_apply"] = {
                "applied": patch_apply.applied,
                "reason": patch_apply.reason,
                "stderr": patch_apply.stderr,
                "changed_files": patch_apply.changed_files,
                "changed_lines": patch_apply.changed_lines,
                "diff_bytes": patch_apply.diff_bytes,
            }

            if not patch_apply.applied:
                # Fallback: request full updated file and synthesize a valid diff locally.
                fallback_prompt = build_fullfile_prompt(file_rel_path, source_text, sanitized_constraints)
                fallback_result = llm_client.generate_text(
                    fallback_prompt,
                    system_prompt="Return only the complete updated Java file content.",
                )
                attempt_log["fallback_fullfile"] = {
                    "finish_reason": fallback_result.finish_reason,
                    "token_usage": fallback_result.token_usage,
                    "api_error": fallback_result.api_error,
                    "error_classification": fallback_result.error_classification,
                }

                if fallback_result.api_error:
                    candidate.fail_reason = f"fallback_llm_api_error:{fallback_result.error_classification}"
                    attempts.append(candidate)
                    attempt_log["fail_reason"] = candidate.fail_reason
                    log_payload["attempts"].append(attempt_log)
                    wt.reset_clean()
                    continue

                updated_source = extract_code_content(fallback_result.output_text)
                synthesized_patch = build_unified_diff_from_sources(
                    file_rel_path=file_rel_path,
                    original_source=source_text,
                    updated_source=updated_source,
                )
                if not synthesized_patch:
                    candidate.fail_reason = "fallback_no_source_change"
                    attempts.append(candidate)
                    attempt_log["fail_reason"] = candidate.fail_reason
                    log_payload["attempts"].append(attempt_log)
                    wt.reset_clean()
                    continue

                fallback_apply = apply_patch(wt.path, synthesized_patch)
                candidate.diff_bytes = fallback_apply.diff_bytes
                candidate.changed_lines = fallback_apply.changed_lines
                candidate.patch_apply_pass = fallback_apply.applied
                if fallback_apply.patch_text:
                    (attempt_dir / f"attempt_{attempt_idx}.patch").write_text(
                        fallback_apply.patch_text,
                        encoding="utf-8",
                    )
                attempt_log["fallback_patch_apply"] = {
                    "applied": fallback_apply.applied,
                    "reason": fallback_apply.reason,
                    "stderr": fallback_apply.stderr,
                    "changed_files": fallback_apply.changed_files,
                    "changed_lines": fallback_apply.changed_lines,
                    "diff_bytes": fallback_apply.diff_bytes,
                }
                if not fallback_apply.applied:
                    candidate.fail_reason = f"patch_apply_failed:{fallback_apply.reason}"
                    attempts.append(candidate)
                    attempt_log["fail_reason"] = candidate.fail_reason
                    log_payload["attempts"].append(attempt_log)
                    wt.reset_clean()
                    continue

            compile_result = run_compile(wt.path, file_rel_path)
            candidate.compile_pass = compile_result.success
            attempt_log["compile"] = asdict(compile_result)
            if not compile_result.success:
                candidate.fail_reason = "compile_failed"
                attempts.append(candidate)
                attempt_log["fail_reason"] = candidate.fail_reason
                log_payload["attempts"].append(attempt_log)
                wt.reset_clean()
                continue

            after_metrics, after_error, after_meta = run_metrics_command(
                metrics_cmd_template,
                file_path=file_abs,
                repo_root=wt.path,
                tag=tag,
            )
            attempt_log["after_metrics_meta"] = after_meta
            attempt_log["after_metrics_error"] = after_error
            if after_error is not None or after_metrics is None:
                candidate.fail_reason = f"after_metrics_error:{after_error}"
                attempts.append(candidate)
                attempt_log["fail_reason"] = candidate.fail_reason
                log_payload["attempts"].append(attempt_log)
                wt.reset_clean()
                continue

            metric_check = verify_metrics(sanitized_constraints, before_metrics, after_metrics)
            candidate.metrics_pass = metric_check.passed
            candidate.metric_pass_ratio = metric_check.pass_ratio
            candidate.metric_pass_count = metric_check.passed_count
            attempt_log["metric_check"] = metric_check.to_json()

            if not metric_check.passed:
                candidate.fail_reason = "metric_direction_or_progress_failed"
            else:
                candidate.fail_reason = ""

            attempts.append(candidate)
            attempt_log["fail_reason"] = candidate.fail_reason
            log_payload["attempts"].append(attempt_log)
            wt.reset_clean()

    decision, chosen = select_best_candidate(attempts)
    base_result["attempt_count"] = len(attempts)
    base_result["patch_apply_pass"] = decision.patch_apply_pass
    base_result["compile_pass"] = decision.compile_pass
    base_result["metrics_pass"] = decision.metrics_pass
    base_result["metric_pass_ratio"] = decision.metric_pass_ratio
    base_result["chosen_attempt"] = decision.chosen_attempt if decision.chosen_attempt is not None else ""
    base_result["fail_reason"] = decision.fail_reason
    log_payload["decision"] = asdict(decision)
    if chosen is not None:
        log_payload["chosen_candidate"] = asdict(chosen)

    return base_result, log_payload


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = [
        "id",
        "file",
        "tag",
        "constraints_raw",
        "constraints_used",
        "dropped_constraints",
        "attempt_count",
        "patch_apply_pass",
        "compile_pass",
        "metrics_pass",
        "metric_pass_ratio",
        "chosen_attempt",
        "fail_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    validate_metrics_template(args.metrics_cmd_template)
    project_release = args.project_release
    project = project_release.split("@", 1)[0]

    prompts = load_json(args.prompts_path)
    tags_map = load_json(args.tags_path)
    tag = resolve_tag(tags_map, project_release)
    selected = select_prompts(prompts, project_release, args.limit)

    if not selected:
        raise RuntimeError(f"no prompts selected for {project_release}")

    historical_csv = DEFAULT_HISTORICAL_DIR / f"{project_release}.csv"
    if not historical_csv.exists():
        raise RuntimeError(f"historical bounds file not found: {historical_csv}")

    repo_root = args.repos_dir / project
    if not repo_root.exists():
        raise RuntimeError(f"repo not found: {repo_root}")

    baseline_map: dict[int, dict[str, float]] = {}
    if args.baseline_source == "dataset":
        baseline_map = load_dataset_baselines(project_release, args.release_dataset_dir)

    paths = ensure_dirs(args.out_dir, project_release)
    llm = LLMClient(
        model=args.model,
        provider=args.llm_provider,
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        request_timeout_sec=args.llm_timeout_sec,
        max_tokens=8000,
        max_api_retries=3,
        max_continuations=2,
        temperature=0.0,
    )

    rows: list[dict[str, Any]] = []
    for entry in selected:
        row, log_payload = process_single_entry(
            entry=entry,
            project_release=project_release,
            repo_root=repo_root,
            tag=tag,
            historical_csv_path=historical_csv,
            metrics_cmd_template=args.metrics_cmd_template,
            llm_client=llm,
            paths=paths,
            max_attempts=args.max_attempts,
            max_source_chars=args.max_source_chars,
            baseline_source=args.baseline_source,
            baseline_metrics=baseline_map.get(parse_prompt_idx(str(entry["id"]))) if args.baseline_source == "dataset" else None,
        )
        rows.append(row)
        log_file = paths["logs"] / f"{entry['id']}.json"
        log_file.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
        # Write progress incrementally so interrupted runs keep partial results.
        write_results_csv(paths["root"] / "results.csv", rows)

    print(f"Completed {len(rows)} prompts for {project_release}.")
    print(f"Results: {paths['root'] / 'results.csv'}")


if __name__ == "__main__":
    main()
