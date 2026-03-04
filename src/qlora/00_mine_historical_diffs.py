#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from constraint_sanitizer import FROZEN_METRICS
from metrics_extractor_basic import compute_metrics_from_text


PROJECT_ROOT = SRC_ROOT.parent
DEFAULT_REPOS_DIR = PROJECT_ROOT / "repos"
DEFAULT_TAGS_PATH = SRC_ROOT / "resolved_tags.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "qlora" / "raw"


@dataclass
class MiningStats:
    commits_seen: int = 0
    commits_with_parent: int = 0
    file_candidates: int = 0
    records_written: int = 0
    skipped_non_modified: int = 0
    skipped_test_file: int = 0
    skipped_large_file: int = 0
    skipped_no_diff: int = 0
    skipped_metric_static: int = 0
    skipped_decode_error: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine historical Java diffs with metric deltas for QLoRA")
    parser.add_argument("--project_release", required=True, help="e.g., activemq@0")
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--tags-path", type=Path, default=DEFAULT_TAGS_PATH)
    parser.add_argument("--until-ref", type=str, default="")
    parser.add_argument("--since-ref", type=str, default="")
    parser.add_argument("--max-commits", type=int, default=4000)
    parser.add_argument("--max-files-per-commit", type=int, default=25)
    parser.add_argument("--max-file-chars", type=int, default=120000)
    parser.add_argument("--min-changed-lines", type=int, default=2)
    parser.add_argument("--min-abs-metric-delta", type=float, default=0.0)
    parser.add_argument("--editable-only", dest="editable_only", action="store_true")
    parser.add_argument("--include-noneditable", dest="editable_only", action="store_false")
    parser.add_argument("--include-tests", action="store_true")
    parser.add_argument("--first-parent", dest="first_parent", action="store_true")
    parser.add_argument("--full-history", dest="first_parent", action="store_false")
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.set_defaults(editable_only=True, first_parent=True)
    return parser.parse_args()


def run_git(repo_root: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git command failed ({' '.join(args)}): {proc.stderr.strip()[:400]}"
        )
    return proc


def resolve_until_ref(project_release: str, tags_path: Path, explicit_ref: str) -> str:
    if explicit_ref:
        return explicit_ref
    with tags_path.open("r", encoding="utf-8") as handle:
        tags = json.load(handle)
    if project_release not in tags:
        raise RuntimeError(f"no tag found for {project_release} in {tags_path}")
    return str(tags[project_release])


def list_commits(
    repo_root: Path,
    *,
    until_ref: str,
    since_ref: str,
    first_parent: bool,
    max_commits: int,
) -> list[str]:
    range_spec = f"{since_ref}..{until_ref}" if since_ref else until_ref
    cmd = ["rev-list", "--reverse"]
    if first_parent:
        cmd.append("--first-parent")
    cmd.append(range_spec)
    out = run_git(repo_root, cmd).stdout
    commits = [line.strip() for line in out.splitlines() if line.strip()]
    if max_commits > 0 and len(commits) > max_commits:
        commits = commits[-max_commits:]
    return commits


def first_parent_of_commit(repo_root: Path, commit: str) -> Optional[str]:
    line = run_git(repo_root, ["rev-list", "--parents", "-n", "1", commit]).stdout.strip()
    parts = [token for token in line.split(" ") if token]
    if len(parts) < 2:
        return None
    return parts[1]


def commit_meta(repo_root: Path, commit: str) -> dict[str, str]:
    fmt = "%H%x09%ct%x09%an%x09%s"
    line = run_git(repo_root, ["show", "-s", f"--format={fmt}", commit]).stdout.strip()
    parts = line.split("\t", 3)
    if len(parts) < 4:
        return {"hash": commit, "ts": "0", "author": "", "subject": ""}
    return {"hash": parts[0], "ts": parts[1], "author": parts[2], "subject": parts[3]}


def list_java_changes(
    repo_root: Path,
    parent: str,
    commit: str,
    *,
    include_tests: bool,
    max_files_per_commit: int,
) -> list[str]:
    proc = run_git(
        repo_root,
        [
            "diff-tree",
            "--no-commit-id",
            "--name-status",
            "-r",
            "--diff-filter=AM",
            parent,
            commit,
            "--",
            ":(glob)**/*.java",
        ],
    )
    selected: list[str] = []
    for raw in proc.stdout.splitlines():
        row = raw.strip()
        if not row:
            continue
        fields = row.split("\t")
        if len(fields) < 2:
            continue
        status = fields[0].strip()
        path = fields[-1].strip()
        if status != "M":
            continue
        if not include_tests and "/test/" in f"/{path}/":
            continue
        selected.append(path)
        if len(selected) >= max_files_per_commit:
            break
    return selected


def read_file_at_ref(repo_root: Path, ref: str, rel_path: str) -> Optional[str]:
    proc = run_git(repo_root, ["show", f"{ref}:{rel_path}"], check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout


def build_unified_diff(rel_path: str, before: str, after: str) -> str:
    lines = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{rel_path}",
        tofile=f"b/{rel_path}",
        n=3,
    )
    return "".join(lines)


def count_changed_lines(diff_text: str) -> int:
    changed = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") or line.startswith("-"):
            changed += 1
    return changed


def compute_metric_deltas(
    before_metrics: Dict[str, float],
    after_metrics: Dict[str, float],
    *,
    min_abs_metric_delta: float,
) -> Dict[str, float]:
    deltas: Dict[str, float] = {}
    for metric in sorted(set(before_metrics.keys()) | set(after_metrics.keys())):
        before_value = float(before_metrics.get(metric, 0.0))
        after_value = float(after_metrics.get(metric, 0.0))
        delta = after_value - before_value
        if abs(delta) < min_abs_metric_delta:
            continue
        deltas[metric] = delta
    return deltas


def editable_deltas(deltas: Dict[str, float]) -> Dict[str, float]:
    return {k: v for k, v in deltas.items() if k.lower() not in FROZEN_METRICS}


def jsonl_writer(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    args = parse_args()

    project, _ = args.project_release.split("@", 1)
    repo_root = args.repos_dir / project
    if not repo_root.exists():
        raise RuntimeError(f"repo not found: {repo_root}")

    until_ref = resolve_until_ref(args.project_release, args.tags_path, args.until_ref)

    out_jsonl = args.out_jsonl
    if out_jsonl is None:
        out_jsonl = DEFAULT_OUT_DIR / f"{args.project_release}_historical_diffs.jsonl"
    summary_json = args.summary_json
    if summary_json is None:
        summary_json = out_jsonl.with_suffix(".summary.json")

    commits = list_commits(
        repo_root,
        until_ref=until_ref,
        since_ref=args.since_ref,
        first_parent=args.first_parent,
        max_commits=args.max_commits,
    )

    stats = MiningStats()
    rows: list[dict] = []

    for idx, commit in enumerate(commits, start=1):
        stats.commits_seen += 1
        parent = first_parent_of_commit(repo_root, commit)
        if parent is None:
            continue
        stats.commits_with_parent += 1

        meta = commit_meta(repo_root, commit)
        changed_files = list_java_changes(
            repo_root,
            parent,
            commit,
            include_tests=args.include_tests,
            max_files_per_commit=args.max_files_per_commit,
        )

        for rel_path in changed_files:
            stats.file_candidates += 1

            before = read_file_at_ref(repo_root, parent, rel_path)
            after = read_file_at_ref(repo_root, commit, rel_path)
            if before is None or after is None:
                stats.skipped_decode_error += 1
                continue

            if len(before) > args.max_file_chars or len(after) > args.max_file_chars:
                stats.skipped_large_file += 1
                continue

            diff_text = build_unified_diff(rel_path, before, after)
            changed_lines = count_changed_lines(diff_text)
            if not diff_text.strip() or changed_lines < args.min_changed_lines:
                stats.skipped_no_diff += 1
                continue

            metrics_before = compute_metrics_from_text(before)
            metrics_after = compute_metrics_from_text(after)
            all_deltas = compute_metric_deltas(
                metrics_before,
                metrics_after,
                min_abs_metric_delta=args.min_abs_metric_delta,
            )
            if not all_deltas:
                stats.skipped_metric_static += 1
                continue

            editable = editable_deltas(all_deltas)
            if args.editable_only and not editable:
                stats.skipped_metric_static += 1
                continue

            record_id = f"{args.project_release}:{commit[:12]}:{len(rows)}"
            rows.append(
                {
                    "id": record_id,
                    "project": project,
                    "project_release": args.project_release,
                    "release_tag": until_ref,
                    "commit": meta["hash"],
                    "parent": parent,
                    "commit_ts": int(meta["ts"]),
                    "author": meta["author"],
                    "subject": meta["subject"],
                    "file_path": rel_path,
                    "changed_lines": changed_lines,
                    "before_code": before,
                    "after_code": after,
                    "unified_diff": diff_text,
                    "metrics_before": metrics_before,
                    "metrics_after": metrics_after,
                    "metric_deltas": all_deltas,
                    "editable_metric_deltas": editable,
                }
            )
            stats.records_written += 1

        if idx % 100 == 0:
            print(
                f"[mine] commits={idx}/{len(commits)} records={stats.records_written} file_candidates={stats.file_candidates}",
                flush=True,
            )

    jsonl_writer(out_jsonl, rows)
    summary = asdict(stats)
    summary.update(
        {
            "project_release": args.project_release,
            "repo_root": str(repo_root),
            "until_ref": until_ref,
            "since_ref": args.since_ref,
            "out_jsonl": str(out_jsonl),
            "record_count": len(rows),
        }
    )
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"[mine] wrote {len(rows)} records -> {out_jsonl}")
    print(f"[mine] summary -> {summary_json}")


if __name__ == "__main__":
    main()
