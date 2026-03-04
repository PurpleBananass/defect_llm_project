from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

from constraint_sanitizer import SanitizedConstraint


@dataclass
class PerMetricStatus:
    metric: str
    before: Optional[float]
    after: Optional[float]
    target: float
    direction: str
    moved_correct_direction: bool
    positive_progress: bool
    passed: bool
    error: Optional[str]


@dataclass
class MetricCheckResult:
    passed: bool
    pass_ratio: float
    passed_count: int
    total_count: int
    details: list[PerMetricStatus]
    error: Optional[str]

    def to_json(self) -> dict:
        return {
            "passed": self.passed,
            "pass_ratio": self.pass_ratio,
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "details": [asdict(item) for item in self.details],
            "error": self.error,
        }


def _extract_json_blob(text: str) -> Optional[str]:
    payload = text.strip()
    if not payload:
        return None
    if payload.startswith("{") and payload.endswith("}"):
        return payload
    matches = re.findall(r"\{.*\}", payload, flags=re.DOTALL)
    if not matches:
        return None
    return matches[-1]


def parse_metrics_output(stdout: str) -> tuple[Optional[Dict[str, float]], Optional[str]]:
    blob = _extract_json_blob(stdout)
    if blob is None:
        return None, "no_json_payload"

    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not isinstance(parsed, dict):
        return None, "json_not_object"

    normalized: Dict[str, float] = {}
    for key, value in parsed.items():
        try:
            normalized[key.lower()] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized, None


def run_metrics_command(
    cmd_template: str,
    file_path: Path,
    repo_root: Path,
    tag: str,
    timeout_sec: int = 120,
) -> tuple[Optional[Dict[str, float]], Optional[str], dict]:
    formatted = cmd_template.format(
        file_path=str(file_path),
        repo_root=str(repo_root),
        tag=tag,
    )
    proc = subprocess.run(
        formatted,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    metadata = {
        "command": formatted,
        "returncode": proc.returncode,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
    }
    if proc.returncode != 0:
        return None, "metrics_command_failed", metadata

    parsed, parse_error = parse_metrics_output(proc.stdout)
    if parse_error is not None:
        return None, parse_error, metadata
    return parsed, None, metadata


def verify_metrics(
    constraints: list[SanitizedConstraint],
    before: Dict[str, float],
    after: Dict[str, float],
) -> MetricCheckResult:
    statuses: list[PerMetricStatus] = []
    passed_count = 0

    for constraint in constraints:
        key = constraint.metric_key
        before_value = before.get(key)
        after_value = after.get(key)

        if before_value is None or after_value is None:
            statuses.append(
                PerMetricStatus(
                    metric=constraint.metric_name,
                    before=before_value,
                    after=after_value,
                    target=constraint.clamped_target_value,
                    direction=constraint.direction,
                    moved_correct_direction=False,
                    positive_progress=False,
                    passed=False,
                    error="missing_metric",
                )
            )
            continue

        if constraint.direction == "increase":
            moved_correct = after_value > before_value
        else:
            moved_correct = after_value < before_value

        before_distance = abs(constraint.clamped_target_value - before_value)
        after_distance = abs(constraint.clamped_target_value - after_value)
        positive_progress = after_distance < before_distance
        passed = moved_correct and positive_progress
        if passed:
            passed_count += 1

        statuses.append(
            PerMetricStatus(
                metric=constraint.metric_name,
                before=before_value,
                after=after_value,
                target=constraint.clamped_target_value,
                direction=constraint.direction,
                moved_correct_direction=moved_correct,
                positive_progress=positive_progress,
                passed=passed,
                error=None,
            )
        )

    total = len(constraints)
    pass_ratio = (passed_count / total) if total else 0.0
    return MetricCheckResult(
        passed=(passed_count == total and total > 0),
        pass_ratio=pass_ratio,
        passed_count=passed_count,
        total_count=total,
        details=statuses,
        error=None,
    )
