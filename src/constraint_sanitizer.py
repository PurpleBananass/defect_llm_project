from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


INSTRUCTION_RE = re.compile(
    r"^\s*-?\s*([A-Za-z0-9_]+)\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*->\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$"
)


# Process/ownership/history metrics that cannot be changed by source refactoring.
FROZEN_METRICS = {
    "adev",
    "avg_dev",
    "nrev",
    "ncommits",
    "churn",
    "age",
    "exp",
    "hdev",
    "sc",
    "ndev",
    "major",
    "minor",
    "comm",
    "added_lines",
    "del_lines",
    "ddev",
    "minor_commit",
    "minor_line",
    "major_commit",
    "major_line",
    "own_commit",
    "own_line",
    # Volumetric/noisy metrics explicitly frozen in NICE generator.
    "avgcyclomatic",
    "avgline",
    "countline",
    "countsemicolon",
    "countstmt",
    "loc",
}


@dataclass
class MetricBounds:
    name: str
    max_change: Optional[float]
    max_value: Optional[float]
    dtype: str

    @property
    def is_integer(self) -> bool:
        return self.dtype.lower().startswith("int")


@dataclass
class SanitizedConstraint:
    raw_instruction: str
    metric_original: str
    metric_key: str
    metric_name: str
    current_value: float
    target_value: float
    clamped_target_value: float
    direction: str  # "increase" | "decrease"
    bounded_by_history: bool


@dataclass
class DroppedConstraint:
    raw_instruction: str
    reason: str


@dataclass
class SanitizationOutput:
    constraints: List[SanitizedConstraint]
    dropped: List[DroppedConstraint]


def _safe_float(value: str) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def load_historical_bounds(csv_path: Path) -> Dict[str, MetricBounds]:
    bounds: Dict[str, MetricBounds] = {}
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return bounds
        metric_col = reader.fieldnames[0]
        for row in reader:
            raw_name = (row.get(metric_col) or "").strip()
            if not raw_name:
                continue
            key = raw_name.lower()
            bounds[key] = MetricBounds(
                name=raw_name,
                max_change=_safe_float(row.get("max change")),
                max_value=_safe_float(row.get("max value")),
                dtype=(row.get("dtype") or "").strip(),
            )
    return bounds


def parse_instruction(text: str) -> Optional[tuple[str, float, float]]:
    match = INSTRUCTION_RE.match(text)
    if not match:
        return None
    metric, current, target = match.groups()
    return metric, float(current), float(target)


def _canonical_metric_name(metric: str, bounds: Dict[str, MetricBounds]) -> tuple[str, str]:
    key = metric.lower()
    if key in bounds:
        return key, bounds[key].name
    return key, metric


def _round_if_integer(value: float, is_integer: bool) -> float:
    return float(round(value)) if is_integer else float(value)


def _feasible_clamp(
    current: float,
    target: float,
    direction: str,
    bounds: Optional[MetricBounds],
) -> tuple[float, bool]:
    if bounds is None or bounds.max_change is None or bounds.max_change <= 0:
        return target, False

    desired_delta = abs(target - current)
    capped_delta = min(desired_delta, bounds.max_change)
    clamped = current + capped_delta if direction == "increase" else current - capped_delta

    if bounds.max_value is not None:
        clamped = min(clamped, bounds.max_value)
    clamped = max(clamped, 0.0)

    clamped = _round_if_integer(clamped, bounds.is_integer)
    current_adj = _round_if_integer(current, bounds.is_integer)

    # Keep monotonic movement if rounding collapses to current.
    if direction == "increase" and clamped <= current_adj and capped_delta > 0:
        clamped = current_adj + 1.0 if bounds.is_integer else current_adj + min(capped_delta, 1e-6)
    elif direction == "decrease" and clamped >= current_adj and capped_delta > 0:
        clamped = current_adj - 1.0 if bounds.is_integer else max(0.0, current_adj - min(capped_delta, 1e-6))

    if bounds.max_value is not None:
        clamped = min(clamped, bounds.max_value)
    clamped = max(clamped, 0.0)
    return float(clamped), True


def sanitize_constraints(
    instructions: List[str],
    historical_csv_path: Path,
) -> SanitizationOutput:
    bounds = load_historical_bounds(historical_csv_path)
    sanitized: List[SanitizedConstraint] = []
    dropped: List[DroppedConstraint] = []

    for raw in instructions:
        parsed = parse_instruction(raw)
        if parsed is None:
            dropped.append(DroppedConstraint(raw_instruction=raw, reason="invalid_format"))
            continue

        metric_raw, current, target = parsed
        metric_key, metric_name = _canonical_metric_name(metric_raw, bounds)

        if metric_key in FROZEN_METRICS:
            dropped.append(DroppedConstraint(raw_instruction=raw, reason="non_editable_metric"))
            continue
        if math.isclose(current, target, rel_tol=0, abs_tol=1e-12):
            dropped.append(DroppedConstraint(raw_instruction=raw, reason="no_change_requested"))
            continue

        direction = "increase" if target > current else "decrease"
        metric_bounds = bounds.get(metric_key)

        clamped_target, bounded = _feasible_clamp(
            current=current,
            target=target,
            direction=direction,
            bounds=metric_bounds,
        )

        if direction == "increase" and clamped_target <= current:
            dropped.append(DroppedConstraint(raw_instruction=raw, reason="no_feasible_increase"))
            continue
        if direction == "decrease" and clamped_target >= current:
            dropped.append(DroppedConstraint(raw_instruction=raw, reason="no_feasible_decrease"))
            continue

        sanitized.append(
            SanitizedConstraint(
                raw_instruction=raw,
                metric_original=metric_raw,
                metric_key=metric_key,
                metric_name=metric_name,
                current_value=current,
                target_value=target,
                clamped_target_value=clamped_target,
                direction=direction,
                bounded_by_history=bounded,
            )
        )

    return SanitizationOutput(constraints=sanitized, dropped=dropped)
