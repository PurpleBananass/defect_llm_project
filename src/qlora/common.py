from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from constraint_sanitizer import FROZEN_METRICS


SYSTEM_PROMPT = "Return only unified diff text and nothing else."


@dataclass
class MetricTarget:
    metric: str
    before: float
    after: float
    delta: float
    direction: str

    def to_json(self) -> dict:
        return asdict(self)


def _safe_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def derive_metric_targets(
    metrics_before: Dict[str, float],
    metrics_after: Dict[str, float],
    metric_deltas: Dict[str, float],
    *,
    max_constraints: int,
    min_abs_delta: float,
    editable_only: bool,
) -> List[MetricTarget]:
    selected: List[MetricTarget] = []
    if not metric_deltas:
        return selected

    sorted_items = sorted(metric_deltas.items(), key=lambda item: abs(item[1]), reverse=True)
    for metric, raw_delta in sorted_items:
        if editable_only and metric.lower() in FROZEN_METRICS:
            continue
        delta = _safe_float(raw_delta)
        if delta is None:
            continue
        if abs(delta) < min_abs_delta:
            continue

        before_val = _safe_float(metrics_before.get(metric))
        after_val = _safe_float(metrics_after.get(metric))
        if before_val is None or after_val is None:
            continue
        if after_val == before_val:
            continue

        direction = "increase" if after_val > before_val else "decrease"
        selected.append(
            MetricTarget(
                metric=metric,
                before=before_val,
                after=after_val,
                delta=after_val - before_val,
                direction=direction,
            )
        )
        if len(selected) >= max_constraints:
            break

    return selected


def format_metric_targets(targets: Iterable[MetricTarget]) -> str:
    lines = []
    for target in targets:
        lines.append(
            f"- {target.metric}: {target.direction} from {target.before:.6g} toward {target.after:.6g}"
        )
    return "\n".join(lines)


def build_patch_prompt(file_path: str, source_code: str, targets: List[MetricTarget]) -> str:
    rules = format_metric_targets(targets)
    return f"""You are a senior Java refactoring engineer.
Your task is to produce a minimal unified diff patch for exactly one file.

Target file: {file_path}

Hard requirements:
1. Output ONLY valid unified diff text. No explanations. No markdown fences.
2. Keep behavior functionally equivalent.
3. Do not change package/class names.
4. Do not change public/protected method signatures.
5. Do not add TODOs, placeholders, pseudo-code, or stubs.
6. Keep edits as small as possible and limited to this file.

Metric direction targets:
{rules}

Unified diff format example:
--- a/{file_path}
+++ b/{file_path}
@@
-old line
+new line

Original file content:
-----BEGIN FILE-----
{source_code}
-----END FILE-----
"""
