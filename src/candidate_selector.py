from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class CandidateRecord:
    attempt_idx: int
    patch_apply_pass: bool
    compile_pass: bool
    metrics_pass: bool
    metric_pass_ratio: float
    metric_pass_count: int
    total_metrics: int
    diff_bytes: int
    changed_lines: int
    fail_reason: str


@dataclass
class FinalDecision:
    chosen_attempt: Optional[int]
    patch_apply_pass: bool
    compile_pass: bool
    metrics_pass: bool
    metric_pass_ratio: float
    fail_reason: str


def select_best_candidate(attempts: list[CandidateRecord]) -> tuple[FinalDecision, Optional[CandidateRecord]]:
    if not attempts:
        return (
            FinalDecision(
                chosen_attempt=None,
                patch_apply_pass=False,
                compile_pass=False,
                metrics_pass=False,
                metric_pass_ratio=0.0,
                fail_reason="no_attempts",
            ),
            None,
        )

    eligible = [a for a in attempts if a.patch_apply_pass and a.compile_pass and a.metrics_pass]
    if eligible:
        best = sorted(
            eligible,
            key=lambda item: (-item.metric_pass_count, item.diff_bytes, item.changed_lines, item.attempt_idx),
        )[0]
        return (
            FinalDecision(
                chosen_attempt=best.attempt_idx,
                patch_apply_pass=True,
                compile_pass=True,
                metrics_pass=True,
                metric_pass_ratio=best.metric_pass_ratio,
                fail_reason="",
            ),
            best,
        )

    # If none are fully eligible, select the strongest partial attempt for diagnostics.
    best_partial = sorted(
        attempts,
        key=lambda item: (
            int(item.patch_apply_pass),
            int(item.compile_pass),
            item.metric_pass_ratio,
            -item.diff_bytes,
            -item.changed_lines,
        ),
        reverse=True,
    )[0]
    return (
        FinalDecision(
            chosen_attempt=best_partial.attempt_idx,
            patch_apply_pass=best_partial.patch_apply_pass,
            compile_pass=best_partial.compile_pass,
            metrics_pass=best_partial.metrics_pass,
            metric_pass_ratio=best_partial.metric_pass_ratio,
            fail_reason=best_partial.fail_reason,
        ),
        best_partial,
    )
