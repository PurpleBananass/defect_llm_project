from __future__ import annotations

from typing import Iterable

from constraint_sanitizer import SanitizedConstraint


def _format_constraints(constraints: Iterable[SanitizedConstraint]) -> str:
    lines = []
    for c in constraints:
        lines.append(
            f"- {c.metric_name}: {c.direction} from {c.current_value:.6g} toward {c.clamped_target_value:.6g}"
        )
    return "\n".join(lines)


def build_patch_prompt(file_path: str, source_code: str, constraints: list[SanitizedConstraint]) -> str:
    rules = _format_constraints(constraints)
    return f"""You are a senior Java refactoring engineer.
Your task is to produce a MINIMAL unified diff patch for one file.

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


def build_fullfile_prompt(file_path: str, source_code: str, constraints: list[SanitizedConstraint]) -> str:
    rules = _format_constraints(constraints)
    return f"""You are a senior Java refactoring engineer.
Refactor the following Java file while preserving behavior.

Target file: {file_path}

Hard requirements:
1. Keep behavior functionally equivalent.
2. Do not change package/class names.
3. Do not change public/protected method signatures.
4. Do not add TODOs, placeholders, pseudo-code, or stubs.
5. Keep edits as small as possible.
6. Output ONLY the complete updated Java source code for this file (no explanation).

Metric direction targets:
{rules}

Original file content:
-----BEGIN FILE-----
{source_code}
-----END FILE-----
"""
