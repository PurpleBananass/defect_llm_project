from __future__ import annotations

import shutil
import subprocess
import tempfile
import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class PatchApplyResult:
    applied: bool
    reason: str
    patch_text: str
    changed_files: list[str]
    changed_lines: int
    diff_bytes: int
    stderr: str


class WorktreeSession:
    def __init__(self, repo_root: Path, tag: str) -> None:
        self.repo_root = repo_root
        self.tag = tag
        self.path: Optional[Path] = None

    def __enter__(self) -> "WorktreeSession":
        tmp_dir = Path(tempfile.mkdtemp(prefix="deflip_wt_", dir="/tmp"))
        cmd = ["git", "-C", str(self.repo_root), "worktree", "add", "--detach", str(tmp_dir), self.tag]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f"failed to create worktree: {proc.stderr.strip()}")
        self.path = tmp_dir
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        if self.path is None:
            return
        subprocess.run(
            ["git", "-C", str(self.repo_root), "worktree", "remove", "--force", str(self.path)],
            capture_output=True,
            text=True,
        )
        shutil.rmtree(self.path, ignore_errors=True)
        self.path = None

    def reset_clean(self) -> None:
        if self.path is None:
            return
        subprocess.run(["git", "-C", str(self.path), "reset", "--hard"], capture_output=True, text=True)
        subprocess.run(["git", "-C", str(self.path), "clean", "-fd"], capture_output=True, text=True)


def extract_unified_diff(text: str) -> str:
    lines = text.splitlines()
    filtered: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        filtered.append(line)

    start_idx = None
    for idx, line in enumerate(filtered):
        if line.startswith("diff --git ") or line.startswith("--- "):
            start_idx = idx
            break

    if start_idx is None:
        return ""
    return "\n".join(filtered[start_idx:]).strip() + "\n"


def extract_code_content(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""

    # Prefer fenced code blocks when present.
    lines = stripped.splitlines()
    in_fence = False
    fence_lines: list[str] = []
    collected_blocks: list[str] = []
    for line in lines:
        token = line.strip()
        if token.startswith("```"):
            if in_fence:
                collected_blocks.append("\n".join(fence_lines))
                fence_lines = []
                in_fence = False
            else:
                in_fence = True
            continue
        if in_fence:
            fence_lines.append(line)
    if collected_blocks:
        # use the largest fenced block
        return max(collected_blocks, key=len).strip() + "\n"

    return stripped + "\n"


def build_unified_diff_from_sources(file_rel_path: str, original_source: str, updated_source: str) -> str:
    if updated_source == original_source:
        return ""
    diff_lines = difflib.unified_diff(
        original_source.splitlines(keepends=True),
        updated_source.splitlines(keepends=True),
        fromfile=f"a/{file_rel_path}",
        tofile=f"b/{file_rel_path}",
        n=3,
    )
    return "".join(diff_lines)


def validate_unified_diff(patch_text: str) -> tuple[bool, str]:
    if not patch_text.strip():
        return False, "empty_patch"
    lines = patch_text.splitlines()
    has_hunk = any(line.startswith("@@") for line in lines)
    has_headers = (any(line.startswith("--- ") for line in lines) and any(line.startswith("+++ ") for line in lines)) or any(
        line.startswith("diff --git ") for line in lines
    )
    if not has_headers:
        return False, "missing_headers"
    if not has_hunk:
        return False, "missing_hunk"
    if any(line.strip().startswith("```") for line in lines):
        return False, "contains_code_fence"
    return True, "ok"


def apply_patch(worktree_path: Path, llm_output_text: str) -> PatchApplyResult:
    patch_text = extract_unified_diff(llm_output_text)
    valid, reason = validate_unified_diff(patch_text)
    if not valid:
        return PatchApplyResult(
            applied=False,
            reason=reason,
            patch_text=patch_text,
            changed_files=[],
            changed_lines=0,
            diff_bytes=len(patch_text.encode("utf-8", errors="ignore")),
            stderr="",
        )

    patch_file = worktree_path / ".deflip_attempt.patch"
    patch_file.write_text(patch_text, encoding="utf-8")

    apply_proc = subprocess.run(
        ["git", "-C", str(worktree_path), "apply", "--whitespace=nowarn", str(patch_file)],
        capture_output=True,
        text=True,
    )
    if apply_proc.returncode != 0:
        return PatchApplyResult(
            applied=False,
            reason="apply_failed",
            patch_text=patch_text,
            changed_files=[],
            changed_lines=0,
            diff_bytes=len(patch_text.encode("utf-8", errors="ignore")),
            stderr=apply_proc.stderr.strip(),
        )

    name_proc = subprocess.run(
        ["git", "-C", str(worktree_path), "diff", "--name-only"],
        capture_output=True,
        text=True,
    )
    changed_files = [line.strip() for line in name_proc.stdout.splitlines() if line.strip()]
    if not changed_files:
        for line in patch_text.splitlines():
            if line.startswith("+++ b/"):
                changed_files.append(line[len("+++ b/") :].strip())
            elif line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
                changed_files.append(line[len("+++ ") :].strip())
        changed_files = sorted(set(changed_files))

    numstat_proc = subprocess.run(
        ["git", "-C", str(worktree_path), "diff", "--numstat"],
        capture_output=True,
        text=True,
    )
    changed_lines = 0
    for line in numstat_proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            try:
                changed_lines += int(parts[0]) + int(parts[1])
            except ValueError:
                continue
    if changed_lines == 0:
        for line in patch_text.splitlines():
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+") or line.startswith("-"):
                changed_lines += 1

    return PatchApplyResult(
        applied=True,
        reason="ok",
        patch_text=patch_text,
        changed_files=changed_files,
        changed_lines=changed_lines,
        diff_bytes=len(patch_text.encode("utf-8", errors="ignore")),
        stderr=apply_proc.stderr.strip(),
    )
