from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CompileResult:
    success: bool
    module: Optional[str]
    command: list[str]
    returncode: int
    stdout_tail: str
    stderr_tail: str
    error: Optional[str]


def find_nearest_maven_module(file_abs: Path, repo_root: Path) -> Optional[Path]:
    current = file_abs.parent
    while True:
        if (current / "pom.xml").exists():
            return current
        if current == repo_root:
            break
        if repo_root not in current.parents:
            break
        current = current.parent

    if (repo_root / "pom.xml").exists():
        return repo_root
    return None


def build_compile_command(module_selector: str) -> list[str]:
    return ["mvn", "-q", "-DskipTests", "-pl", module_selector, "-am", "compile"]


def run_compile(repo_root: Path, file_rel_path: str, timeout_sec: int = 1200) -> CompileResult:
    file_abs = repo_root / file_rel_path
    if not file_abs.exists():
        return CompileResult(
            success=False,
            module=None,
            command=[],
            returncode=1,
            stdout_tail="",
            stderr_tail="",
            error=f"file_not_found:{file_rel_path}",
        )

    module_dir = find_nearest_maven_module(file_abs, repo_root)
    if module_dir is None:
        return CompileResult(
            success=False,
            module=None,
            command=[],
            returncode=1,
            stdout_tail="",
            stderr_tail="",
            error="maven_module_not_found",
        )

    module_selector = (
        "." if module_dir == repo_root else module_dir.relative_to(repo_root).as_posix()
    )
    cmd = build_compile_command(module_selector)
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    stdout_tail = "\n".join(proc.stdout.splitlines()[-40:])
    stderr_tail = "\n".join(proc.stderr.splitlines()[-40:])
    return CompileResult(
        success=proc.returncode == 0,
        module=module_selector,
        command=cmd,
        returncode=proc.returncode,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        error=None if proc.returncode == 0 else "compile_failed",
    )
