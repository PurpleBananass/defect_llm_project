#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set


JAVA_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "do",
    "try",
    "return",
    "throw",
    "new",
    "class",
    "interface",
    "enum",
}


@dataclass
class MethodSig:
    visibility: str
    is_static: bool
    params_count: int
    body_start: int
    body_end: int
    return_count: int
    cyclomatic: int


def strip_string_literals(text: str) -> str:
    # Keeps layout roughly intact for line-based counting.
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', text, flags=re.DOTALL)


def count_comments_and_blank_lines(text: str) -> tuple[int, int]:
    comment_lines = 0
    blank_lines = 0
    in_block = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            blank_lines += 1
            continue
        if in_block:
            comment_lines += 1
            if "*/" in line:
                in_block = False
            continue
        if line.startswith("//"):
            comment_lines += 1
            continue
        if "/*" in line:
            comment_lines += 1
            if "*/" not in line:
                in_block = True
    return comment_lines, blank_lines


def find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return len(text) - 1


def cyclomatic_complexity(body: str) -> int:
    complexity = 1
    complexity += len(re.findall(r"\bif\b|\bfor\b|\bwhile\b|\bcase\b|\bcatch\b", body))
    complexity += body.count("&&")
    complexity += body.count("||")
    complexity += body.count("?")
    return complexity


def parse_methods(text: str) -> List[MethodSig]:
    methods: List[MethodSig] = []

    # Return-type methods.
    method_re = re.compile(
        r"(?m)^\s*(?:(public|protected|private)\s+)?(?:(?:static|final|synchronized|abstract|native|strictfp)\s+)*"
        r"(?:[\w<>\[\],.?]+\s+)+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:throws[^{]+)?\{"
    )

    for match in method_re.finditer(text):
        visibility = match.group(1) or "default"
        name = match.group(2)
        params = (match.group(3) or "").strip()
        if name in JAVA_KEYWORDS:
            continue

        start_brace = match.end() - 1
        end_brace = find_matching_brace(text, start_brace)
        body = text[start_brace + 1 : end_brace]
        params_count = 0 if not params else len([p for p in params.split(",") if p.strip()])
        methods.append(
            MethodSig(
                visibility=visibility,
                is_static=" static " in f" {match.group(0)} ",
                params_count=params_count,
                body_start=start_brace,
                body_end=end_brace,
                return_count=len(re.findall(r"\breturn\b", body)),
                cyclomatic=cyclomatic_complexity(body),
            )
        )
    return methods


def count_declared_vars(statement: str) -> int:
    stmt = statement.strip().rstrip(";")
    if not stmt or "(" in stmt:
        return 0

    # Remove annotations.
    stmt = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", stmt)
    parts = stmt.split(",")
    if not parts:
        return 0

    count = 0
    for idx, part in enumerate(parts):
        p = part.strip()
        if not p:
            continue
        p = p.split("=")[0].strip()
        tokens = re.findall(r"[A-Za-z_]\w*", p)
        if not tokens:
            continue
        if idx == 0 and len(tokens) < 2:
            continue
        count += 1
    return count


def count_class_fields(text: str) -> tuple[int, int]:
    class_vars = 0
    instance_vars = 0
    depth = 0
    acc = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            for ch in raw_line:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
            continue

        if depth == 1:
            acc.append(line)
            if line.endswith(";"):
                stmt = " ".join(acc)
                acc = []
                if "(" not in stmt and " class " not in f" {stmt} ":
                    var_count = count_declared_vars(stmt)
                    if var_count > 0:
                        if re.search(r"\bstatic\b", stmt):
                            class_vars += var_count
                        else:
                            instance_vars += var_count
        else:
            acc = []

        for ch in raw_line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

    return class_vars, instance_vars


def class_relationships(text: str) -> tuple[int, int, int]:
    class_decl_re = re.compile(
        r"\b(class|interface|enum)\s+\w+(?:\s+extends\s+([A-Za-z0-9_$.]+))?(?:\s+implements\s+([A-Za-z0-9_$. ,]+))?"
    )
    class_count = 0
    max_inheritance = 0
    class_base = 0
    for m in class_decl_re.finditer(text):
        class_count += 1
        extends = (m.group(2) or "").strip()
        implements = (m.group(3) or "").strip()
        if extends:
            max_inheritance = max(max_inheritance, 1)
            class_base += 1
        if implements:
            class_base += len([x for x in implements.split(",") if x.strip()])
    return class_count, max_inheritance, class_base


def class_coupling(text: str) -> int:
    couplings: Set[str] = set()

    for imp in re.findall(r"(?m)^\s*import\s+([A-Za-z0-9_.*]+)\s*;", text):
        name = imp.split(".")[-1]
        if name and name != "*":
            couplings.add(name)

    for typ in re.findall(r"\bnew\s+([A-Z][A-Za-z0-9_]*)\b", text):
        couplings.add(typ)

    for typ in re.findall(r"\bextends\s+([A-Z][A-Za-z0-9_]*)\b|\bimplements\s+([A-Z][A-Za-z0-9_]*)\b", text):
        for t in typ:
            if t:
                couplings.add(t)

    return len(couplings)


def compute_metrics_from_text(raw: str) -> dict:
    text = strip_string_literals(raw)

    comment_lines, blank_lines = count_comments_and_blank_lines(raw)
    methods = parse_methods(text)
    class_vars, instance_vars = count_class_fields(text)
    class_count, max_inheritance, class_base = class_relationships(text)
    coupled = class_coupling(text)

    if methods:
        max_cyclomatic = max(m.cyclomatic for m in methods)
        input_counts = [m.params_count for m in methods]
        returns = [m.return_count for m in methods]
        private_methods = sum(1 for m in methods if m.visibility == "private")
        protected_methods = sum(1 for m in methods if m.visibility == "protected")
        default_methods = sum(1 for m in methods if m.visibility == "default")
        class_methods = sum(1 for m in methods if m.is_static)
        count_input_max = max(input_counts)
        count_input_min = min(input_counts)
        count_output_min = min(returns)
        count_path_min = min(m.cyclomatic for m in methods)
    else:
        max_cyclomatic = 0
        private_methods = 0
        protected_methods = 0
        default_methods = 0
        class_methods = 0
        count_input_max = 0
        count_input_min = 0
        count_output_min = 0
        count_path_min = 0

    total_lines = max(1, len(raw.splitlines()))
    avg_line_comment = comment_lines / total_lines * 100.0
    avg_line_blank = blank_lines / total_lines * 100.0

    # Approximation placeholder; true LCOM requires deeper semantic analysis.
    percent_lack_cohesion = 0.0

    return {
        "countdeclmethodprivate": float(private_methods),
        "maxcyclomatic": float(max_cyclomatic),
        "countdeclmethoddefault": float(default_methods),
        "countdeclclassvariable": float(class_vars),
        "countdeclclassmethod": float(class_methods),
        "avglinecomment": float(avg_line_comment),
        "countdeclclass": float(class_count),
        "countdeclmethodprotected": float(protected_methods),
        "countdeclinstancevariable": float(instance_vars),
        "avglineblank": float(avg_line_blank),
        "percentlackofcohesion": float(percent_lack_cohesion),
        "maxinheritancetree": float(max_inheritance),
        "countclassderived": 0.0,
        "countclasscoupled": float(coupled),
        "countclassbase": float(class_base),
        "countinput_max": float(count_input_max),
        "countinput_min": float(count_input_min),
        "countoutput_min": float(count_output_min),
        "countpath_min": float(count_path_min),
    }


def compute_metrics(file_path: Path) -> dict:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    return compute_metrics_from_text(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic local Java metric extractor for deflip pilot")
    parser.add_argument("--file", required=True)
    parser.add_argument("--repo", required=False, default="")
    parser.add_argument("--tag", required=False, default="")
    args = parser.parse_args()

    metrics = compute_metrics(Path(args.file))
    print(json.dumps(metrics, ensure_ascii=True))


if __name__ == "__main__":
    main()
