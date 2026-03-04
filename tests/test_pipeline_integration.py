from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from compile_gate import CompileResult
from llm_client import LLMCallResult


def load_pipeline_module():
    module_path = SRC / "06_patch_pipeline.py"
    spec = importlib.util.spec_from_file_location("patch_pipeline", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeLLM:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.idx = 0

    def generate_diff(self, prompt: str) -> LLMCallResult:  # noqa: ARG002
        out = self.outputs[min(self.idx, len(self.outputs) - 1)]
        self.idx += 1
        return LLMCallResult(
            output_text=out,
            finish_reason="stop",
            token_usage={},
            api_error=None,
            error_classification=None,
            is_complete_diff=True,
            raw_response=None,
        )

    def generate_text(self, prompt: str, system_prompt: str = "") -> LLMCallResult:  # noqa: ARG002
        out = self.outputs[min(self.idx, len(self.outputs) - 1)]
        self.idx += 1
        return LLMCallResult(
            output_text=out,
            finish_reason="stop",
            token_usage={},
            api_error=None,
            error_classification=None,
            is_complete_diff=False,
            raw_response=None,
        )


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "activemq"
        self.repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(self.repo), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Test"], check=True, capture_output=True)

        (self.repo / "pom.xml").write_text("<project/>", encoding="utf-8")
        for rel in [
            "src/main/java/A.java",
            "src/main/java/B.java",
            "src/main/java/C.java",
            "src/main/java/D.java",
            "src/main/java/E.java",
        ]:
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("class X { int v = 1; }\n", encoding="utf-8")

        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-m", "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "tag", "activemq-5.1.0"], check=True, capture_output=True)

        self.historical = self.root / "activemq@0.csv"
        self.historical.write_text(
            ",mean_change,max change,MAXChange/mean,max value,MAX/mean,dtype\n"
            "MaxCyclomatic,1.0,3.0,3.0,20.0,20.0,int64\n"
            "CountClassCoupled,1.0,5.0,5.0,72.0,72.0,int64\n"
            "Added_lines,1.0,100.0,100.0,500.0,500.0,int64\n",
            encoding="utf-8",
        )

        self.out = self.root / "out"
        self.paths = {"root": self.out / "activemq@0", "patches": self.out / "activemq@0" / "patches", "logs": self.out / "activemq@0" / "logs"}
        self.paths["patches"].mkdir(parents=True, exist_ok=True)
        self.paths["logs"].mkdir(parents=True, exist_ok=True)

        self.pipeline = load_pipeline_module()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_five_scenarios(self) -> None:
        entries = [
            {
                "id": "activemq@0_1",
                "project": "activemq",
                "file": "src/main/java/A.java",
                "instructions": ["MaxCyclomatic: 10 -> 5"],
                "source_code": "",
            },
            {
                "id": "activemq@0_2",
                "project": "activemq",
                "file": "src/main/java/B.java",
                "instructions": ["MaxCyclomatic: 10 -> 8", "CountClassCoupled: 12 -> 8"],
                "source_code": "",
            },
            {
                "id": "activemq@0_3",
                "project": "activemq",
                "file": "src/main/java/C.java",
                "instructions": ["MaxCyclomatic: 10 -> 8"],
                "source_code": "",
            },
            {
                "id": "activemq@0_4",
                "project": "activemq",
                "file": "src/main/java/D.java",
                "instructions": ["Added_lines: 100 -> 0"],
                "source_code": "",
            },
            {
                "id": "activemq@0_5",
                "project": "activemq",
                "file": "src/main/java/E.java",
                "instructions": ["MaxCyclomatic: 10 -> 8"],
                "source_code": "",
            },
        ]

        good_patch = """--- a/src/main/java/A.java
+++ b/src/main/java/A.java
@@ -1 +1 @@
-class X { int v = 1; }
+class X { int v = 1; } // CHANGED
"""
        good_patch_b = """--- a/src/main/java/B.java
+++ b/src/main/java/B.java
@@ -1 +1 @@
-class X { int v = 1; }
+class X { int v = 1; } // CHANGED
"""
        good_patch_c = """--- a/src/main/java/C.java
+++ b/src/main/java/C.java
@@ -1 +1 @@
-class X { int v = 1; }
+class X { int v = 1; } // CHANGED
"""
        bad_patch = "this is not a unified diff"

        llms = {
            "activemq@0_1": FakeLLM([good_patch]),
            "activemq@0_2": FakeLLM([good_patch_b]),
            "activemq@0_3": FakeLLM([good_patch_c]),
            "activemq@0_4": FakeLLM([good_patch]),
            "activemq@0_5": FakeLLM([bad_patch]),
        }

        def metrics_side_effect(cmd_template, file_path, repo_root, tag, timeout_sec=120):  # noqa: ARG001
            text = Path(file_path).read_text(encoding="utf-8")
            if "B.java" in str(file_path):
                if "CHANGED" in text:
                    return {"maxcyclomatic": 9.0, "countclasscoupled": 10.0}, None, {}
                return {"maxcyclomatic": 10.0, "countclasscoupled": 12.0}, None, {}
            if "CHANGED" in text:
                return {"maxcyclomatic": 8.0, "countclasscoupled": 9.0}, None, {}
            return {"maxcyclomatic": 10.0, "countclasscoupled": 12.0}, None, {}

        def compile_side_effect(repo_root, file_rel_path, timeout_sec=1200):  # noqa: ARG001
            if file_rel_path.endswith("C.java"):
                return CompileResult(False, ".", ["mvn"], 1, "", "compile error", "compile_failed")
            return CompileResult(True, ".", ["mvn"], 0, "", "", None)

        with patch.object(self.pipeline, "run_metrics_command", side_effect=metrics_side_effect), patch.object(
            self.pipeline, "run_compile", side_effect=compile_side_effect
        ):
            results = []
            for entry in entries:
                row, log_payload = self.pipeline.process_single_entry(
                    entry=entry,
                    project_release="activemq@0",
                    repo_root=self.repo,
                    tag="activemq-5.1.0",
                    historical_csv_path=self.historical,
                    metrics_cmd_template="echo {}",
                    llm_client=llms[entry["id"]],
                    paths=self.paths,
                    max_attempts=1,
                    max_source_chars=120000,
                )
                results.append(row)
                # ensure structured logs
                self.assertIn("attempts", log_payload)

        by_id = {r["id"]: r for r in results}
        self.assertTrue(by_id["activemq@0_1"]["metrics_pass"])
        self.assertTrue(by_id["activemq@0_2"]["metrics_pass"])
        self.assertEqual(by_id["activemq@0_3"]["fail_reason"], "compile_failed")
        self.assertEqual(by_id["activemq@0_4"]["fail_reason"], "no_actionable_constraints")
        self.assertTrue(bool(by_id["activemq@0_5"]["fail_reason"]))


if __name__ == "__main__":
    unittest.main()
