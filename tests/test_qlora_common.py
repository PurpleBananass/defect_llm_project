from __future__ import annotations

import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
QLORA = SRC / "qlora"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(QLORA))

from common import build_patch_prompt, derive_metric_targets


class QloraCommonTests(unittest.TestCase):
    def test_derive_metric_targets_editable_only(self) -> None:
        metrics_before = {"maxcyclomatic": 10.0, "added_lines": 5.0}
        metrics_after = {"maxcyclomatic": 7.0, "added_lines": 9.0}
        metric_deltas = {"maxcyclomatic": -3.0, "added_lines": 4.0}

        targets = derive_metric_targets(
            metrics_before,
            metrics_after,
            metric_deltas,
            max_constraints=5,
            min_abs_delta=0.0,
            editable_only=True,
        )

        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].metric, "maxcyclomatic")
        self.assertEqual(targets[0].direction, "decrease")

    def test_build_patch_prompt_contains_constraints(self) -> None:
        metrics_before = {"maxcyclomatic": 10.0}
        metrics_after = {"maxcyclomatic": 8.0}
        metric_deltas = {"maxcyclomatic": -2.0}
        targets = derive_metric_targets(
            metrics_before,
            metrics_after,
            metric_deltas,
            max_constraints=2,
            min_abs_delta=0.0,
            editable_only=True,
        )

        prompt = build_patch_prompt(
            file_path="src/main/java/A.java",
            source_code="class A { int x = 1; }\n",
            targets=targets,
        )

        self.assertIn("Output ONLY valid unified diff text", prompt)
        self.assertIn("maxcyclomatic", prompt)
        self.assertIn("src/main/java/A.java", prompt)


if __name__ == "__main__":
    unittest.main()
