from __future__ import annotations

import unittest
from dataclasses import replace

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from constraint_sanitizer import SanitizedConstraint
from metric_verifier import parse_metrics_output, verify_metrics


class MetricVerifierTests(unittest.TestCase):
    def test_parse_metrics_output_plain_json(self) -> None:
        parsed, err = parse_metrics_output('{"MaxCyclomatic": 5, "CountClassCoupled": 10}')
        self.assertIsNone(err)
        assert parsed is not None
        self.assertEqual(parsed["maxcyclomatic"], 5.0)
        self.assertEqual(parsed["countclasscoupled"], 10.0)

    def test_parse_metrics_output_with_noise(self) -> None:
        raw = "INFO: running\n{ \"MaxCyclomatic\": 4 }\n"
        parsed, err = parse_metrics_output(raw)
        self.assertIsNone(err)
        assert parsed is not None
        self.assertEqual(parsed["maxcyclomatic"], 4.0)

    def test_verify_metrics_direction_and_progress(self) -> None:
        c = SanitizedConstraint(
            raw_instruction="MaxCyclomatic: 10 -> 5",
            metric_original="MaxCyclomatic",
            metric_key="maxcyclomatic",
            metric_name="MaxCyclomatic",
            current_value=10.0,
            target_value=5.0,
            clamped_target_value=7.0,
            direction="decrease",
            bounded_by_history=True,
        )
        result = verify_metrics([c], {"maxcyclomatic": 10.0}, {"maxcyclomatic": 8.0})
        self.assertTrue(result.passed)
        self.assertEqual(result.pass_ratio, 1.0)

        c_bad = replace(c, direction="increase")
        result_bad = verify_metrics([c_bad], {"maxcyclomatic": 10.0}, {"maxcyclomatic": 8.0})
        self.assertFalse(result_bad.passed)


if __name__ == "__main__":
    unittest.main()
