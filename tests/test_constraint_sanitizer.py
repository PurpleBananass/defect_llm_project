from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from constraint_sanitizer import parse_instruction, sanitize_constraints


class ConstraintSanitizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmpdir.name) / "hist.csv"
        self.csv_path.write_text(
            ",mean_change,max change,MAXChange/mean,max value,MAX/mean,dtype\n"
            "MaxCyclomatic,1.0,3.0,3.0,20.0,20.0,int64\n"
            "CountClassCoupled,1.0,10.0,10.0,72.0,72.0,int64\n"
            "Added_lines,1.0,100.0,100.0,500.0,500.0,int64\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_parse_instruction_valid(self) -> None:
        parsed = parse_instruction("MaxCyclomatic: 10 -> 1.5")
        self.assertIsNotNone(parsed)
        metric, current, target = parsed
        self.assertEqual(metric, "MaxCyclomatic")
        self.assertEqual(current, 10.0)
        self.assertEqual(target, 1.5)

    def test_parse_instruction_invalid(self) -> None:
        self.assertIsNone(parse_instruction("bad instruction"))

    def test_drops_non_editable_metric(self) -> None:
        out = sanitize_constraints(["Added_lines: 100 -> 0"], self.csv_path)
        self.assertEqual(len(out.constraints), 0)
        self.assertEqual(len(out.dropped), 1)
        self.assertEqual(out.dropped[0].reason, "non_editable_metric")

    def test_clamps_by_historical_max_change(self) -> None:
        out = sanitize_constraints(["MaxCyclomatic: 10 -> 1"], self.csv_path)
        self.assertEqual(len(out.constraints), 1)
        c = out.constraints[0]
        # max change 3 from 10 decrease -> clamped around 7
        self.assertEqual(c.direction, "decrease")
        self.assertEqual(c.clamped_target_value, 7.0)


if __name__ == "__main__":
    unittest.main()
