from __future__ import annotations

import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from candidate_selector import CandidateRecord, select_best_candidate


class CandidateSelectorTests(unittest.TestCase):
    def test_selects_best_eligible(self) -> None:
        attempts = [
            CandidateRecord(1, True, True, True, 1.0, 2, 2, 300, 20, ""),
            CandidateRecord(2, True, True, True, 1.0, 2, 2, 180, 25, ""),
            CandidateRecord(3, True, True, False, 0.5, 1, 2, 100, 10, "metric_fail"),
        ]
        decision, chosen = select_best_candidate(attempts)
        self.assertTrue(decision.metrics_pass)
        assert chosen is not None
        self.assertEqual(chosen.attempt_idx, 2)

    def test_returns_partial_when_none_eligible(self) -> None:
        attempts = [
            CandidateRecord(1, False, False, False, 0.0, 0, 2, 100, 10, "patch_fail"),
            CandidateRecord(2, True, False, False, 0.0, 0, 2, 120, 15, "compile_fail"),
        ]
        decision, chosen = select_best_candidate(attempts)
        self.assertFalse(decision.metrics_pass)
        assert chosen is not None
        self.assertEqual(chosen.attempt_idx, 2)


if __name__ == "__main__":
    unittest.main()
