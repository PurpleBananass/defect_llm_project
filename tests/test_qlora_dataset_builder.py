from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
QLORA = SRC / "qlora"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(QLORA))


def load_builder_module():
    module_path = SRC / "qlora" / "01_build_sft_dataset.py"
    spec = importlib.util.spec_from_file_location("qlora_dataset_builder", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class QloraDatasetBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = load_builder_module()

    def test_build_example_success(self) -> None:
        record = {
            "id": "activemq@0:abc",
            "project_release": "activemq@0",
            "project": "activemq",
            "commit": "abcdef",
            "commit_ts": 100,
            "file_path": "src/main/java/A.java",
            "changed_lines": 2,
            "before_code": "class A { int x = 1; }\n",
            "unified_diff": (
                "--- a/src/main/java/A.java\n"
                "+++ b/src/main/java/A.java\n"
                "@@ -1 +1 @@\n"
                "-class A { int x = 1; }\n"
                "+class A { int x = 2; }\n"
            ),
            "metrics_before": {"maxcyclomatic": 10.0, "added_lines": 5.0},
            "metrics_after": {"maxcyclomatic": 8.0, "added_lines": 9.0},
            "metric_deltas": {"maxcyclomatic": -2.0, "added_lines": 4.0},
            "editable_metric_deltas": {"maxcyclomatic": -2.0},
        }

        sample = self.builder.build_example(
            record,
            max_constraints=4,
            min_constraints=1,
            min_abs_metric_delta=0.0,
            max_source_chars=10000,
            max_diff_chars=10000,
            max_changed_lines=100,
            editable_only=True,
        )
        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertEqual(sample["id"], "activemq@0:abc")
        self.assertEqual(len(sample["metrics_used"]), 1)
        self.assertEqual(sample["metrics_used"][0]["metric"], "maxcyclomatic")

    def test_split_records_basic(self) -> None:
        rows = [{"id": f"s{i}", "commit_ts": i} for i in range(10)]
        train, val, test = self.builder.split_records(rows, train_ratio=0.8, val_ratio=0.1)
        self.assertEqual(len(train), 8)
        self.assertEqual(len(val), 1)
        self.assertEqual(len(test), 1)


if __name__ == "__main__":
    unittest.main()
