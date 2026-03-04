from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from patch_runner import apply_patch, extract_unified_diff, validate_unified_diff


class PatchRunnerTests(unittest.TestCase):
    def test_extract_unified_diff_from_fenced_text(self) -> None:
        raw = """Some explanation
```diff
--- a/Foo.java
+++ b/Foo.java
@@ -1 +1 @@
-class Foo {}
+class Foo { int x; }
```
"""
        patch = extract_unified_diff(raw)
        self.assertTrue(patch.startswith("--- a/Foo.java"))
        ok, _ = validate_unified_diff(patch)
        self.assertTrue(ok)

    def test_apply_patch_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
            target = repo / "A.txt"
            target.write_text("hello\n", encoding="utf-8")
            patch = """--- a/A.txt
+++ b/A.txt
@@ -1 +1 @@
-hello
+hello world
"""
            result = apply_patch(repo, patch)
            self.assertTrue(result.applied)
            self.assertIn("A.txt", result.changed_files)

    def test_apply_patch_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
            result = apply_patch(repo, "not a patch")
            self.assertFalse(result.applied)
            self.assertEqual(result.reason, "empty_patch")


if __name__ == "__main__":
    unittest.main()
