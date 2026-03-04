from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from compile_gate import build_compile_command, find_nearest_maven_module, run_compile


class CompileGateTests(unittest.TestCase):
    def test_find_nearest_maven_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pom.xml").write_text("<project/>", encoding="utf-8")
            (root / "module" / "pom.xml").parent.mkdir(parents=True, exist_ok=True)
            (root / "module" / "pom.xml").write_text("<project/>", encoding="utf-8")
            target = root / "module" / "src" / "A.java"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("class A {}", encoding="utf-8")
            module = find_nearest_maven_module(target, root)
            self.assertEqual(module, root / "module")

    def test_build_compile_command(self) -> None:
        cmd = build_compile_command("activemq-client")
        self.assertEqual(cmd, ["mvn", "-q", "-DskipTests", "-pl", "activemq-client", "-am", "compile"])

    @patch("compile_gate.subprocess.run")
    def test_run_compile_failure(self, run_mock) -> None:
        class Proc:
            returncode = 1
            stdout = "out"
            stderr = "err"

        run_mock.return_value = Proc()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pom.xml").write_text("<project/>", encoding="utf-8")
            file_path = root / "A.java"
            file_path.write_text("class A {}", encoding="utf-8")
            result = run_compile(root, "A.java")
            self.assertFalse(result.success)
            self.assertEqual(result.error, "compile_failed")


if __name__ == "__main__":
    unittest.main()
