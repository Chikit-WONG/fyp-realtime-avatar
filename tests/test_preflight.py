import importlib.util
from pathlib import Path
import unittest

p=Path(__file__).resolve().parents[1]/"tools/preflight.py"
s=importlib.util.spec_from_file_location("preflight",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class PreflightTests(unittest.TestCase):
    def test_rejects_escape_paths(self):
        for value in ("../outside", "a/../../outside", "/root", "C:/private", r"a\b", "", "."):
            with self.subTest(value=value), self.assertRaises(ValueError):m.safe_relative(value)

    def test_unresolved_runtime_is_not_reported_ready(self):
        result=m.check(m.ROOT,"runtime")
        self.assertTrue(result["specification_valid"],result["errors"])
        self.assertFalse(result["passed"])
        self.assertFalse(result["runtime_ready"])
        self.assertFalse(result["gpu_requested"])

if __name__=="__main__":unittest.main()
