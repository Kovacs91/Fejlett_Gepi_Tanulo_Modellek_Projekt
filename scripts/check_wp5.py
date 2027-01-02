"""Explicit allowlist of training-free WP5 checks."""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = ("test_wp5_analysis.py", "test_wp5_notebook.py", "test_wp5_final_plan_similarity.py",
              "test_wp5_final_runtime.py", "test_wp5_final_notebook.py", "test_wp5_closing_report.py")


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestSuite()
    for name in TEST_FILES:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("WP5 non-training checks:", result.testsRun, "skipped:", len(result.skipped))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__": raise SystemExit(main())
