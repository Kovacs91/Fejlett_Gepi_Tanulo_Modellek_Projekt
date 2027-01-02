"""Run the audited non-training WP4 checks only; never include training integration."""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = (
    "test_wp4_replay_budget.py", "test_wp4_memory.py", "test_wp4_preview.py", "test_wp4_final_protocol.py",
    "test_wp4_saved_verification.py", "test_wp4_cuda.py", "test_wp4_setup.py", "test_wp4_cuda_notebook.py",
    "test_wp4_resources.py", "test_wp4_resource_export.py", "test_wp4_parameters.py", "test_wp4_comparison_plan.py",
    "test_wp4_comparison_verification.py", "test_wp4_comparison_export.py", "test_wp4_orchestration.py",
    "test_wp4_full_notebook.py", "test_wp4_measurement_report.py",
)


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestSuite()
    for name in TEST_FILES:
        if not (ROOT / "tests" / name).is_file():raise SystemExit("Missing audited test file: " + name)
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("Non-training checks:", result.testsRun, "skipped:", len(result.skipped))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":raise SystemExit(main())
