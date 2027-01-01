"""Explicit training-free tests of WP1, WP2 and WP3 upgrades."""
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
TEST_FILES=("test_wp1_upgrade.py","test_wp3_upgrade.py","test_wp2_upgrade.py","test_wp123_notebook.py")


def main():
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    suite=unittest.TestSuite()
    for filename in TEST_FILES:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=filename))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print("WP1–WP3 non-training checks:",result.testsRun,"skipped:",len(result.skipped))
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":raise SystemExit(main())
