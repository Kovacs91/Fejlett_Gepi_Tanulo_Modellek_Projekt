"""Training-free allowlist for the active unified notebook and isolated workers."""
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
TEST_FILES=('test_isolated_workers.py','test_overnight.py','test_overnight_notebook.py')

def main():
    os.chdir(ROOT);sys.path.insert(0,str(ROOT));suite=unittest.TestSuite()
    for name in TEST_FILES:
        if not (ROOT/'tests'/name).is_file():raise SystemExit('Missing test: '+name)
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=name))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print('Unified non-training checks:',result.testsRun,'skipped:',len(result.skipped))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__':raise SystemExit(main())
