"""Execute the active notebook with a fake scheduler, never real training."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from overnight import build_plan

ROOT=Path(__file__).resolve().parents[1]
NB=json.loads((ROOT/'teljes_kutatas_cuda.ipynb').read_text())
CODES=[''.join(c['source']) for c in NB['cells'] if c['cell_type']=='code']


class OvernightNotebookTests(unittest.TestCase):
    def test_notebook_valid_source_and_no_saved_training_outputs(self):
        self.assertEqual(NB['nbformat'],4);self.assertEqual(NB['nbformat_minor'],5)
        self.assertEqual(len({c['id'] for c in NB['cells']}),len(NB['cells']))
        self.assertTrue(all(isinstance(c['metadata'],dict) and isinstance(c['source'],list) for c in NB['cells']))
        for cell in NB['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']));self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[])
        self.assertEqual(NB['metadata']['kernelspec']['name'],'cl-medmnist-rtx')
        self.assertFalse(any('input(' in code or '%pip' in code for code in CODES))

    def test_run_all_defaults_to_active_single_scheduler_without_questions(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();(root/'configs').mkdir();(root/'configs/wp5_protocol.json').write_text('{}')
            (root/'main.ipynb').write_text('{}');(root/'overnight.py').write_text('# marker')
            run=Mock(return_value={'status':'completed','session':str(root/'results'),'phases':{},'reports':{}})
            before=Path.cwd();search=sys.path[:];ns={}
            try:
                os.chdir(root)
                with patch.dict(sys.modules,{'overnight':SimpleNamespace(build_plan=build_plan,run_suite=run)}),patch('builtins.input',side_effect=AssertionError('no questions')),patch.dict(os.environ,{}),contextlib.redirect_stdout(io.StringIO()):
                    for code in CODES:exec(compile(code,'teljes_kutatas_cuda.ipynb','exec'),ns)
            finally:os.chdir(before);sys.path[:]=search
            run.assert_called_once_with(data_root=root/'data/medmnist',threads=6,max_attempts=2,job_timeout_seconds=7200,allow_downloads=True,min_free_gib=20)
            self.assertIs(ns['RUN_ALL'],True);self.assertIs(ns['ALLOW_DOWNLOADS'],True)
            self.assertFalse((root/'data').exists());self.assertFalse((root/'results').exists())
