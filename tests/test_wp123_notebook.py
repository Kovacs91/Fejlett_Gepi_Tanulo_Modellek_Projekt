import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from wp123.references import reference_plan

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=json.loads((ROOT/"wp123_referenciak_cuda.ipynb").read_text())
CODES=["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"]=="code"]


class WP123NotebookTests(unittest.TestCase):
    def test_run_all_preview_never_creates_files_or_imports_torch(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/"wp123").mkdir();(root/"wp123/references.py").write_text("# root marker")
            run=Mock();export=Mock();prepare=Mock();previous=Path.cwd();search=sys.path[:]
            modules={"wp4.cuda":SimpleNamespace(prepare_environment=prepare),
                     "wp123.references":SimpleNamespace(reference_plan=reference_plan,run_references=run),
                     "wp123.orders":SimpleNamespace(export=export),"torch":None,"medmnist":None}
            namespace={"display":Mock()}
            try:
                os.chdir(root)
                with patch.dict(sys.modules,modules),contextlib.redirect_stdout(io.StringIO()):
                    for code in CODES:exec(compile(code,"wp123_referenciak_cuda.ipynb","exec"),namespace)
            finally:os.chdir(previous);sys.path[:]=search
            run.assert_not_called();export.assert_not_called();prepare.assert_called_once()
            self.assertFalse((root/"results").exists());self.assertFalse((root/"data").exists())
            self.assertEqual(len(namespace["PLAN"]["records"]),27)
            self.assertFalse(namespace["RUN_REFERENCES"]);self.assertFalse(namespace["EXPORT_ANALYSIS"])

    def test_no_outputs_valid_code_and_default_cli_has_no_training(self):
        for cell in NOTEBOOK["cells"]:
            if cell["cell_type"]=="code":
                ast.parse("".join(cell["source"]));self.assertIsNone(cell["execution_count"]);self.assertEqual(cell["outputs"],[])
        result=subprocess.run([sys.executable,"-B","-m","wp123.references"],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(json.loads(result.stdout)["records"]),27)
