import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_wp5_analysis import fixture

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / "wp5_task_similarity.ipynb").read_text(encoding="utf-8"))
CODES = ["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]


class SimilarityNotebookTests(unittest.TestCase):
    def preview(self, root):
        (root / "results").mkdir(); fixture(root / "results")
        (root / "wp5").mkdir(); (root / "wp5/analysis.py").write_text("# root marker", encoding="utf-8")
        before = {p.name: p.read_bytes() for p in (root / "results").iterdir()}
        namespace = {"display": Mock()}; previous = Path.cwd(); search = list(sys.path)
        try:
            os.chdir(root)
            with patch.dict(sys.modules, {"torch": None, "torchvision": None, "medmnist": None}), \
                 contextlib.redirect_stdout(io.StringIO()):
                for code in CODES: exec(compile(code, "wp5_task_similarity.ipynb", "exec"), namespace)
        finally:
            os.chdir(previous); sys.path[:] = search
        self.assertEqual(before, {p.name: p.read_bytes() for p in (root / "results").iterdir()})
        self.assertFalse(namespace["EXPORT_REPORT"])
        self.assertEqual(namespace["display"].call_count, 3)
        return namespace

    def test_run_all_preview_requires_no_ml_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            namespace = self.preview(Path(temp))
            self.assertEqual(len(namespace["REPORT"]["order_rows"]), 8)
            self.assertFalse(namespace["OUTPUT_DIR"].exists())

    def test_explicit_export_switch_selects_new_output(self):
        with tempfile.TemporaryDirectory() as temp:
            namespace = self.preview(Path(temp)); mock = Mock(); namespace["export"] = mock
            code = CODES[-1].replace("EXPORT_REPORT = False", "EXPORT_REPORT = True")
            with contextlib.redirect_stdout(io.StringIO()): exec(code, namespace)
            mock.assert_called_once_with(namespace["ROOT"] / "results", namespace["OUTPUT_DIR"], plots=True)
            self.assertFalse(namespace["OUTPUT_DIR"].exists())

    def test_cells_are_valid_source_and_use_registered_kernel(self):
        ids = [c["id"] for c in NOTEBOOK["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in NOTEBOOK["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
        self.assertEqual(NOTEBOOK["metadata"]["kernelspec"]["name"], "cl-medmnist-rtx")
