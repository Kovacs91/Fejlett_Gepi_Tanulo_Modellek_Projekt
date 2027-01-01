import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from wp4.comparison_plan import comparison_plan

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=json.loads((ROOT/"wp4_teljes_cuda.ipynb").read_text(encoding="utf-8"))
CODES=["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"]=="code"]


def preview_code(code):
    """Select preview in memory; keep committed execution evidence untouched."""
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "RUN_EXPERIMENTS" for t in node.targets):
            if not isinstance(node.value, ast.Constant) or type(node.value.value) is not bool:
                raise AssertionError("RUN_EXPERIMENTS must be an explicit boolean")
            node.value = ast.copy_location(ast.Constant(value=False), node.value)
    return compile(ast.fix_missing_locations(tree), "wp4_teljes_cuda.ipynb", "exec")


class FullNotebookTests(unittest.TestCase):
    def execute_preview(self,root,fail=False):
        for path in ("main.ipynb","wp4/train.py","configs/wp4_final_protocol.json","configs/wp4_comparison_final.json"):
            p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("synthetic")
        plan=comparison_plan(ROOT);calls=[];train=Mock()
        modules={"wp4.cuda":SimpleNamespace(prepare_environment=Mock(side_effect=lambda:calls.append("prepare")),
                  preflight=Mock(side_effect=RuntimeError("synthetic CUDA error") if fail else lambda:(calls.append("cuda") or {"gpu":"synthetic"}))),
                 "wp4.comparison_plan":SimpleNamespace(comparison_plan=Mock(return_value=plan)),
                 "wp4.train":SimpleNamespace(run_final=train)}
        previous=Path.cwd();search=list(sys.path);namespace={}
        try:
            os.chdir(root)
            with patch.dict(sys.modules,modules),patch.object(sys,"version_info",(3,12)),contextlib.redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaisesRegex(RuntimeError,"synthetic CUDA error"):
                        for code in CODES:exec(preview_code(code),namespace)
                else:
                    for code in CODES:exec(preview_code(code),namespace)
        finally:os.chdir(previous);sys.path[:]=search
        self.assertFalse((root/"results").exists());self.assertFalse((root/"data").exists());train.assert_not_called()
        return namespace,train,calls

    def test_false_switch_selects_safe_21_run_preview(self):
        with tempfile.TemporaryDirectory() as temp:
            n,train,calls=self.execute_preview(Path(temp))
            self.assertFalse(n["RUN_EXPERIMENTS"]);self.assertEqual(len(n["PLAN"]["runs"]),21)
            self.assertEqual(calls,["prepare","cuda"])

    def test_explicit_switch_selects_full_cuda_suite(self):
        with tempfile.TemporaryDirectory() as temp:
            n,train,calls=self.execute_preview(Path(temp));n["RUN_EXPERIMENTS"]=True
            with contextlib.redirect_stdout(io.StringIO()):exec(next(c for c in CODES if c.startswith("if RUN_EXPERIMENTS:")),n)
            train.assert_called_once_with(n["PLAN"],n["OUTPUT_DIR"],n["DATA_ROOT"],device="cuda",threads=6,download=True)
            self.assertEqual(n["PLAN"]["family"],"wp4_method_comparison")

    def test_cuda_failure_stops_before_plan_or_training(self):
        with tempfile.TemporaryDirectory() as temp:
            n,train,calls=self.execute_preview(Path(temp),fail=True)
            self.assertNotIn("PLAN",n)

    def test_notebook_source_and_non_training_test_allowlist(self):
        ids=[c["id"] for c in NOTEBOOK["cells"]];self.assertEqual(len(ids),len(set(ids)))
        for cell in NOTEBOOK["cells"]:
            if cell["cell_type"]=="code":
                ast.parse("".join(cell["source"]))
                # An executed notebook is valid evidence, not a pristine template.
                self.assertTrue(cell["execution_count"] is None or type(cell["execution_count"]) is int)
                self.assertIsInstance(cell["outputs"], list)
        import importlib.util
        spec=importlib.util.spec_from_file_location("check_wp4",ROOT/"scripts/check_wp4.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertNotIn("test_wp4_torch_integration.py",module.TEST_FILES)
        # VS Code records the selected local .venv as python3 after execution.
        self.assertIn(NOTEBOOK["metadata"]["kernelspec"]["name"], ("cl-medmnist-rtx", "python3"))
