import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from wp4.train import final_plan

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=json.loads((ROOT/"wp4_cuda.ipynb").read_text(encoding="utf-8"))
CODES=["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"]=="code"]


class CudaNotebookTests(unittest.TestCase):
    def execute_preview(self,root,fail_cuda=False):
        for path in ("main.ipynb","wp4/train.py","configs/wp4_final_protocol.json"):
            p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("synthetic")
        before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*") if p.is_file()}
        plan=final_plan(ROOT);calls=[]
        prepare=Mock(side_effect=lambda:calls.append("prepare"))
        check=Mock(side_effect=RuntimeError("synthetic GPU failure") if fail_cuda else lambda:(calls.append("check") or {"gpu":"synthetic"}))
        train=Mock();load=Mock(side_effect=lambda p:(calls.append("plan") or copy.deepcopy(plan)))
        modules={"wp4.cuda":SimpleNamespace(prepare_environment=prepare,preflight=check),
                 "wp4.train":SimpleNamespace(final_plan=load,run_final=train)}
        namespace={};cwd=Path.cwd();search=list(sys.path)
        try:
            os.chdir(root)
            with patch.dict(sys.modules,modules),patch.object(sys,"version_info",(3,12)),contextlib.redirect_stdout(io.StringIO()):
                if fail_cuda:
                    with self.assertRaisesRegex(RuntimeError,"synthetic GPU failure"):
                        for source in CODES:exec(compile(source,"wp4_cuda.ipynb","exec"),namespace)
                else:
                    for source in CODES:exec(compile(source,"wp4_cuda.ipynb","exec"),namespace)
        finally:
            os.chdir(cwd);sys.path[:]=search
        self.assertEqual(before,{str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*") if p.is_file()})
        self.assertFalse((root/"results").exists());self.assertFalse((root/"data").exists())
        train.assert_not_called()
        return namespace,calls,train

    def test_run_all_default_is_preview_only_and_has_no_filesystem_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            namespace,calls,train=self.execute_preview(Path(temp))
            self.assertFalse(namespace["RUN_EXPERIMENTS"])
            self.assertEqual(calls,["prepare","check","plan"])
            self.assertEqual(len(namespace["PLAN"]["runs"]),9)

    def test_explicit_training_switch_uses_cuda_and_new_output(self):
        with tempfile.TemporaryDirectory() as temp:
            namespace,calls,train=self.execute_preview(Path(temp))
            namespace["RUN_EXPERIMENTS"]=True
            with contextlib.redirect_stdout(io.StringIO()):exec(compile(next(s for s in CODES if s.startswith("if RUN_EXPERIMENTS:")),"training-switch","exec"),namespace)
            train.assert_called_once_with(namespace["PLAN"],namespace["OUTPUT_DIR"],namespace["DATA_ROOT"],
                                          device="cuda",threads=6,download=True)
            self.assertFalse(namespace["OUTPUT_DIR"].exists())

    def test_gpu_failure_prevents_plan_and_training(self):
        with tempfile.TemporaryDirectory() as temp:
            namespace,calls,train=self.execute_preview(Path(temp),fail_cuda=True)
            self.assertEqual(calls,["prepare"])
            self.assertNotIn("PLAN",namespace)

    def test_notebook_is_python3_source_only_and_all_cells_parse(self):
        self.assertEqual(NOTEBOOK["nbformat"],4)
        self.assertEqual(NOTEBOOK["metadata"]["kernelspec"]["name"],"cl-medmnist-rtx")
        self.assertEqual(NOTEBOOK["metadata"]["language_info"]["pygments_lexer"],"ipython3")
        ids=[c["id"] for c in NOTEBOOK["cells"]];self.assertEqual(len(ids),len(set(ids)))
        for cell in NOTEBOOK["cells"]:
            if cell["cell_type"]=="code":
                self.assertEqual(cell["outputs"],[]);self.assertIsNone(cell["execution_count"])
                ast.parse("".join(cell["source"]))

    def test_old_notebook_cell_positions_are_preserved(self):
        main=json.loads((ROOT/"main.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(main["cells"]),45)
        self.assertIn("WP3_CONFIG","".join(main["cells"][28]["source"]))
        self.assertIn("wp4","".join(main["cells"][-1]["source"]))
        self.assertEqual(main["metadata"]["language_info"]["name"],"python")
