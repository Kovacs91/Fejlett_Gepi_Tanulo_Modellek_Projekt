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
from wp5.plan import final_plan

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=json.loads((ROOT/"wp5_teljes_cuda.ipynb").read_text(encoding="utf-8"))
CODES=["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"]=="code"]


class FinalNotebookTests(unittest.TestCase):
    def preview(self,root):
        import pandas  # Keep native NumPy imports alive outside patch.dict(sys.modules).
        (root/"wp5").mkdir();(root/"wp5/train.py").write_text("# root marker")
        (root/"configs").mkdir();(root/"configs/wp5_protocol.json").write_text("{}")
        plan=final_plan();measure=Mock();train=Mock(return_value=[]);preflight=Mock(return_value={"synthetic_cuda":True})
        prepare=Mock();analysis=Mock();closing=Mock();namespace={"display":Mock()};previous=Path.cwd();search=list(sys.path)
        modules={"wp4.cuda":SimpleNamespace(prepare_environment=prepare,preflight=preflight),
                 "wp5.plan":SimpleNamespace(final_plan=Mock(return_value=plan)),
                 "wp5.similarity":SimpleNamespace(measure=measure),"wp5.train":SimpleNamespace(run_final=train),
                 "wp5.final_analysis":SimpleNamespace(analyze_final=analysis),"wp5.closing_report":SimpleNamespace(export=closing),"torch":None,"medmnist":None,"torchvision":None}
        try:
            os.chdir(root)
            with patch.dict(sys.modules,modules),contextlib.redirect_stdout(io.StringIO()):
                for code in CODES:exec(compile(code,"wp5_teljes_cuda.ipynb","exec"),namespace)
        finally:os.chdir(previous);sys.path[:]=search
        prepare.assert_called_once();measure.assert_not_called();train.assert_not_called();preflight.assert_not_called()
        self.assertFalse((root/"results").exists());self.assertFalse((root/"data").exists())
        closing.assert_not_called()
        namespace.update(measure=measure,run_final=train,preflight=preflight,export_closing_report=closing)
        return namespace

    def test_preview_has_sixty_runs_without_data_model_or_training(self):
        with tempfile.TemporaryDirectory() as temp:
            n=self.preview(Path(temp));self.assertEqual(len(n["PLAN"]["runs"]),60)
            self.assertFalse(n["RUN_SIMILARITY"]);self.assertFalse(n["RUN_TRAINING"])

    def test_explicit_similarity_uses_only_training_sample_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            n=self.preview(Path(temp));n["RUN_SIMILARITY"]=True
            code=next(c for c in CODES if c.startswith("from wp5.similarity import"))
            # Use the pre-bound mocks while executing the real branch body.
            code=code.split("\n",1)[1]
            with contextlib.redirect_stdout(io.StringIO()):exec(code,n)
            n["measure"].assert_called_once_with(n["PLAN"]["base_config"]["task_order"],n["DATA_ROOT"],n["SIMILARITY_DIR"],
                samples=500,seed=42,weights_path=None,device="cuda",threads=6)
            n["run_final"].assert_not_called()

    def test_training_requires_manifest_and_routes_full_plan_after_cuda_check(self):
        with tempfile.TemporaryDirectory() as temp:
            n=self.preview(Path(temp));n["RUN_TRAINING"]=True
            code=next(c for c in CODES if c.startswith("from wp5.train import"))
            code="\n".join(code.splitlines()[2:])
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(FileNotFoundError):exec(code,n)
            n["run_final"].assert_not_called();n["preflight"].assert_called_once()
            n["SIMILARITY_DIR"].mkdir(parents=True);(n["SIMILARITY_DIR"]/"similarity_manifest.json").write_text("{}")
            with contextlib.redirect_stdout(io.StringIO()):exec(code,n)
            n["run_final"].assert_called_once_with(n["PLAN"],n["OUTPUT_DIR"],n["DATA_ROOT"],n["SIMILARITY_DIR"],device="cuda",threads=6,download=False)

    def test_source_notebook_and_training_free_test_allowlist(self):
        for c in NOTEBOOK["cells"]:
            if c["cell_type"]=="code":ast.parse("".join(c["source"]));self.assertIsNone(c["execution_count"]);self.assertEqual(c["outputs"],[])
        import importlib.util
        spec=importlib.util.spec_from_file_location("wp5_checks",ROOT/"scripts/check_wp5.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertTrue(all("torch_integration" not in f for f in module.TEST_FILES))

    def test_explicit_closing_report_routes_existing_measurement_and_optional_references(self):
        with tempfile.TemporaryDirectory() as temp:
            n=self.preview(Path(temp));self.assertFalse(n["EXPORT_CLOSING_REPORT"])
            n["EXPORT_CLOSING_REPORT"]=True
            n["export_closing_report"].return_value={"adjacency_contrasts":[],"order_reference_analysis":{"cross_order_summary":[]}}
            code=next(c for c in CODES if c.startswith("from wp5.closing_report import"))
            with contextlib.redirect_stdout(io.StringIO()):exec(code.split("\n",1)[1],n)
            n["export_closing_report"].assert_called_once_with(n["CLOSING_INPUT_DIR"],n["CLOSING_OUTPUT_DIR"],references_dir=None,require_checkpoints=False,plots=True)
            n["run_final"].assert_not_called();n["measure"].assert_not_called()
