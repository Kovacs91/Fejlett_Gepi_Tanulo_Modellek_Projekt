import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from wp4.comparison_plan import comparison_plan,validate_comparison_plan,execute_comparison_plan

ROOT=Path(__file__).resolve().parents[1]


class ComparisonPlanTests(unittest.TestCase):
    def test_complete_grid_preserves_final_protocol(self):
        plan=comparison_plan(ROOT);validate_comparison_plan(plan)
        self.assertEqual(len(plan["runs"]),21)
        self.assertEqual({r["variant"] for r in plan["runs"]},{"sequential","replay_b200","replay_b1000","replay_b2000","ewc","freeze","adapter"})
        self.assertEqual({r["seed"] for r in plan["runs"]},{42,43,44})
        for r in plan["runs"]:
            self.assertEqual(r["config"]["epochs_per_task"],10)
            self.assertEqual(r["config"]["early_stopping"]["patience"],3)
            self.assertEqual(r["config"]["learning_rate"],0.001)

    def test_missing_duplicate_changed_method_or_config_rejected(self):
        for change in (lambda p:p["runs"].pop(),lambda p:p["runs"].append(copy.deepcopy(p["runs"][0])),
                       lambda p:p["runs"][0].update(method="joint"),
                       lambda p:p["runs"][0]["config"].update(learning_rate=0.5)):
            p=comparison_plan(ROOT);change(p)
            with self.assertRaises(ValueError):validate_comparison_plan(p)

    def test_executor_dispatches_all_methods_without_training(self):
        plan=comparison_plan(ROOT);calls=[]
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/"new"
            def stub(**kwargs):
                calls.append(kwargs["method"])
                run=next(r for r in plan["runs"] if r["experiment_name"]==kwargs["experiment_name"] and r["seed"]==kwargs["seed"])
                for name in run["output_files"]:(output/name).write_text("synthetic")
                (output/run["output_files"][1]).write_text(json.dumps({"method":kwargs["method"],"seed":kwargs["seed"],"task_order":kwargs["task_order"],"config":kwargs["cfg"]}))
            statuses=execute_comparison_plan(plan,output,stub)
            self.assertEqual(len(statuses),21);self.assertEqual(set(calls),{"sequential","replay","ewc","freeze","adapter"})
            with self.assertRaises(FileExistsError):execute_comparison_plan(plan,output,stub)
            self.assertEqual(len(calls),21)

    def test_preview_cli_needs_no_torch_and_creates_no_files(self):
        result=subprocess.run([sys.executable,"-B","-m","wp4.comparison_plan"],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(len(json.loads(result.stdout)["runs"]),21)
        subprocess.run([sys.executable,"-B","-c","import sys;from wp4.comparison_plan import comparison_plan;comparison_plan();assert 'torch' not in sys.modules"],cwd=ROOT,check=True)


    def test_keyboard_interrupt_is_recorded_without_consuming_later_runs(self):
        plan=comparison_plan(ROOT);calls=[]
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/"interrupted"
            def stop(**kwargs):calls.append(kwargs["method"]);raise KeyboardInterrupt("synthetic interruption")
            with self.assertRaises(KeyboardInterrupt):execute_comparison_plan(plan,output,stop)
            record=json.loads((output/"run001_failure.json").read_text())
            self.assertEqual(record["error_type"],"KeyboardInterrupt")
            self.assertEqual(len(calls),1)
            self.assertFalse((output/"run001_status.json").exists())
            self.assertFalse((output/"run002_failure.json").exists())
