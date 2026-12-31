import copy
import json
from pathlib import Path
import tempfile
import unittest

from wp4.replay_budget import build_plan, execute_plan, load_plan, validate_plan

ROOT = Path(__file__).resolve().parents[1]
BASE = {"task_order": ["a", "b", "c", "d", "e"], "seed": 42, "epochs_per_task": 1,
        "batch_size": 128, "learning_rate": 0.001, "eval_drop_last": False,
        "replay": {"buffer_total_size": 2000, "sampling": "class_balanced"}}


class BudgetPlanTests(unittest.TestCase):
    def test_grid_and_base_are_preserved(self):
        original = copy.deepcopy(BASE)
        plan = load_plan(BASE, ROOT / "configs/wp4_replay_budget.json")
        self.assertEqual([r["buffer_total_size"] for r in plan["runs"]], [200, 1000, 2000])
        self.assertEqual(BASE, original)
        validate_plan(plan)
        plan["runs"][0]["config"]["replay"]["sampling"] = "changed"
        self.assertEqual(BASE, original)
        self.assertEqual(plan["runs"][1]["config"]["replay"]["sampling"], "class_balanced")

    def test_seed_pairs_and_stable_names(self):
        a = build_plan(BASE, [200, 1000], [42, 43, 44])
        self.assertEqual(a, build_plan(BASE, [200, 1000], [42, 43, 44]))
        self.assertEqual(len(a["runs"]), 6)
        self.assertEqual(len({r["experiment_name"] for r in a["runs"]}), 6)
        changed = copy.deepcopy(BASE)
        changed["learning_rate"] = 0.002
        self.assertNotEqual(a["runs"][0]["experiment_name"],
                            build_plan(changed, [200], [42])["runs"][0]["experiment_name"])

    def test_invalid_budgets_and_seeds(self):
        for sizes in ([], [0], [-1], [True], [2.5], [4], [200, 200]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                build_plan(BASE, sizes, [42])
        for seeds in ([], [True], [-1], [2**32], [42, 42]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                build_plan(BASE, [200], seeds)

    def test_incomplete_eval_rejected(self):
        changed = copy.deepcopy(BASE)
        changed["eval_drop_last"] = True
        with self.assertRaises(ValueError): build_plan(changed, [200], [42])

    def test_altered_plan_rejected_before_output_creation(self):
        plan = build_plan(BASE, [200], [42])
        plan["runs"][0]["config"]["learning_rate"] = 99
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            with self.assertRaises(ValueError): execute_plan(plan, out, lambda **k: self.fail())
            self.assertFalse(out.exists())

    def test_duplicate_runs_rejected(self):
        plan = build_plan(BASE, [200], [42])
        plan["runs"] *= 2
        with self.assertRaises(ValueError): validate_plan(plan)

    def test_protocol_changes_between_runs_rejected(self):
        plan = build_plan(BASE, [200], [42])
        changed = copy.deepcopy(BASE); changed["epochs_per_task"] = 2
        plan["runs"] += build_plan(changed, [1000], [42])["runs"]
        with self.assertRaises(ValueError): validate_plan(plan)

    def test_existing_output_never_overwritten(self):
        plan = build_plan(BASE, [200], [42])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp); old = out / "previous.txt"; old.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError): execute_plan(plan, out, lambda **k: self.fail())
            self.assertEqual(old.read_bytes(), b"preserve")

    def test_stubbed_execution_saves_plan_and_independent_runs(self):
        plan = build_plan(BASE, [200, 1000], [42]); calls = []
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "new"
            def stub(**kwargs):
                calls.append(copy.deepcopy(kwargs))
                run = plan["runs"][len(calls)-1]
                for name in run["output_files"]: (out/name).write_text("synthetic artifact")
                (out/run["output_files"][1]).write_text(json.dumps({
                    "method": "replay", "seed": kwargs["seed"], "task_order": kwargs["task_order"],
                    "config": kwargs["cfg"]}))
                kwargs["cfg"]["batch_size"] = 999
                return {"model": "stub; no training"}
            summaries = execute_plan(plan, out, stub)
            self.assertEqual(len(summaries), 2)
            self.assertEqual([c["cfg"]["replay"]["buffer_total_size"] for c in calls], [200,1000])
            self.assertEqual(calls[1]["cfg"]["batch_size"], 128)
            self.assertEqual(json.loads((out/"plan.json").read_text()), plan)
            self.assertTrue((out/"run002_status.json").exists())

    def test_failed_runner_stops_and_records_failure(self):
        plan = build_plan(BASE, [200, 1000], [42]); calls = []
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "new"
            def fail(**kwargs): calls.append(kwargs); raise RuntimeError("injected failure")
            with self.assertRaises(RuntimeError): execute_plan(plan, out, fail)
            self.assertEqual(len(calls),1)
            self.assertTrue((out/"run001_failure.json").exists())
            self.assertFalse((out/"run001_status.json").exists())

    def test_missing_artifacts_never_count_as_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"new"
            with self.assertRaisesRegex(ValueError,"required artifacts"):
                execute_plan(build_plan(BASE,[200],[42]),out,lambda **k:None)
            self.assertFalse((out/"run001_status.json").exists())

    def test_saved_wrong_budget_rejected(self):
        plan=build_plan(BASE,[200],[42])
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"new"
            def wrong(**kwargs):
                for name in plan["runs"][0]["output_files"]: (out/name).write_text("synthetic")
                cfg=kwargs["cfg"];cfg["replay"]["buffer_total_size"]=1000
                (out/plan["runs"][0]["output_files"][1]).write_text(json.dumps({
                    "method":"replay","seed":42,"task_order":BASE["task_order"],"config":cfg}))
            with self.assertRaisesRegex(ValueError,"saved config"):
                execute_plan(plan,out,wrong)


if __name__ == "__main__": unittest.main()
