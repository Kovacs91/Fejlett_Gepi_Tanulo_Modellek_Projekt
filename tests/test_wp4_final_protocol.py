import copy
import json
from pathlib import Path
import unittest
from wp4.__main__ import notebook_config
from wp4.replay_budget import build_plan, load_plan, validate_plan

ROOT = Path(__file__).resolve().parents[1]


class FinalProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = notebook_config(ROOT / "main.ipynb")
        self.original = copy.deepcopy(self.cfg)
        self.cfg.update(json.loads((ROOT / "configs/wp4_final_protocol.json").read_text()))

    def test_final_grid_is_complete_and_preserves_original_protocol(self):
        plan = load_plan(self.cfg, ROOT / "configs/wp4_replay_final.json")
        validate_plan(plan)
        self.assertEqual(len(plan["runs"]), 9)
        self.assertEqual({(r["seed"], r["buffer_total_size"]) for r in plan["runs"]},
                         {(s, b) for s in [42,43,44] for b in [200,1000,2000]})
        for key in self.original:
            if key != "epochs_per_task": self.assertEqual(self.cfg[key], self.original[key])
        self.assertEqual(plan["scope"], "final research measurement")

    def test_final_requires_three_seeds_and_accepted_stopping(self):
        with self.assertRaisesRegex(ValueError, "three independent"):
            build_plan(self.cfg, [200], [42], scope="final research measurement")
        for key, value in [("epochs_per_task",1),("early_stopping",{})]:
            bad = copy.deepcopy(self.cfg); bad[key] = value
            with self.assertRaises(ValueError):
                build_plan(bad, [200], [42,43,44], scope="final research measurement")

    def test_incomplete_or_mislabelled_final_plan_is_rejected(self):
        plan = build_plan(self.cfg, [200,1000], [42,43,44], scope="final research measurement")
        plan["runs"].pop()
        with self.assertRaisesRegex(ValueError, "every budget"):
            validate_plan(plan)
        for scope in [None,"made-up"]:
            plan["scope"] = scope
            with self.assertRaisesRegex(ValueError, "scope"): validate_plan(plan)
