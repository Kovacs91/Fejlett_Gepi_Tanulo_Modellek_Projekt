import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from wp123.orders import analyze, export, PROTOCOL_FIELDS, ENVIRONMENT_FIELDS
from wp5_final_fixtures import plan_fixture, tiny_model, write_run


class WP2UpgradeTests(unittest.TestCase):
    def fixture(self, root):
        import torch
        plan=plan_fixture();directory=root/"run";directory.mkdir();(directory/"plan.json").write_text(json.dumps(plan))
        for i,run in enumerate(plan["runs"],1):
            write_run(directory,run,tiny_model(torch,run["method"],run["config"]["task_classes"]),torch)
            (directory/f"run{i:03d}_status.json").write_text(json.dumps({"status":"completed","experiment_name":run["experiment_name"]}))
        return directory,plan

    def references(self, root, directory, plan):
        from wp123.references import build_plan
        refs=root/"refs";refs.mkdir();config=build_plan(plan["base_config"],plan["study"]["seeds"])["config"]
        env={field:None for field in ENVIRONMENT_FIELDS};env["source_sha256"]={"main.ipynb":"a"*64,"wp4/early_stopping.py":"b"*64}
        data={"datasets":{t:{"sha256":"c"*64} for t in config["task_order"]}}
        for target in (directory,refs):
            (target/"environment.json").write_text(json.dumps(env));(target/"data_manifest.json").write_text(json.dumps(data))
        records=[]
        for seed in [42,43,44]:
            for family in ["multihead","freeze","adapter"]:
                records.append({"identity":{"kind":"random_init","seed":seed,"model_family":family,"name":family+str(seed)},
                                "test_accuracy":{t:10 for t in config["task_order"]},"record_sha256":"d"*64})
            for task in config["task_order"]:
                records.append({"identity":{"kind":"single","seed":seed,"tasks":[task],"name":task+str(seed)},"test_accuracy":{task:70},"record_sha256":"d"*64})
            records.append({"identity":{"kind":"joint","seed":seed,"name":"joint"+str(seed)},"test_accuracy":{t:80 for t in config["task_order"]},"record_sha256":"d"*64})
        return refs,{"config":config,"seeds":[42,43,44],"records":records}

    def test_complete_raw_order_report_mean_std_curves_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=self.fixture(root)
            before={p.name:p.read_bytes() for p in directory.iterdir()}
            report=export(directory,root/"analysis",plots=True)
            self.assertEqual(len(report["runs"]),60);self.assertEqual(len(report["summary"]),20)
            self.assertTrue(report["order_study_complete"]);self.assertFalse(report["reference_comparison_available"])
            self.assertEqual(len(report["cross_order_summary"]),5);self.assertEqual({r["n_seeds"] for r in report["cross_order_summary"]},{3})
            self.assertEqual(len(report["curve_rows"]),360);self.assertEqual(len(report["curve_summary"]),120)
            self.assertEqual({r["final_average_accuracy_mean"] for r in report["summary"]},{75})
            self.assertEqual({r["n"] for r in report["summary"]},{3})
            self.assertEqual(len(list((root/"analysis").glob("*.svg"))),20)
            self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir()})
            with self.assertRaises(FileExistsError):export(directory,root/"analysis")

    def test_reference_fwt_learning_gain_joint_gap_and_environment_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=self.fixture(root);refs,reference=self.references(root,directory,plan)
            with patch("wp123.orders.verify_references",return_value=reference):
                report=analyze(directory,refs)
                self.assertTrue(report["reference_comparison_available"])
                self.assertEqual({r["fwt_random_init_pp"] for r in report["runs"]},{10})
                self.assertEqual({r["learning_gain_vs_single_pp"] for r in report["runs"]},{17.5})
                self.assertEqual({r["joint_gap_pp"] for r in report["runs"]},{5})
                env=json.loads((refs/"environment.json").read_text());env["torch"]="different";(refs/"environment.json").write_text(json.dumps(env))
                with self.assertRaisesRegex(ValueError,"environment.*torch"):export(directory,root/"bad",refs)
                self.assertFalse((root/"bad").exists())

    def test_raw_metric_status_and_reference_protocol_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=self.fixture(root);first=plan["runs"][0]
            path=directory/first["output_files"][2];original=path.read_bytes();data=json.loads(original);data["average_forgetting"]=99;path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"metric differs"):analyze(directory)
            path.write_bytes(original)
            status=directory/"run001_status.json";original=status.read_bytes();status.write_text(json.dumps({"status":"failed","experiment_name":first["experiment_name"]}))
            with self.assertRaisesRegex(ValueError,"completed"):analyze(directory)
            status.write_bytes(original)
            refs,reference=self.references(root,directory,plan);reference["config"]["learning_rate"]=.1
            with patch("wp123.orders.verify_references",return_value=reference),self.assertRaisesRegex(ValueError,"protocol.*learning_rate"):
                analyze(directory,refs)
