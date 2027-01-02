import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from wp4.data import file_hash
from wp5.closing_report import analyze,adjacency_contrasts,export
from wp5_final_fixtures import plan_fixture,make_similarity,tiny_model,write_run


def write_closing_fixture(root):
    import torch
    plan=plan_fixture();directory=root/"run";directory.mkdir();similarity=make_similarity(root/"data",directory/"similarity",plan)
    (directory/"plan.json").write_text(json.dumps(plan))
    (directory/"environment.json").write_text(json.dumps({"device":"cpu","similarity_manifest_sha256":file_hash(directory/"similarity/similarity_manifest.json")}))
    (directory/"data_manifest.json").write_text(json.dumps({"datasets":{t:{"sha256":r["sha256"]} for t,r in similarity["datasets"].items()}}))
    for i,run in enumerate(plan["runs"],1):
        model=tiny_model(torch,run["method"],run["config"]["task_classes"]);matrix,log=write_run(directory,run,model,torch)
        stem=run["experiment_name"]+f"_seed{run['seed']}";params=log["per_task"][-1]["parameter_accounting"]
        buffer=log["per_task"][-1]["memory"]["buffer_tensor_bytes"] if run["method"]=="replay" else 0
        state=72 if run["method"]=="ewc" else 0
        (directory/(stem+"_resources.json")).write_text(json.dumps({"schema_version":1,"method":run["method"],"variant":run["variant"],"seed":run["seed"],"device":"cpu",
            "parameters":params,"observation":{"measured_run_wall_seconds":3.,"cuda_peak_allocated_bytes":None,"cuda_peak_reserved_bytes":None,"process_lifetime_peak_rss_bytes":None},
            "replay_buffer_tensor_bytes":buffer,"method_state_tensor_bytes":state,"persistent_tensor_bytes":params["parameter_tensor_bytes"]+params["model_buffer_tensor_bytes"]+buffer+state,
            "environment_sha256":file_hash(directory/"environment.json"),"data_manifest_sha256":file_hash(directory/"data_manifest.json")}))
        (directory/(stem+"_reevaluation.json")).write_text(json.dumps({"final_test_accuracy":dict(zip(run["config"]["task_order"],matrix[-1])),"checkpoint_sha256":"a"*64}))
        (directory/f"run{i:03d}_status.json").write_text(json.dumps({"status":"completed","experiment_name":run["experiment_name"],"seed":run["seed"],"method":run["method"],"order_name":run["order_name"]}))
    return directory,plan


class ClosingReportTests(unittest.TestCase):
    def test_full_verified_export_preserves_inputs_and_discloses_missing_references(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=write_closing_fixture(root)
            before={p.relative_to(directory).as_posix():p.read_bytes() for p in directory.rglob("*") if p.is_file()}
            result=export(directory,root/"report",plots=True)
            self.assertEqual(result["best_observed_combination"]["final_average_accuracy_mean"],75)
            self.assertEqual(len(result["adjacency_contrasts"]),5);self.assertEqual(len(result["order_reference_analysis"]["cross_order_summary"]),5)
            self.assertFalse(result["reference_comparison_available"]);self.assertFalse(result["similarity_analysis"]["checkpoint_archive_complete"])
            self.assertEqual({r["interpretation"] for r in result["adjacency_contrasts"]},{"no_observed_mean_difference"})
            self.assertTrue(all(r["pearson_r"] is None for r in result["similarity_analysis"]["descriptive_correlations"]))
            self.assertIn("Nincs csatolt",(root/"report/KUTATASI_ERTEKELES.md").read_text())
            self.assertEqual(len(list((root/"report/task_curves").glob("*.svg"))),20)
            self.assertEqual(before,{p.relative_to(directory).as_posix():p.read_bytes() for p in directory.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):export(directory,root/"report")

    def test_equal_distance_has_no_invented_contrast_and_ties_use_seed_means(self):
        plan={"study":{"methods":["sequential"],"seeds":[42,43,44]}}
        points=[{"distance_kind":"pixel","method":"sequential","order_name":name,"adjacent_distance_mean":distance} for name,distance in (("x",1),("y",1),("z",2))]
        runs=[{"method":"sequential","seed":seed,"order_name":name,"average_forgetting":value} for seed in [42,43,44] for name,value in (("x",10),("y",20),("z",30))]
        result=adjacency_contrasts({"order_summary":points,"verified_runs":runs},plan)[0]
        self.assertEqual(result["closest_orders"],["x","y"]);self.assertEqual(result["closest_minus_furthest_forgetting_mean_pp"],-15)
        for row in points:row["adjacent_distance_mean"]=1
        self.assertIsNone(adjacency_contrasts({"order_summary":points,"verified_runs":runs},plan)[0]["closest_minus_furthest_forgetting_mean_pp"])

    def test_incomplete_or_corrupt_measurement_rejected_before_report_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=write_closing_fixture(root)
            with self.assertRaisesRegex(ValueError,"checkpoint missing"):export(directory,root/"missing",require_checkpoints=True)
            self.assertFalse((root/"missing").exists())
            path=directory/plan["runs"][0]["output_files"][2];d=json.loads(path.read_text());d["average_forgetting"]=99;path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"metric differs"):export(directory,root/"bad")
            self.assertFalse((root/"bad").exists())

    def test_reference_report_gate_is_forwarded_after_strict_wp5_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,plan=write_closing_fixture(root)
            with patch("wp5.closing_report.analyze_orders",side_effect=ValueError("reference protocol differs")) as gate:
                with self.assertRaisesRegex(ValueError,"reference protocol"):export(directory,root/"bad",references_dir=root/"refs")
            gate.assert_called_once_with(directory,root/"refs",require_order_study=True)
            self.assertFalse((root/"bad").exists())

    def test_report_import_does_not_create_model_or_import_torch(self):
        import subprocess,sys
        result=subprocess.run([sys.executable,"-B","-c",'import sys; import wp5.closing_report; assert "torch" not in sys.modules; assert "medmnist" not in sys.modules'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_required_checkpoint_gate_also_covers_attached_references(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory=root/"run";directory.mkdir();(directory/"plan.json").write_text(json.dumps(plan_fixture()))
            with patch("wp5.closing_report.analyze_final",return_value={}) as wp5, \
                 patch("wp123.reference_verification.verify_references",side_effect=ValueError("reference checkpoint missing")) as refs, \
                 patch("wp5.closing_report.analyze_orders") as orders:
                with self.assertRaisesRegex(ValueError,"reference checkpoint missing"):export(directory,root/"bad",root/"refs",require_checkpoints=True)
            wp5.assert_called_once_with(directory,require_checkpoints=True)
            refs.assert_called_once_with(root/"refs",require_checkpoints=True);orders.assert_not_called();self.assertFalse((root/"bad").exists())
