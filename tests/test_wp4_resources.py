import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from wp4.resources import analyze_directory, build_report, pareto_budgets, save_tables


def fixture():
    runs=[]
    for budget,accuracy,payload,seconds in [(200,70,600,30),(1000,80,3000,25),(2000,79,6000,40)]:
        for seed,offset in [(42,-1),(43,0),(44,1)]:
            runs.append({"seed":seed,"buffer_total_size":budget,"final_average_accuracy":accuracy+offset,
                         "backward_transfer":-5+offset,"average_forgetting":5-offset,
                         "final_buffer_tensor_bytes":payload,"total_seconds":seconds+offset,"sha256":{}})
    return {"scope":"final research measurement","verified_runs":runs,"budget_summary":["deliberately ignored"]}


class ResourceTests(unittest.TestCase):
    def test_hand_computed_means_sample_sd_and_two_fronts(self):
        report=build_report(fixture());points=report["points"]
        self.assertEqual(points[0]["final_average_accuracy_mean"],70)
        self.assertEqual(points[0]["final_average_accuracy_sample_std"],1)
        self.assertEqual(points[0]["final_buffer_tensor_bytes_sample_std"],0)
        self.assertEqual(report["pareto_fronts"],{"buffer_payload":[200,1000],"logged_run_time":[1000]})
        self.assertTrue(points[0]["pareto_buffer_payload"])
        self.assertFalse(points[0]["pareto_logged_run_time"])
        self.assertEqual(points[0]["backward_transfer_mean"],-5)

    def test_equal_objectives_are_both_nondominated(self):
        points=[{"buffer_total_size":b,"final_average_accuracy_mean":80,"bytes":100} for b in [1,2]]
        self.assertEqual(pareto_budgets(points,"bytes"),[1,2])

    def test_weak_dominance_requires_one_strict_improvement(self):
        points=[{"buffer_total_size":1,"final_average_accuracy_mean":80,"bytes":100},
                {"buffer_total_size":2,"final_average_accuracy_mean":80,"bytes":200},
                {"buffer_total_size":3,"final_average_accuracy_mean":90,"bytes":200}]
        self.assertEqual(pareto_budgets(points,"bytes"),[1,3])

    def test_input_order_does_not_change_front(self):
        data=fixture();data["verified_runs"].reverse()
        self.assertEqual(build_report(data)["points"],build_report(fixture())["points"])

    def test_pilot_incomplete_and_duplicate_seeds_are_rejected(self):
        mutations=[lambda d:d.update(scope="engineering pilot; not final research results"),
                   lambda d:d["verified_runs"].pop(),
                   lambda d:d["verified_runs"].append(copy.deepcopy(d["verified_runs"][0])),
                   lambda d:d.update(verified_runs=[r for r in d["verified_runs"] if r["seed"]!=44])]
        for change in mutations:
            d=fixture();change(d)
            with self.assertRaises(ValueError):build_report(d)

    def test_nonfinite_negative_and_invalid_measurements_are_rejected(self):
        for key,value in [("total_seconds",float("nan")),("total_seconds",-1),
                          ("final_buffer_tensor_bytes",float("inf")),("final_buffer_tensor_bytes",0.5),
                          ("final_average_accuracy",101),("final_average_accuracy",True)]:
            d=fixture();d["verified_runs"][0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):build_report(d)

    def test_signed_forgetting_is_preserved(self):
        d=fixture()
        for r in d["verified_runs"]:r["average_forgetting"]=-2
        self.assertEqual(build_report(d)["points"][0]["average_forgetting_mean"],-2)

    def test_tables_round_trip_without_overwriting(self):
        report=build_report(fixture())
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/"report";save_tables(report,output)
            saved=json.loads((output/"resource_analysis.json").read_text())
            self.assertEqual(saved,report)
            with (output/"resource_comparison.csv").open(newline="",encoding="utf-8") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(json.loads(rows[0]["seeds"]),[42,43,44])
            before={p.name:p.read_bytes() for p in output.iterdir()}
            with self.assertRaises(FileExistsError):save_tables(report,output)
            self.assertEqual(before,{p.name:p.read_bytes() for p in output.iterdir()})

    def test_analysis_calls_independent_verifier_and_records_plan_hash(self):
        from wp4.train import final_plan
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);(directory/"plan.json").write_text(json.dumps(final_plan(root)))
            before=(directory/"plan.json").read_bytes()
            with patch("wp4.resources.verify_directory",return_value=fixture()) as verify:
                report=analyze_directory(directory)
            verify.assert_called_once_with(directory.resolve())
            self.assertEqual(len(report["input_plan_sha256"]),64)
            self.assertEqual(len(report["config_sha256"]),9)
            self.assertEqual((directory/"plan.json").read_bytes(),before)

    def test_verifier_error_propagates_without_writing(self):
        from wp4.train import final_plan
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);(directory/"plan.json").write_text(json.dumps(final_plan(root)))
            with patch("wp4.resources.verify_directory",side_effect=ValueError("corrupt artifact")):
                with self.assertRaisesRegex(ValueError,"corrupt artifact"):analyze_directory(directory)
            self.assertEqual([p.name for p in directory.iterdir()],["plan.json"])

    def test_module_import_has_no_ml_or_plot_imports(self):
        root=Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable,"-B","-c","import sys;import wp4.resources;assert 'torch' not in sys.modules;assert 'matplotlib' not in sys.modules"],cwd=root,check=True)
