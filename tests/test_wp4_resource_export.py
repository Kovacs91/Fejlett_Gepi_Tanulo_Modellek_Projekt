import csv
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from wp4.__main__ import notebook_config
from wp4.replay_budget import build_plan
from wp4.resource_plots import export_analysis

ROOT=Path(__file__).resolve().parents[1]


def write_complete_fixture(directory):
    cfg=notebook_config(ROOT/"main.ipynb")
    cfg.update(json.loads((ROOT/"configs/wp4_final_protocol.json").read_text()))
    cfg.update(task_order=["a","b"],task_classes={"a":2,"b":3})
    plan=build_plan(cfg,[200,1000,2000],[42,43,44],scope="final research measurement")
    (directory/"plan.json").write_text(json.dumps(plan))
    for index,run in enumerate(plan["runs"],1):
        budget,seed=run["buffer_total_size"],run["seed"]
        offset={200:0,1000:2,2000:1}[budget]+{42:-1,43:0,44:1}[seed]
        files=run["output_files"]
        with (directory/files[0]).open("w",newline="") as stream:
            csv.writer(stream).writerows([["","a","b"],["after_a",80,40],["after_b",70+offset,90+offset]])
        entries=[]
        for i,task in enumerate(["a","b"],1):
            counts={t:budget//i for t in ["a","b"][:i]};stored=sum(counts.values())
            entries.append({"task":task,"early_stopping":{"restored_best_state":True,"best_epoch":1,"epochs_run":1},
                "memory":{"stored_per_task":counts,"stored_samples":stored,"buffer_total_capacity":budget,
                "sample_indices_per_task":{t:list(range(n)) for t,n in counts.items()},
                "image_tensor_bytes":12*stored,"label_tensor_bytes":8*stored,"buffer_tensor_bytes":20*stored}})
        (directory/files[1]).write_text(json.dumps({"method":"replay","seed":seed,"task_order":["a","b"],
                     "config":run["config"],"run_log":{"per_task":entries,"total_seconds":budget/100+seed/100}}))
        (directory/files[2]).write_text(json.dumps({"seed":seed,"task_order":["a","b"],
            "final_average_accuracy":80+offset,"backward_transfer":-10+offset,"average_forgetting":10-offset}))
        (directory/files[3]).write_bytes(b"\x89PNG\r\n\x1a\nsynthetic heatmap signature only")
        (directory/f"run{index:03d}_status.json").write_text(json.dumps({"status":"completed","experiment_name":run["experiment_name"]}))
    return plan


class ResourceExportTests(unittest.TestCase):
    def test_end_to_end_raw_csv_verification_and_tables_preserve_original_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_complete_fixture(source)
            before={p.name:p.read_bytes() for p in source.iterdir()}
            report=export_analysis(source,root/"analysis",plots=False)
            self.assertEqual(report["pareto_fronts"]["buffer_payload"],[200,1000])
            self.assertEqual(len(report["verified_runs"]),9)
            self.assertEqual(report["points"][0]["final_average_accuracy_sample_std"],1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            self.assertEqual({p.name for p in (root/"analysis").iterdir()},
                             {"resource_analysis.json","resource_comparison.csv"})

    def test_missing_run_or_corrupt_metric_creates_no_analysis_directory(self):
        for failure in ("missing","metric"):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);source=root/"runs";source.mkdir();plan=write_complete_fixture(source)
                if failure=="missing":(source/"run009_status.json").unlink()
                else:
                    path=source/plan["runs"][0]["output_files"][2]
                    data=json.loads(path.read_text());data["final_average_accuracy"]=99;path.write_text(json.dumps(data))
                before={p.name:p.read_bytes() for p in source.iterdir()}
                with self.assertRaises((ValueError,OSError)):export_analysis(source,root/"analysis",plots=False)
                self.assertFalse((root/"analysis").exists())
                self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})

    def test_existing_or_nested_output_rejected_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();existing=root/"existing";existing.mkdir()
            with patch("wp4.resource_plots.analyze_directory") as analyze:
                with self.assertRaises(FileExistsError):export_analysis(source,existing)
                with self.assertRaises(ValueError):export_analysis(source,source/"nested")
            analyze.assert_not_called()

    def test_cli_exports_without_torch_or_plot_dependencies_and_returns_clear_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_complete_fixture(source)
            args=[sys.executable,"-B","-m","wp4.resources","--results-dir",str(source),
                  "--output-dir",str(root/"analysis"),"--no-plots"]
            result=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Verified replay resource report",result.stdout)
            result=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0);self.assertIn("new analysis output",result.stderr)

    def test_actual_matplotlib_exports_png_and_svg_without_training(self):
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib unavailable; actual plot export not tested")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_complete_fixture(source)
            report=export_analysis(source,root/"analysis")
            self.assertTrue((root/"analysis/accuracy_resource_pareto.png").read_bytes().startswith(b"\x89PNG"))
            svg=(root/"analysis/accuracy_resource_pareto.svg").read_text()
            self.assertIn("<svg",svg)
            self.assertIn("Final replay tensor payload",svg)
            self.assertIn("Logged runner elapsed time",svg)
            self.assertEqual(report["points"][0]["n"],3)
