import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from wp4.comparison_plots import export_comparison
from wp4.comparison_resources import build_comparison_report
from wp4.verification import verify_directory
from wp4_comparison_fixtures import write_suite

ROOT=Path(__file__).resolve().parents[1]


class ComparisonExportTests(unittest.TestCase):
    def test_tables_and_cli_use_full_verified_suite_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_suite(source)
            before={p.name:p.read_bytes() for p in source.iterdir()}
            report=export_comparison(source,root/"tables",plots=False)
            self.assertEqual(len(report["points"]),7)
            args=[sys.executable,"-B","-m","wp4.comparison_resources","--results-dir",str(source),"--output-dir",str(root/"cli"),"--no-plots"]
            result=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Verified full WP4 comparison",result.stdout)
            result=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})

    def test_corrupt_input_creates_no_report_and_preserves_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_suite(source);(source/"run021_status.json").unlink()
            with self.assertRaises((ValueError,OSError)):export_comparison(source,root/"report",plots=False)
            self.assertFalse((root/"report").exists())
            with self.assertRaises(ValueError):export_comparison(source,source/"nested")

    def test_cuda_peak_front_requires_complete_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp);write_suite(source);verified=verify_directory(source)
            for r in verified["verified_runs"]:r.update(cuda_peak_allocated_bytes=1000,cuda_peak_reserved_bytes=2000)
            report=build_comparison_report(verified)
            self.assertIn("cuda_peak_allocated",report["pareto_fronts"])
            verified["verified_runs"][0]["cuda_peak_allocated_bytes"]=None
            with self.assertRaises(ValueError):build_comparison_report(verified)

    def test_actual_png_svg_and_adapter_figure_export(self):
        if importlib.util.find_spec("matplotlib") is None:self.skipTest("matplotlib unavailable; real plot export not tested")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"runs";source.mkdir();write_suite(source)
            report=export_comparison(source,root/"report")
            for name in ("method_accuracy_resource_pareto","adapter_parameter_allocation"):
                self.assertTrue((root/"report"/(name+".png")).read_bytes().startswith(b"\x89PNG"))
                self.assertIn("<svg",(root/"report"/(name+".svg")).read_text())
            self.assertEqual(report["adapter_allocation"]["adapter_parameters_total"],8)

    def test_importing_exports_does_not_import_ml_or_plot_libraries(self):
        subprocess.run([sys.executable,"-B","-c","import sys;import wp4.comparison_plots;assert 'torch' not in sys.modules;assert 'matplotlib' not in sys.modules"],cwd=ROOT,check=True)
