import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from wp4.measurement_report import analyze,export
from wp4_comparison_fixtures import write_suite


class MeasurementReportTests(unittest.TestCase):
    def test_verified_measurement_report_and_no_source_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"source";source.mkdir();write_suite(source)
            before={p.name:p.read_bytes() for p in source.iterdir()}
            report=export(source,root/"report")
            self.assertEqual(report["verified_runs_count"],21);self.assertEqual(len(report["paired_seed_differences"]),7)
            self.assertEqual(report["verification_representation"]["environment"],"exact")
            self.assertIn("Negatív eredmények",(root/"report/MERESI_ERTEKELÉS.md").read_text())
            self.assertFalse(report["checkpoint_archive_verified"])
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            with self.assertRaises(FileExistsError):export(source,root/"report")

    def test_hash_proven_crlf_reconstruction_in_temporary_copy_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write_suite(root)
            env=root/"environment.json";value=json.loads(env.read_text());text=json.dumps(value,indent=2)+"\n";env.write_text(text)
            expected=hashlib.sha256(text.replace("\n","\r\n").encode()).hexdigest()
            for p in root.glob("*_resources.json"):
                r=json.loads(p.read_text());r["environment_sha256"]=expected;p.write_text(json.dumps(r))
            original=env.read_bytes();report=analyze(root)
            self.assertIn("CRLF",report["verification_representation"]["environment"]);self.assertEqual(original,env.read_bytes())
            env.write_text(text.replace('"cpu"','"cuda"'))
            with self.assertRaisesRegex(ValueError,"provenance hash mismatch"):analyze(root)

    def test_corrupt_metric_or_saved_summary_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"source";source.mkdir();plan=write_suite(source)
            p=source/plan["runs"][0]["output_files"][2];original=p.read_bytes();d=json.loads(original);d["average_forgetting"]=99;p.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"metric differs"):export(source,root/"bad")
            self.assertFalse((root/"bad").exists());p.write_bytes(original)
            (source/"comparison_summary.json").write_text(json.dumps({"points":[]}))
            with self.assertRaisesRegex(ValueError,"summary differs"):analyze(source)

    def test_report_import_requires_no_ml_runtime(self):
        import subprocess,sys
        result=subprocess.run([sys.executable,"-B","-c",'import sys; import wp4.measurement_report; assert "torch" not in sys.modules; assert "medmnist" not in sys.modules'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
