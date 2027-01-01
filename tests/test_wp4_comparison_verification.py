import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wp4.verification import verify_directory
from wp4.comparison_resources import analyze_comparison,build_comparison_report,pareto_variants
from wp4.train import run_final
from wp4_comparison_fixtures import write_suite,plan_fixture,write_run


class ComparisonVerificationTests(unittest.TestCase):
    def test_complete_untrained_fixture_verifies_all_methods(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp);write_suite(source);before={p.name:p.read_bytes() for p in source.iterdir()}
            report=analyze_comparison(source)
            self.assertEqual(len(report["verified_runs"]),21);self.assertEqual(len(report["points"]),7)
            self.assertNotIn("cuda_peak_allocated",report["pareto_fronts"])
            self.assertEqual({p["n"] for p in report["points"]},{3})
            self.assertEqual(report["points"][0]["final_average_accuracy_sample_std"],1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})

    def test_corrupt_resources_provenance_parameters_and_missing_status_rejected(self):
        for corruption in ("bytes","environment","parameters","missing"):
            with self.subTest(corruption=corruption),tempfile.TemporaryDirectory() as temp:
                source=Path(temp);plan=write_suite(source);r=plan["runs"][0]
                resource=source/(r["experiment_name"]+f"_seed{r['seed']}_resources.json")
                if corruption=="missing":(source/"run021_status.json").unlink()
                else:
                    data=json.loads(resource.read_text())
                    if corruption=="bytes":data["persistent_tensor_bytes"]+=1
                    elif corruption=="environment":data["environment_sha256"]="invalid"
                    else:data["parameters"]["total_parameters"]+=1
                    resource.write_text(json.dumps(data))
                with self.assertRaises((ValueError,OSError)):analyze_comparison(source)

    def test_partial_seed_groups_unknown_values_and_legacy_report_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp);write_suite(source);verified=verify_directory(source)
            for change in (lambda d:d["verified_runs"].pop(),lambda d:d.update(family="legacy"),
                           lambda d:d["verified_runs"][0].update(persistent_tensor_bytes=float("nan"))):
                bad=copy.deepcopy(verified);change(bad)
                with self.assertRaises(ValueError):build_comparison_report(bad)

    def test_pareto_ties_and_strict_domination(self):
        points=[{"variant":"a","final_average_accuracy_mean":80,"cost":10},
                {"variant":"b","final_average_accuracy_mean":80,"cost":10},
                {"variant":"c","final_average_accuracy_mean":79,"cost":11}]
        self.assertEqual(pareto_variants(points,"cost"),["a","b"])

    def test_invalid_plan_rejected_before_loading_runtime(self):
        plan=plan_fixture();plan["runs"].pop()
        with tempfile.TemporaryDirectory() as temp,patch("wp4.train.load_runtime") as runtime:
            with self.assertRaises(ValueError):run_final(plan,Path(temp)/"new",Path(temp)/"data")
            runtime.assert_not_called();self.assertFalse((Path(temp)/"new").exists())


    def test_synthetic_cuda_reserved_peak_cannot_be_below_allocated_peak(self):
        from wp4.verification import verify_run
        from wp4.data import file_hash
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp);plan=write_suite(source);run=plan["runs"][0]
            (source/"environment.json").write_text(json.dumps({"device":"cuda","synthetic_no_hardware":True}))
            path=source/(run["experiment_name"]+f"_seed{run['seed']}_resources.json")
            resource=json.loads(path.read_text());resource["device"]="cuda"
            resource["environment_sha256"]=file_hash(source/"environment.json")
            resource["observation"].update(cuda_peak_allocated_bytes=1000,cuda_peak_reserved_bytes=500)
            path.write_text(json.dumps(resource))
            with self.assertRaisesRegex(ValueError,"reserved peak"):verify_run(source,run)
            resource["observation"]["cuda_peak_reserved_bytes"]=2000;path.write_text(json.dumps(resource))
            self.assertEqual(verify_run(source,run)["cuda_peak_allocated_bytes"],1000)


    def test_partial_unknown_rss_does_not_invent_average_or_block_core_report(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp);write_suite(source);verified=verify_directory(source)
            verified["verified_runs"][0]["process_lifetime_peak_rss_bytes"]=1000
            for r in verified["verified_runs"]:
                if r["variant"]=="adapter":r["process_lifetime_peak_rss_bytes"]=2000
            report=build_comparison_report(verified)
            point=next(p for p in report["points"] if p["variant"]==verified["verified_runs"][0]["variant"])
            self.assertIsNone(point["process_lifetime_peak_rss_bytes_mean"])
            self.assertEqual(point["process_lifetime_peak_rss_available_n"],1)
            self.assertEqual(len({tuple(sorted(p.keys())) for p in report["points"]}),1)
            from wp4.resources import save_tables
            save_tables(report,source/"synthetic-table-export")
            self.assertTrue((source/"synthetic-table-export/resource_comparison.csv").is_file())
