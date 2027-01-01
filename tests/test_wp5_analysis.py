import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from wp5.analysis import ORDERS, DISTANCES, analyze, correlation, export, ranks, read_distance

ROOT = Path(__file__).resolve().parents[1]


def fixture(source):
    tasks = ["a", "b", "árnyék"]
    for name in DISTANCES.values():
        with (source / name).open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([["", *tasks], ["a", 0, 1, 3], ["b", 1, 0, 2], ["árnyék", 3, 2, 0]])
    orders = [tasks, ["a", "árnyék", "b"], ["b", "a", "árnyék"], list(reversed(tasks))]
    for index, (name, order) in enumerate(zip(ORDERS, orders)):
        saved = {"experiment_name": name, "seed": 42, "task_order": order,
                 "final_average_accuracy": 90-index*10, "average_forgetting": 15, "backward_transfer": -15,
                 "forgetting_per_task": {order[0]: 10, order[1]: 20},
                 "bwt_per_task": {order[0]: -10, order[1]: -20}}
        (source / (name + "_seed42_metrics.json")).write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")


class SimilarityAnalysisTests(unittest.TestCase):
    def test_hand_computed_adjacency_and_future_exposure(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp); fixture(source)
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            report = analyze(source)
            row = report["order_rows"][0]
            self.assertEqual(row["adjacent_distance_mean"], 1.5)
            exposure = report["task_exposure_rows"][0]
            self.assertEqual(exposure["mean_later_task_distance"], 2)
            self.assertEqual(exposure["next_task_distance"], 1)
            self.assertEqual(exposure["later_task_count"], 2)
            self.assertEqual(exposure["final_forgetting"], 10)
            self.assertEqual(len(report["order_rows"]), 8)
            self.assertEqual(len(report["source_sha256"]), 6)
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
            self.assertIn("exploratory", report["scope"])
            self.assertTrue(all(r["pearson_r"] is None for r in report["descriptive_correlations"]
                                if r["outcome"] == "average_forgetting"))

    def test_correlations_ties_and_undefined_values(self):
        self.assertEqual(ranks([2, 1, 2]), [2.5, 1, 2.5])
        self.assertAlmostEqual(correlation([1, 2, 3], [6, 4, 2]), -1)
        self.assertIsNone(correlation([1, 1, 1], [2, 3, 4]))
        for bad in ([float("nan"), 2], [True, 2]):
            with self.assertRaises(ValueError): correlation(bad, [1, 2])

    def test_corrupt_matrix_shape_symmetry_and_numbers_rejected(self):
        for corruption in ("shape", "symmetry", "nan", "negative", "diagonal", "labels"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as temp:
                source = Path(temp); fixture(source); path = source / DISTANCES["feature_cosine"]
                rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
                if corruption == "shape": rows.pop()
                elif corruption == "symmetry": rows[1][2] = "4"
                elif corruption == "nan": rows[1][2] = "nan"
                elif corruption == "negative": rows[1][2] = "-1"
                elif corruption == "diagonal": rows[1][1] = "1"
                else: rows[1][0] = "unknown"
                with path.open("w", encoding="utf-8", newline="") as stream: csv.writer(stream).writerows(rows)
                with self.assertRaises(ValueError): read_distance(path)

    def test_identity_missing_task_and_inconsistent_average_rejected_before_export(self):
        for corruption in ("seed", "order", "average", "name", "nan"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as temp:
                source = Path(temp); fixture(source); path = source / (ORDERS[0] + "_seed42_metrics.json")
                saved = json.loads(path.read_text(encoding="utf-8"))
                if corruption == "seed": saved["seed"] = True
                elif corruption == "order": saved["task_order"][0] = "unknown"
                elif corruption == "average": saved["average_forgetting"] = 0
                elif corruption == "name": saved["experiment_name"] = "other"
                else: saved["final_average_accuracy"] = float("nan")
                path.write_text(json.dumps(saved), encoding="utf-8")
                output = source / "must_not_exist"
                with self.assertRaises(ValueError): export(source, output)
                self.assertFalse(output.exists())

    def test_export_preserves_sources_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp); fixture(source)
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            output = source / "new_analysis"; report = export(source, output)
            self.assertEqual(json.loads((output / "similarity_analysis.json").read_text(encoding="utf-8")), report)
            self.assertEqual(len(list(output.glob("*.csv"))), 4)
            after = {p.name: p.read_bytes() for p in output.iterdir()}
            with self.assertRaises(FileExistsError): export(source, output)
            self.assertEqual(after, {p.name: p.read_bytes() for p in output.iterdir()})
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()})

    def test_actual_historical_inputs_are_explicitly_not_final(self):
        report = analyze(ROOT / "results")
        self.assertEqual(report["seeds"], [42])
        self.assertEqual(len(report["pairwise_distances"]), 20)
        self.assertEqual(len(report["task_exposure_rows"]), 32)
        self.assertTrue(any("drop_last=True" in s for s in report["limitations"]))
        self.assertTrue(any("independent" in s for s in report["limitations"]))

    def test_cli_preview_needs_no_torch_and_creates_no_output(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp); fixture(source)
            before = sorted(p.name for p in source.iterdir())
            code = "import sys;sys.modules['torch']=None;from wp5.__main__ import main;main()"
            result = subprocess.run([sys.executable, "-B", "-c", code, "--results-dir", str(source)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["seeds"], [42])
            self.assertEqual(before, sorted(p.name for p in source.iterdir()))

    def test_cli_invalid_input_and_plot_without_output_give_clear_errors(self):
        for args in (["--results-dir", "/missing/wp5/source"], ["--plots"]):
            result = subprocess.run([sys.executable, "-B", "-m", "wp5", *args], cwd=ROOT,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("error", result.stderr.lower())

    def test_plot_exports_from_synthetic_data_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp); fixture(source); output = source / "plots"
            export(source, output, plots=True)
            self.assertTrue((output / "similarity_order_outcomes.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("<svg", (output / "similarity_order_outcomes.svg").read_text(encoding="utf-8"))
