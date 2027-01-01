import csv
from pathlib import Path
import tempfile
import unittest
from wp123.metrics import curves, transfer, export_curves, validate_matrix


class WP1UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.tasks = ["a", "b", "c"]
        self.matrix = [[80, 30, 20], [70, 85, 40], [60, 90, 95]]

    def test_hand_computed_signed_curves_match_final_forgetting(self):
        rows = curves(self.matrix, self.tasks)
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["signed_forgetting_pp"] for r in rows[-3:]], [20, -5, 0])
        self.assertEqual([r["backward_transfer_pp"] for r in rows[-3:]], [-20, 5, 0])
        self.assertEqual(rows[0]["signed_forgetting_pp"], 0)

    def test_fwt_uses_before_learning_and_measured_random_reference(self):
        result = transfer(self.matrix, self.tasks, {"a": 10, "b": 20, "c": 25}, {"a": 80, "b": 75, "c": 90})
        self.assertEqual(result["fwt_random_init_pp"], 12.5)
        self.assertEqual(result["learning_gain_vs_single_pp"], 7.5)
        self.assertNotEqual(result["fwt_random_init_pp"], result["learning_gain_vs_single_pp"])

    def test_missing_reference_invalid_matrix_and_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            transfer(self.matrix, self.tasks, {}, {})
        for bad in ([[float("nan")]*3]*3, [[101]*3]*3, [[True]*3]*3, [[1, 2]]):
            with self.assertRaises(ValueError): validate_matrix(bad, self.tasks)

    def test_regenerated_csv_png_svg_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); matrix = root / "R.csv"
            with matrix.open("w", newline="") as stream:
                csv.writer(stream).writerows([["", *self.tasks], *[["after_"+t, *r] for t, r in zip(self.tasks, self.matrix)]])
            before = matrix.read_bytes(); output = root / "analysis"
            rows = export_curves(matrix, output)
            self.assertEqual(len(rows), 6); self.assertEqual(matrix.read_bytes(), before)
            for ext in ("png", "svg", "csv", "json"): self.assertTrue((output / ("forgetting_curves."+ext)).is_file())
            with self.assertRaises(FileExistsError): export_curves(matrix, output)
