import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from wp4.__main__ import notebook_config

ROOT = Path(__file__).resolve().parents[1]


class PreviewTests(unittest.TestCase):
    def test_cli_prints_actual_pilot_without_ml_imports(self):
        result = subprocess.run([sys.executable, "-B", "-m", "wp4"], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        plan = json.loads(result.stdout)
        self.assertEqual([r["buffer_total_size"] for r in plan["runs"]], [200, 1000, 2000])
        self.assertEqual({r["seed"] for r in plan["runs"]}, {42})
        self.assertEqual({r["config"]["epochs_per_task"] for r in plan["runs"]}, {1})
        self.assertEqual(result.stderr, "")

    def test_cli_invalid_grid_returns_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            grid = Path(directory) / "grid.json"
            grid.write_text('{"schema_version": 99}')
            before = grid.read_bytes()
            result = subprocess.run([sys.executable, "-B", "-m", "wp4", "--grid", str(grid)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("unsupported replay-budget grid schema", result.stderr)
            self.assertEqual(grid.read_bytes(), before)
            self.assertEqual(list(Path(directory).iterdir()), [grid])

    def test_config_reader_never_executes_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must_not_exist"
            notebook = Path(directory) / "notebook.json"
            source = "raise RuntimeError('do not run')\nWP3_TASK_ORDER=['a']\nWP3_TASK_CLASSES={'a':2}\nWP3_CONFIG={'task_order':WP3_TASK_ORDER}"
            notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [source]}]}))
            self.assertEqual(notebook_config(notebook), {"task_order": ["a"]})
            self.assertFalse(marker.exists())

    def test_config_reader_rejects_executable_config_and_duplicates(self):
        for source in ["WP3_CONFIG=dict()", "WP3_TASK_ORDER=[]\nWP3_TASK_ORDER=[]"]:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                notebook = Path(directory) / "notebook.json"
                notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [source]}]}))
                with self.assertRaises(ValueError):
                    notebook_config(notebook)
