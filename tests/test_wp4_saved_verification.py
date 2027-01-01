import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wp4.data import audit_data, bind_data_root, file_hash
from wp4.replay_budget import build_plan
from wp4.verification import verify_directory, verify_run
from wp4.__main__ import notebook_config

ROOT = Path(__file__).resolve().parents[1]


def write_synthetic_run(directory):
    cfg = notebook_config(ROOT / "main.ipynb")
    cfg.update(task_order=["a","b"], task_classes={"a":2,"b":3})
    cfg["replay"]["buffer_total_size"] = 6
    plan = build_plan(cfg, [6], [42]); run = plan["runs"][0]
    (directory / "plan.json").write_text(json.dumps(plan))
    files = run["output_files"]
    with (directory / files[0]).open("w",newline="") as f:
        csv.writer(f).writerows([["","a","b"],["after_a",80,50],["after_b",70,90]])
    entries = []
    for i, task in enumerate(["a","b"],1):
        counts = {t:6//i for t in ["a","b"][:i]}
        entries.append({"task":task,"memory":{"stored_per_task":counts,"stored_samples":sum(counts.values()),
            "buffer_total_capacity":6,"sample_indices_per_task":{t:list(range(v)) for t,v in counts.items()},
            "image_tensor_bytes":600,"label_tensor_bytes":48,"buffer_tensor_bytes":648}})
    saved = {"method":"replay","seed":42,"task_order":["a","b"],"config":cfg,
             "run_log":{"per_task":entries,"total_seconds":1.25}}
    (directory / files[1]).write_text(json.dumps(saved))
    metrics = {"seed":42,"task_order":["a","b"],"final_average_accuracy":80,
               "backward_transfer":-10,"average_forgetting":10}
    (directory / files[2]).write_text(json.dumps(metrics))
    (directory / files[3]).write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
    (directory / "run001_status.json").write_text(json.dumps({"status":"completed","experiment_name":run["experiment_name"]}))
    return run


class SavedVerificationTests(unittest.TestCase):
    def test_saved_matrix_and_metrics_are_independently_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp); run=write_synthetic_run(directory)
            checked=verify_run(directory,run)
            self.assertEqual(checked["backward_transfer"],-10)
            self.assertEqual(checked["average_forgetting"],10)
            report=verify_directory(directory)
            self.assertEqual(report["budget_summary"][0]["final_average_accuracy_mean"],80)
            self.assertIsNone(report["budget_summary"][0]["final_average_accuracy_sample_std"])

    def test_modified_metric_missing_status_and_capacity_are_rejected(self):
        for kind in ("metric","status","capacity"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temp:
                directory=Path(temp);run=write_synthetic_run(directory)
                if kind=="metric":
                    p=directory/run["output_files"][2];d=json.loads(p.read_text());d["backward_transfer"]=0;p.write_text(json.dumps(d))
                elif kind=="status":(directory/"run001_status.json").unlink()
                else:
                    p=directory/run["output_files"][1];d=json.loads(p.read_text());d["run_log"]["per_task"][-1]["memory"]["buffer_total_capacity"]=7;p.write_text(json.dumps(d))
                with self.assertRaises((ValueError,FileNotFoundError)):verify_run(directory,run)

    def test_utf8_artifacts_verify_with_windows_legacy_default_encoding(self):
        """Simulate cp1252, even on a UTF-8 laptop; use real temporary files."""
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            run = write_synthetic_run(directory)
            # Match production ensure_ascii=False, including Hungarian text.
            for path in directory.glob("*.json"):
                data = json.loads(path.read_text(encoding="utf-8"))
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            before = {p.name: p.read_bytes() for p in directory.iterdir()}
            original_read, original_open = Path.read_text, Path.open

            def legacy_read(path, encoding=None, errors=None):
                return original_read(path, encoding=encoding or "cp1252", errors=errors)

            def legacy_open(path, mode="r", buffering=-1, encoding=None,
                            errors=None, newline=None):
                return original_open(path, mode, buffering,
                                     encoding if "b" in mode else encoding or "cp1252",
                                     errors, newline)

            with patch.object(Path, "read_text", legacy_read), \
                 patch.object(Path, "open", legacy_open):
                checked = verify_run(directory, run)
                report = verify_directory(directory)
            self.assertEqual(checked["backward_transfer"], -10)
            self.assertEqual(len(report["verified_runs"]), 1)
            self.assertEqual(before, {p.name: p.read_bytes() for p in directory.iterdir()})

    def test_utf8_decoding_does_not_allow_a_changed_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            run = write_synthetic_run(directory)
            path = directory / run["output_files"][1]
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["config"]["learning_rate"] *= 2
            path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "saved configuration differs"):
                verify_run(directory, run)

    def test_training_cli_preview_has_nine_runs_and_requires_explicit_training(self):
        r=subprocess.run([sys.executable,"-B","-m","wp4.train"],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(len(json.loads(r.stdout)["runs"]),9)
        r=subprocess.run([sys.executable,"-B","-m","wp4.train","--train"],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn("--output-dir is required",r.stderr)

    def test_data_root_wrapper_overrides_download_without_changing_other_arguments(self):
        calls=[]
        def Data(**kwargs):calls.append(kwargs);return kwargs
        runtime={"medmnist":SimpleNamespace(Fake=Data),"INFO":{"fake":{"python_class":"Fake"}}}
        with tempfile.TemporaryDirectory() as temp:
            bind_data_root(runtime,temp,False)
            runtime["medmnist"].Fake(split="train",download=True,as_rgb=True)
            self.assertEqual(calls,[{"split":"train","download":False,"as_rgb":True,"root":str(Path(temp).resolve())}])

    def test_data_audit_checks_official_checksum_and_split_counts(self):
        class Loader:
            def __init__(self,n,drop=False):self.dataset=[None]*n;self.drop_last=drop
            def __len__(self):return len(self.dataset)//2 if self.drop_last else (len(self.dataset)+1)//2
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/"fake.npz";p.write_bytes(b"synthetic dataset")
            bundle={s+"_loader":Loader(n,s=="train") for s,n in [("train",5),("val",3),("test",3)]}
            info={"MD5":file_hash(p,"md5"),"url":"synthetic","n_samples":{"train":5,"val":3,"test":3}}
            runtime={"INFO":{"fake":info},"get_cl_data":lambda *a:bundle}
            result=audit_data(runtime,["fake"],root,2)
            self.assertEqual(result["datasets"]["fake"]["effective_train_samples_per_epoch"],4)
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"checksum"):audit_data(runtime,["fake"],root,2)
