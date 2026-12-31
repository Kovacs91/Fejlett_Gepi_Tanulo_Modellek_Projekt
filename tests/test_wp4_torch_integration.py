"""Real CPU PyTorch integration on synthetic splits; no MedMNIST downloads."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from wp4.replay_budget import build_plan, execute_plan


def synthetic_split(n, classes, seed=1):
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    class Split(Dataset):
        def __init__(self):
            self.labels = (np.arange(n) % classes).astype(np.int64).reshape(-1, 1)
            self.images = torch.rand(n, 3, 28, 28, generator=torch.Generator().manual_seed(seed))
        def __len__(self): return n
        def __getitem__(self, index): return self.images[index], self.labels[index]
    return Split()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed; use .venv")
class TorchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from wp4.runtime import load_runtime
        cls.torch = torch
        cls.load_runtime = staticmethod(load_runtime)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.plot_cache = tempfile.TemporaryDirectory()
        cls.previous_plot_cache = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cls.plot_cache.name

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)
        if cls.previous_plot_cache is None:
            os.environ.pop("MPLCONFIGDIR", None)
        else:
            os.environ["MPLCONFIGDIR"] = cls.previous_plot_cache
        cls.plot_cache.cleanup()

    def test_loading_runtime_has_no_experiment_side_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "not-created"
            runtime = self.load_runtime(output)
            other = self.load_runtime(output)
            self.assertFalse(output.exists())
            self.assertEqual(runtime["_WP3_DATA_CACHE"], {})
            self.assertIsNot(runtime["_WP3_DATA_CACHE"], other["_WP3_DATA_CACHE"])
            self.assertIsNot(runtime["WP3_CONFIG"], other["WP3_CONFIG"])
            self.assertEqual(str(runtime["device"]), "cpu")
            self.assertNotIn("model", runtime)
            self.assertNotIn("wp3_runs", runtime)

    def test_real_multihead_optimizer_routes_gradients(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as temp:
            runtime = self.load_runtime(temp)
            runtime["set_seed"](42)
            model = runtime["MultiHeadResNet18"]({"a": 2, "b": 3})
            x = torch.rand(4, 3, 28, 28)
            inactive = {k: v.detach().clone() for k, v in model.heads["b"].state_dict().items()}
            active = model.heads["a"].weight.detach().clone()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, "a")
            self.assertEqual(logits.shape, (4, 2))
            torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1])).backward()
            self.assertIsNotNone(model.heads["a"].weight.grad)
            self.assertIsNone(model.heads["b"].weight.grad)
            optimizer.step()
            self.assertFalse(torch.equal(active, model.heads["a"].weight))
            for k, v in model.heads["b"].state_dict().items():
                self.assertTrue(torch.equal(v, inactive[k]))
            model.eval()
            self.assertEqual(model(x, "b").shape, (4, 3))

    def test_real_two_task_replay_training_and_artifact_roundtrip(self):
        import numpy as np
        from torch.utils.data import DataLoader
        torch = self.torch
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "synthetic-only"
            runtime = self.load_runtime(output)
            cfg = copy.deepcopy(runtime["WP3_CONFIG"])
            cfg.update(task_order=["a", "b"], task_classes={"a": 2, "b": 3}, batch_size=4)
            cfg["replay"]["buffer_total_size"] = 6
            bundles = {}
            for i, task in enumerate(cfg["task_order"]):
                classes = cfg["task_classes"][task]
                train = synthetic_split(8, classes, i)
                val = synthetic_split(5, classes, 10+i)
                test = synthetic_split(5, classes, 20+i)
                bundles[task] = {"train_dataset": train, "n_train": len(train),
                    "info": {"task": "multi-class"},
                    "train_loader": DataLoader(train, batch_size=4, shuffle=True, drop_last=True),
                    "val_loader": DataLoader(val, batch_size=4, shuffle=False, drop_last=False),
                    "test_loader": DataLoader(test, batch_size=4, shuffle=False, drop_last=False)}
            # Replace only dataset access; all training, evaluation and saving is real.
            runtime["get_cl_data"] = lambda task, *args: bundles[task]
            calls, replay_calls = [], []
            evaluate = runtime["evaluate_detailed"]
            def recorded_evaluate(model, loader, *args, **kwargs):
                calls.append((kwargs["eval_task"], loader, sum(len(x) for x, _ in loader)))
                return evaluate(model, loader, *args, **kwargs)
            runtime["evaluate_detailed"] = recorded_evaluate
            Buffer = runtime["ExemplarBuffer"]
            sample = Buffer.sample
            def recorded_sample(buffer, batch_size):
                batch = sample(buffer, batch_size)
                replay_calls.extend((task, len(x)) for task, x, _ in batch)
                return batch
            Buffer.sample = recorded_sample
            results = []
            runner = runtime["run_continual_experiment"]
            def capture(**kwargs):
                result = runner(verbose=False, **kwargs)
                results.append(result)
                return result
            plan = build_plan(cfg, [6], [42])
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    summaries = execute_plan(plan, output, capture)
                self.assertEqual(summaries[0]["status"], "completed")
                self.assertEqual(replay_calls, [("a", 4), ("a", 4)])
                r = results[0]
                self.assertEqual(r["R_matrix"].shape, (2, 2))
                self.assertTrue(np.isfinite(r["R_matrix"]).all())
                test_calls = [(task, n) for task, loader, n in calls
                              if loader is bundles[task]["test_loader"]]
                self.assertEqual(test_calls, [("a", 5), ("b", 5), ("a", 5), ("b", 5)])
                files = plan["runs"][0]["output_files"]
                matrix = runtime["pd"].read_csv(output / files[0], index_col=0).to_numpy()
                np.testing.assert_allclose(matrix, r["R_matrix"])
                metrics = json.loads((output / files[2]).read_text())
                self.assertAlmostEqual(metrics["final_average_accuracy"], float(matrix[-1].mean()), places=3)
                self.assertAlmostEqual(metrics["backward_transfer"], float(matrix[1, 0]-matrix[0, 0]), places=3)
                saved = json.loads((output / files[1]).read_text())
                self.assertEqual(saved["config"], cfg)
                self.assertTrue((output / files[3]).read_bytes().startswith(b"\x89PNG"))
                for entry in saved["run_log"]["per_task"]:
                    self.assertLessEqual(entry["memory"]["stored_samples"], 6)
                    self.assertGreater(entry["memory"]["buffer_tensor_bytes"], 0)
                for j, task in enumerate(cfg["task_order"]):
                    actual = evaluate(r["model"], bundles[task]["test_loader"], "multi-class",
                                      torch.nn.CrossEntropyLoss(), eval_task=task)
                    self.assertEqual(actual["accuracy"], matrix[-1, j])
            finally:
                runtime["plt"].close("all")
