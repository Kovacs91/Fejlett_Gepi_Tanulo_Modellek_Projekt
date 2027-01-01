import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
from wp4.cuda import prepare_environment, configure_backend, hardware_info
from wp4.train import run_final


def fake_torch(available=True, arches=None, version="12.8"):
    t = Mock()
    t.__version__ = "2.9.1+cu128"
    t.version.cuda = version
    t.cuda.is_available.return_value = available
    t.cuda.get_device_properties.return_value = SimpleNamespace(name="synthetic RTX 5070", total_memory=12*1024**3)
    t.cuda.get_device_capability.return_value = (12, 0)
    t.cuda.get_arch_list.return_value = ["sm_120"] if arches is None else arches
    t.backends.cudnn.version.return_value = 91002
    t.are_deterministic_algorithms_enabled.return_value = True
    return t


class CudaTests(unittest.TestCase):
    def test_environment_is_prepared_before_cuda_initialization(self):
        env={}; self.assertEqual(prepare_environment(env,False),":4096:8")
        self.assertEqual(env,{"CUBLAS_WORKSPACE_CONFIG":":4096:8"})

    def test_existing_valid_setting_is_preserved(self):
        env={"CUBLAS_WORKSPACE_CONFIG":":16:8"}
        self.assertEqual(prepare_environment(env,True),":16:8")

    def test_late_initialization_requires_restart(self):
        env={}
        with self.assertRaisesRegex(RuntimeError,"restart"): prepare_environment(env,True)
        self.assertEqual(env,{})

    def test_invalid_setting_is_not_overwritten(self):
        env={"CUBLAS_WORKSPACE_CONFIG":"invalid"}
        with self.assertRaisesRegex(RuntimeError,"CUBLAS"): prepare_environment(env,False)
        self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"],"invalid")

    def test_backend_disables_tf32_and_benchmark(self):
        t=fake_torch();configure_backend(t)
        t.use_deterministic_algorithms.assert_called_once_with(True)
        t.set_float32_matmul_precision.assert_called_once_with("highest")
        self.assertFalse(t.backends.cudnn.benchmark)
        self.assertFalse(t.backends.cudnn.allow_tf32)
        self.assertFalse(t.backends.cuda.matmul.allow_tf32)
        self.assertTrue(t.backends.cudnn.deterministic)

    def test_hardware_diagnostics_use_actual_backend_values(self):
        t=fake_torch();configure_backend(t)
        info=hardware_info(t)
        self.assertEqual(info["compute_capability"],[12,0])
        self.assertEqual(info["cuda_build"],"12.8")
        self.assertEqual(info["vram_bytes"],12*1024**3)

    def test_unavailable_cuda_fails_without_cpu_fallback(self):
        with self.assertRaisesRegex(RuntimeError,"CUDA is unavailable"): hardware_info(fake_torch(False))

    def test_blackwell_rejects_old_build_or_missing_architecture(self):
        for t in (fake_torch(version="12.6"),fake_torch(arches=["sm_90"])):
            with self.assertRaisesRegex(RuntimeError,"Blackwell"):hardware_info(t)

    def test_runner_prepares_environment_before_runtime_import(self):
        with tempfile.TemporaryDirectory() as temp:
            calls=[]
            with patch("wp4.train.prepare_environment",side_effect=lambda:calls.append("environment")), \
                 patch("wp4.train.load_runtime",side_effect=lambda p:(_ for _ in ()).throw(RuntimeError("stop before loading"))):
                with self.assertRaisesRegex(RuntimeError,"stop before"):run_final(__import__("wp4.train",fromlist=["final_plan"]).final_plan(Path(__file__).resolve().parents[1]),Path(temp)/"new",Path(temp)/"data",device="cuda")
            self.assertEqual(calls,["environment"])
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_cuda_cli_diagnostic_does_not_enter_training_path(self):
        from wp4.train import main
        with patch("wp4.train.cuda_preflight",return_value={"gpu":"synthetic"}) as check, \
             patch("wp4.train.run_final") as train,patch("wp4.train.final_plan") as plan,patch("builtins.print"):
            main(["--check-cuda"])
        check.assert_called_once();train.assert_not_called();plan.assert_not_called()
