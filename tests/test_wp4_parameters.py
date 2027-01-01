import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from wp4.parameters import parameter_report,validate_parameter_report
from wp4.telemetry import RunObservation,method_state_bytes,process_peak_rss


class Tensor:
    def __init__(self,n,requires_grad=True):self.n=n;self.requires_grad=requires_grad
    def numel(self):return self.n
    def element_size(self):return 4


class Module:
    def __init__(self,n):self.p=Tensor(n)
    def parameters(self):return iter([self.p])


def model():
    heads={"a":Module(6),"b":Module(9)};adapters={"a":Module(4),"b":Module(4)}
    params=[("backbone",Tensor(100)),*[('head.'+n,m.p) for n,m in heads.items()],*[('adapter.'+n,m.p) for n,m in adapters.items()]]
    return SimpleNamespace(heads=heads,adapters=adapters,named_parameters=lambda:iter(params),buffers=lambda:iter([Tensor(3)]))


class ParameterTests(unittest.TestCase):
    def test_allocated_and_seen_adapters_are_distinct(self):
        m=model();one=parameter_report(m,["a"]);two=parameter_report(m,["a","b"])
        self.assertEqual(one["total_parameters"],123)
        self.assertEqual(one["adapter_parameters_total"],8)
        self.assertEqual(one["seen_task_adapter_parameters"],4)
        self.assertEqual(two["seen_task_adapter_parameters"],8)
        self.assertEqual(one["parameter_growth_percent"],8)
        self.assertEqual(one["parameter_tensor_bytes"],492)
        validate_parameter_report(one,["a","b"])

    def test_bad_parameter_partition_and_ratio_are_rejected(self):
        r=parameter_report(model())
        for key,value in [("total_parameters",124),("parameter_growth_percent",9),("trainable_parameters",999),("parameter_tensor_bytes",True)]:
            bad=copy.deepcopy(r);bad[key]=value
            with self.assertRaises(ValueError):validate_parameter_report(bad,["a","b"])

    def test_cpu_telemetry_does_not_invent_cuda_values(self):
        t=Mock()
        with patch("wp4.telemetry.time.perf_counter",side_effect=[1,3]),patch("wp4.telemetry.process_peak_rss",return_value=None):
            observer=RunObservation(t,"cpu");observer.start();report=observer.finish()
        self.assertEqual(report["measured_run_wall_seconds"],2)
        self.assertIsNone(report["cuda_peak_allocated_bytes"]);self.assertIsNone(report["process_lifetime_peak_rss_bytes"])
        t.cuda.synchronize.assert_not_called()

    def test_cuda_telemetry_resets_then_observes_without_training(self):
        t=Mock();t.cuda.max_memory_allocated.return_value=100;t.cuda.max_memory_reserved.return_value=200
        with patch("wp4.telemetry.process_peak_rss",return_value=300):
            observer=RunObservation(t,"cuda");observer.start();r=observer.finish()
        self.assertEqual(t.cuda.synchronize.call_count,2);t.cuda.reset_peak_memory_stats.assert_called_once()
        self.assertEqual(r["cuda_peak_reserved_bytes"],200)

    def test_ewc_persistent_state_bytes_are_counted(self):
        self.assertEqual(method_state_bytes(SimpleNamespace(fisher={"x":Tensor(10)},star={"x":Tensor(10)})),80)
        self.assertEqual(method_state_bytes(None),0)

    def test_unknown_os_returns_unknown_rss(self):
        with patch("wp4.telemetry.platform.system",return_value="unknown"):
            self.assertIsNone(process_peak_rss())
