"""Exercise real orchestration with an untrained tiny model and stubbed runner/data."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from wp4.train import run_final
from wp4_comparison_fixtures import plan_fixture,write_run


class OrchestrationTests(unittest.TestCase):
    def test_full_suite_saves_resources_checkpoints_and_summary_without_training(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch unavailable; untrained checkpoint orchestration not tested")
        import torch
        import numpy as np
        plan=plan_fixture();calls=[];current={}
        class Tiny(torch.nn.Module):
            def __init__(self,method):
                super().__init__();self.backbone=torch.nn.Linear(10,10,bias=False)
                self.heads=torch.nn.ModuleDict({"a":torch.nn.Linear(3,2,bias=False),"b":torch.nn.Linear(3,3,bias=False)})
                if method=="adapter":self.adapters=torch.nn.ModuleDict({t:torch.nn.Linear(2,2,bias=False) for t in ["a","b"]})
                self.register_buffer("dummy_buffer",torch.zeros(3))
                if method in ("adapter","freeze"):
                    for p in self.backbone.parameters():p.requires_grad=False
        runtime={"torch":torch,"plt":Mock(),"EWC":lambda *a,**kw:SimpleNamespace(fisher={"x":torch.zeros(100)},star={"x":torch.zeros(100)}),
                 "get_cl_data":lambda task,*args:{"test_loader":task,"info":{"task":"multi-class"}},
                 "get_criterion":lambda task:None}
        def evaluate(model,loader,task_type,criterion,eval_task):
            return {"accuracy":current["matrix"][-1][["a","b"].index(eval_task)]}
        runtime["evaluate_detailed"]=evaluate
        previous_threads=torch.get_num_threads();previous_determinism=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);output=root/"suite"
                def stub_runner(**kwargs):
                    run=next(r for r in plan["runs"] if r["experiment_name"]==kwargs["experiment_name"] and r["seed"]==kwargs["seed"])
                    index=plan["runs"].index(run)+1
                    matrix,log=write_run(output,run,index,status=False,resources=False)
                    current["matrix"]=matrix;calls.append(kwargs["method"])
                    if kwargs["method"]=="ewc":runtime["EWC"]()
                    return {"model":Tiny(kwargs["method"]),"R_matrix":np.asarray(matrix),"run_log":log}
                runtime["run_continual_experiment"]=stub_runner
                with patch("wp4.train.load_runtime",return_value=runtime),patch("wp4.train.bind_data_root") as bind, \
                     patch("wp4.train.audit_data",return_value={"synthetic_no_data":True}),patch("builtins.print"):
                    statuses=run_final(plan,output,root/"data",device="cpu",threads=1,download=False)
                self.assertEqual(len(statuses),21);self.assertEqual(len(calls),21)
                self.assertFalse((root/"data").exists());self.assertEqual(bind.call_args.kwargs,{"download":False})
                report=json.loads((output/"comparison_summary.json").read_text())
                self.assertEqual(len(report["points"]),7);self.assertEqual(len(list(output.glob("*_final.pt"))),21)
                self.assertEqual(len(list(output.glob("*_resources.json"))),21)
                self.assertEqual({p["n"] for p in report["points"]},{3})
        finally:
            torch.set_num_threads(previous_threads);torch.use_deterministic_algorithms(previous_determinism)
