"""Actual WP5 orchestration, untrained tiny models, stubbed data/training; no optimizer/backward."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from wp5.train import run_final
from wp5.verification import verify_directory
from wp5.final_analysis import analyze_final,export_final
from wp5_final_fixtures import plan_fixture,make_similarity,tiny_model,write_run


class FinalRuntimeTests(unittest.TestCase):
    def test_sixty_run_orchestration_and_final_analysis_without_training(self):
        import torch
        import numpy as np
        plan=plan_fixture();calls=[];seeds=[];runtimes=[];current={}
        old_threads=torch.get_num_threads();old_determinism=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);similarity=make_similarity(root/"data",root/"similarity",plan);output=root/"run"
                before={p.name:p.read_bytes() for p in (root/"similarity").iterdir()}
                def factory(*args,**kwargs):
                    runtime={"torch":torch,"plt":Mock(),"_WP3_DATA_CACHE":{},
                        "EWC":lambda *a,**kw:SimpleNamespace(fisher={"x":torch.zeros(9)},star={"x":torch.zeros(9)}),
                        "set_seed":lambda seed:(seeds.append(seed),torch.manual_seed(seed)),
                        "get_cl_data":lambda task,*args:{"test_loader":task,"info":{"task":"multi-class"}},
                        "get_criterion":lambda task:None}
                    def evaluate(model,loader,task_type,criterion,eval_task):
                        return {"accuracy":current["matrix"][-1][current["tasks"].index(eval_task)]}
                    runtime["evaluate_detailed"]=evaluate
                    def stub(**kwargs):
                        run=next(r for r in plan["runs"] if r["experiment_name"]==kwargs["experiment_name"])
                        calls.append(run["experiment_name"]);self.assertIsNone(kwargs["b_single_dict"])
                        model=tiny_model(torch,kwargs["method"],kwargs["cfg"]["task_classes"])
                        if kwargs["method"]=="ewc":runtime["EWC"]()
                        matrix,log=write_run(output,run,model,torch)
                        current.update(matrix=matrix,tasks=kwargs["task_order"])
                        return {"model":model,"R_matrix":np.asarray(matrix),"run_log":log}
                    runtime["run_continual_experiment"]=stub;runtimes.append(runtime)
                    return runtime
                data={"datasets":{t:{"sha256":r["sha256"]} for t,r in similarity["datasets"].items()}}
                with patch("wp5.train.load_runtime",side_effect=factory) as loader,patch("wp5.train.bind_data_root"), \
                     patch("wp5.train.audit_data",return_value=data),patch("torch.optim.Adam") as optimizer, \
                     patch("torch.Tensor.backward") as backward,patch.dict(os.environ,{"MPLCONFIGDIR":str(root/"plot_cache")}), \
                     contextlib.redirect_stdout(io.StringIO()):
                    statuses=run_final(plan,output,root/"data",root/"similarity",threads=1)
                optimizer.assert_not_called();backward.assert_not_called()
                self.assertEqual(len(statuses),60);self.assertEqual(loader.call_count,60)
                self.assertEqual(seeds,[r["seed"] for r in plan["runs"]]);self.assertEqual(len({id(r) for r in runtimes}),60)
                self.assertEqual(len(list(output.glob("*_final.pt"))),60)
                self.assertEqual(len(list(output.glob("run*_status.json"))),60)
                self.assertFalse(list(output.glob("*_failure.json")))
                self.assertEqual(before,{p.name:p.read_bytes() for p in (root/"similarity").iterdir()})
                for path in output.rglob("*.json"):self.assertNotIn(b"\r\n",path.read_bytes())
                for path in output.glob("*_R_matrix.csv"):self.assertNotIn(b"\r\n",path.read_bytes())
                report=analyze_final(output,require_checkpoints=True)
                self.assertTrue(report["checkpoint_archive_complete"])
                self.assertEqual(len(report["order_summary"]),20);self.assertEqual(len(report["step_interference_rows"]),180)
                self.assertEqual(report["step_interference_rows"][0]["accuracy_drop_at_step"],10)
                self.assertEqual({r["n"] for r in report["order_summary"]},{3})
                self.assertEqual({r["final_average_accuracy_mean"] for r in report["order_summary"]},{75})
                self.assertTrue((output/"analysis/final_similarity_outcomes.png").is_file())
                with self.assertRaises(FileExistsError):export_final(output,output/"analysis")
                # Negative checks on synthetic files only.
                first=plan["runs"][0];stem=first["experiment_name"]+"_seed42"
                path=output/(stem+"_reevaluation.json");original=path.read_bytes();bad=json.loads(original)
                bad["final_test_accuracy"][first["config"]["task_order"][0]]=float("nan")
                path.write_text(json.dumps(bad),encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"finite"):verify_directory(output)
                path.write_bytes(original)
                checkpoint=output/(stem+"_final.pt");checkpoint.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError,"checkpoint hash"):verify_directory(output)
                checkpoint.unlink()
                with self.assertRaisesRegex(ValueError,"checkpoint missing"):verify_directory(output,require_checkpoints=True)
                self.assertFalse(verify_directory(output)["checkpoint_archive_complete"])
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_determinism)

    def test_runtime_failure_records_only_first_run_and_stops(self):
        import torch
        plan=plan_fixture();old_threads=torch.get_num_threads();old_determinism=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);m=make_similarity(root/"data",root/"similarity",plan)
                runner=Mock(side_effect=RuntimeError("synthetic trainer failure"))
                runtime={"torch":torch,"plt":Mock(),"set_seed":Mock(),"EWC":Mock(),"run_continual_experiment":runner}
                data={"datasets":{t:{"sha256":r["sha256"]} for t,r in m["datasets"].items()}}
                with patch("wp5.train.load_runtime",return_value=runtime),patch("wp5.train.bind_data_root"), \
                     patch("wp5.train.audit_data",return_value=data),contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError,"synthetic trainer failure"):
                        run_final(plan,root/"failed",root/"data",root/"similarity",threads=1)
                runner.assert_called_once();self.assertTrue((root/"failed/run001_failure.json").is_file())
                self.assertFalse(list((root/"failed").glob("*_status.json")))
                self.assertFalse((root/"failed/run002_failure.json").exists())
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_determinism)

    def test_existing_output_is_never_overwritten_or_admitted(self):
        plan=plan_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_similarity(root/"data",root/"similarity",plan)
            output=root/"existing";output.mkdir();path=output/"keep";path.write_bytes(b"immutable")
            with patch("wp5.train.load_runtime") as runtime,self.assertRaises(FileExistsError):
                run_final(plan,output,root/"data",root/"similarity")
            runtime.assert_not_called();self.assertEqual(path.read_bytes(),b"immutable")
