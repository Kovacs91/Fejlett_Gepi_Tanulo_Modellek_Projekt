import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from wp123.references import build_plan, reference_plan, run_references, _fit
from wp123.reference_verification import verify_references
from wp5_final_fixtures import plan_fixture, tiny_model


class WP3UpgradeTests(unittest.TestCase):
    def test_final_plan_and_preview_do_not_import_torch_or_train(self):
        plan = reference_plan()
        self.assertEqual(len(plan["records"]), 27)
        self.assertEqual(sum(r["kind"] != "random_init" for r in plan["records"]), 18)
        self.assertEqual(plan["seeds"], [42,43,44])
        script = 'import sys; from wp123.references import reference_plan; assert len(reference_plan()["records"])==27; assert "torch" not in sys.modules'
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_plan_or_existing_output_never_imports_runtime(self):
        plan = reference_plan()
        with tempfile.TemporaryDirectory() as temp, patch("wp123.references.load_runtime") as loader:
            root=Path(temp)
            with self.assertRaises(FileExistsError): run_references(plan,root,root)
            plan["seeds"]=[42]
            with self.assertRaises(ValueError): run_references(plan,root/"new",root)
            loader.assert_not_called(); self.assertFalse((root/"new").exists())

    def test_validation_restore_and_full_reference_orchestration_without_training(self):
        import torch
        old_threads=torch.get_num_threads(); old_det=torch.are_deterministic_algorithms_enabled()
        p=plan_fixture();plan=build_plan(p["base_config"], p["study"]["seeds"])
        seeds=[];runtimes=[];splits=[]
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp); output=root/"refs"
                data={"datasets":{t:{"sha256":"a"*64,"split_counts":{"train":8,"val":4,"test":5}} for t in plan["config"]["task_order"]}}
                def factory(*args,**kwargs):
                    rt={"torch":torch,"plt":Mock(),"set_seed":lambda s:(seeds.append(s),torch.manual_seed(s)),
                        "get_cl_data":lambda t,*args:{"train_loader":[(None,None)],"val_loader":"val:"+t,"test_loader":"test:"+t,"info":{"task":"multi-class"}},
                        "get_criterion":lambda task:None}
                    rt["MultiHeadResNet18"]=lambda classes:tiny_model(torch,"sequential",classes)
                    rt["AdapterResNet18"]=lambda classes,use_adapters:tiny_model(torch,"adapter" if use_adapters else "freeze",classes)
                    def evaluate(model,loader,*args,eval_task):
                        split=loader.split(":")[0];splits.append((split,getattr(model,"epoch",0)))
                        epoch=getattr(model,"epoch",0)
                        return {"loss":{0:1.,1:1.,2:.5,3:.6,4:.7,5:.8}.get(epoch,.9),"accuracy":75.}
                    rt["evaluate_detailed"]=evaluate;runtimes.append(rt);return rt
                def epoch(rt,model,bundles,tasks,optimizer):
                    model.epoch=getattr(model,"epoch",0)+1
                    with torch.no_grad():model.backbone.weight.fill_(model.epoch)
                    return 1
                with patch("wp123.references.load_runtime",side_effect=factory),patch("wp123.references.bind_data_root") as bind, \
                     patch("wp123.references.audit_data",return_value=data),patch("wp123.references._train_epoch",side_effect=epoch), \
                     patch("torch.optim.Adam") as optimizer,patch("torch.Tensor.backward") as backward,contextlib.redirect_stdout(io.StringIO()):
                    report=run_references(plan,output,root/"data",threads=1)
                backward.assert_not_called();self.assertEqual(optimizer.call_count,12)
                self.assertEqual(len(report["records"]),21);self.assertEqual(len({id(rt) for rt in runtimes}),21)
                self.assertEqual(seeds,[r["seed"] for r in plan["records"]]);self.assertTrue(report["checkpoint_archive_complete"])
                self.assertTrue(all(call.kwargs["download"] is False for call in bind.call_args_list))
                for record in report["records"]:
                    if record["identity"]["kind"]=="random_init":
                        self.assertIsNone(record["early_stopping"]);self.assertEqual(record["history"],[])
                    else:
                        self.assertEqual(record["early_stopping"]["best_epoch"],2)
                        self.assertEqual(record["early_stopping"]["epochs_run"],5)
                        state=torch.load(output/(record["identity"]["name"]+".pt"),weights_only=True)["model_state_dict"]
                        self.assertTrue(torch.all(state["backbone.weight"]==2).item())
                # Tampering and missing archive checks on temporary artifacts only.
                trained=next(r for r in report["records"] if r["identity"]["kind"]=="single")
                path=output/(trained["identity"]["name"]+".json");original=path.read_bytes();bad=json.loads(original)
                bad["test_accuracy"][trained["identity"]["tasks"][0]]=float("nan");path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,"finite"):verify_references(output)
                path.write_bytes(original)
                checkpoint=output/(trained["identity"]["name"]+".pt");checkpoint.unlink()
                with self.assertRaisesRegex(ValueError,"checkpoint missing"):verify_references(output,True)
                self.assertFalse(verify_references(output)["checkpoint_archive_complete"])
                # _fit receives val loaders only; the final test is outside selection.
                self.assertTrue(all(e==5 or e==0 for split,e in splits if split=="test"))
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)

    def test_failure_stops_without_completed_record_or_later_training(self):
        import torch
        plan=reference_plan();old_threads=torch.get_num_threads();old_det=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);runtime={"torch":torch,"plt":Mock(),"set_seed":Mock(),"MultiHeadResNet18":Mock(side_effect=RuntimeError("synthetic model failure"))}
                with patch("wp123.references.load_runtime",return_value=runtime),patch("wp123.references.bind_data_root"), \
                     patch("wp123.references.audit_data",return_value={"datasets":{}}),patch("wp123.references._fit") as fit:
                    with self.assertRaisesRegex(RuntimeError,"synthetic model failure"):run_references(plan,root/"run",root,threads=1)
                fit.assert_not_called();self.assertEqual(len(list((root/"run").glob("*_failure.json"))),1)
                self.assertFalse((root/"run/verification.json").exists())
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)

    def test_joint_epoch_cycles_short_loader_and_sums_task_losses_without_torch_training(self):
        from wp123.references import _train_epoch
        calls=[]; gradients=[]
        class Scalar:
            def __init__(self,value):self.value=value
            def __add__(self,other):return Scalar(self.value+other.value)
            def backward(self):gradients.append(self.value)  # fake scalar, not torch.Tensor
        class Image:
            def __init__(self,value):self.value=value
            def to(self,device):return self
        model=Mock(side_effect=lambda image,task_name:(calls.append(task_name),Scalar(image.value))[1])
        torch=Mock();torch.zeros.side_effect=lambda *args,**kwargs:Scalar(0);torch.isfinite.return_value.item.return_value=True
        rt={"torch":torch,"device":"synthetic","prepare_labels":lambda y,t:y,"get_criterion":lambda t:lambda out,y:out}
        bundles={"a":{"train_loader":[(Image(1),None)]*3,"info":{"task":"multi-class"}},
                 "b":{"train_loader":[(Image(2),None)],"info":{"task":"multi-class"}}}
        optimizer=Mock();steps=_train_epoch(rt,model,bundles,["a","b"],optimizer)
        self.assertEqual(steps,3);self.assertEqual(calls,["a","b"]*3);self.assertEqual(gradients,[3,3,3])
        self.assertEqual(optimizer.step.call_count,3);self.assertEqual(optimizer.zero_grad.call_count,3)

    def test_fit_rejects_nonfinite_validation_without_test_access(self):
        import torch
        from wp123.references import _fit
        runtime={"torch":torch};model=tiny_model(torch,"sequential",{"a":2})
        with patch("torch.optim.Adam"),patch("wp123.references._train_epoch",return_value=1), \
             patch("wp123.references._evaluate",return_value={"loss":float("nan"),"accuracy":50}) as evaluate:
            with self.assertRaisesRegex(ValueError,"validation loss"):
                _fit(runtime,model,{"a":{}},["a"],reference_plan()["config"])
        self.assertEqual(evaluate.call_args.args[-1],"val")
