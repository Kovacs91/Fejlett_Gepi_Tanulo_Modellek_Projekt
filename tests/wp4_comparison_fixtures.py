"""Explicit synthetic, untrained artifacts for WP4 orchestration tests."""
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from wp4.__main__ import notebook_config
from wp4.comparison_plan import build_comparison_plan
from wp4.data import file_hash
from wp4.parameters import parameter_report

ROOT=Path(__file__).resolve().parents[1]


class Tensor:
    def __init__(self,n,grad=True):self.n=n;self.requires_grad=grad
    def numel(self):return self.n
    def element_size(self):return 4


class Module:
    def __init__(self,n):self.p=Tensor(n)
    def parameters(self):return iter([self.p])


def fake_model(method,phase=2):
    heads={"a":Module(6),"b":Module(9)};adapters={"a":Module(4),"b":Module(4)} if method=="adapter" else {}
    backbone=Tensor(100,not(method in ("adapter","freeze") and phase==2))
    params=[("backbone",backbone),*[("head."+t,m.p) for t,m in heads.items()],*[("adapter."+t,m.p) for t,m in adapters.items()]]
    return SimpleNamespace(heads=heads,adapters=adapters,named_parameters=lambda:iter(params),buffers=lambda:iter([Tensor(3)]))


def plan_fixture():
    cfg=notebook_config(ROOT/"main.ipynb");cfg.update(json.loads((ROOT/"configs/wp4_final_protocol.json").read_text()))
    cfg.update(task_order=["a","b"],task_classes={"a":2,"b":3})
    return build_comparison_plan(cfg,[200,1000,2000],[42,43,44])


def write_run(directory,run,index,status=True,resources=True):
    tasks=run["config"]["task_order"];method=run["method"];files=run["output_files"]
    shift={"sequential":0,"ewc":2,"freeze":1,"adapter":3,"replay_b200":1,"replay_b1000":3,"replay_b2000":2}[run["variant"]]+{42:-1,43:0,44:1}[run["seed"]]
    matrix=[[80,40],[70+shift,90+shift]]
    with (directory/files[0]).open("w",newline="") as f:csv.writer(f).writerows([["",*tasks],["after_a",*matrix[0]],["after_b",*matrix[1]]])
    entries=[]
    for step,task in enumerate(tasks,1):
        params=parameter_report(fake_model(method,step),tasks[:step])
        entry={"task":task,"step":step,"train_seconds":1,"total_parameters":params["total_parameters"],"trainable_parameters":params["trainable_parameters"],
               "parameter_accounting":params,"early_stopping":{"restored_best_state":True,"best_epoch":1,"epochs_run":1}}
        if method=="replay":
            counts={t:run["buffer_total_size"]//step for t in tasks[:step]};stored=sum(counts.values())
            entry["memory"]={"stored_per_task":counts,"stored_samples":stored,"buffer_total_capacity":run["buffer_total_size"],
                "sample_indices_per_task":{t:list(range(n)) for t,n in counts.items()},"image_tensor_bytes":12*stored,"label_tensor_bytes":8*stored,"buffer_tensor_bytes":20*stored}
        if method in ("adapter","freeze"):
            entry.update(backbone_parameters=params["backbone_parameters"],adapter_parameters_total=params["adapter_parameters_total"],
                         adapter_parameters_per_task=params["adapter_parameters_total"]//len(tasks),parameter_growth_percent=round(params["parameter_growth_percent"],4))
        entries.append(entry)
    log={"total_seconds":index+1,"per_task":entries}
    (directory/files[1]).write_text(json.dumps({"method":method,"seed":run["seed"],"task_order":tasks,"config":run["config"],"run_log":log}))
    (directory/files[2]).write_text(json.dumps({"seed":run["seed"],"task_order":tasks,"final_average_accuracy":80+shift,"backward_transfer":-10+shift,"average_forgetting":10-shift}))
    (directory/files[3]).write_bytes(b"\x89PNG\r\n\x1a\nsynthetic signature only")
    params=entries[-1]["parameter_accounting"];buffer=entries[-1].get("memory",{}).get("buffer_tensor_bytes",0);state=800 if method=="ewc" else 0
    if resources:
        (directory/(run["experiment_name"]+f"_seed{run['seed']}_resources.json")).write_text(json.dumps({"schema_version":1,"method":method,"variant":run["variant"],"seed":run["seed"],"device":"cpu",
          "parameters":params,"replay_buffer_tensor_bytes":buffer,"method_state_tensor_bytes":state,
          "persistent_tensor_bytes":params["parameter_tensor_bytes"]+params["model_buffer_tensor_bytes"]+buffer+state,
          "observation":{"measured_run_wall_seconds":index+1,"cuda_peak_allocated_bytes":None,"cuda_peak_reserved_bytes":None,"process_lifetime_peak_rss_bytes":None},
          "environment_sha256":file_hash(directory/"environment.json"),"data_manifest_sha256":file_hash(directory/"data_manifest.json")}))
    if status:(directory/f"run{index:03d}_status.json").write_text(json.dumps({"status":"completed","experiment_name":run["experiment_name"]}))
    return matrix,log


def write_suite(directory):
    plan=plan_fixture();(directory/"plan.json").write_text(json.dumps(plan))
    (directory/"environment.json").write_text(json.dumps({"device":"cpu","synthetic_untrained":True}))
    (directory/"data_manifest.json").write_text(json.dumps({"synthetic_no_real_data":True}))
    for index,run in enumerate(plan["runs"],1):write_run(directory,run,index)
    return plan
