"""Synthetic WP5 study artifacts only; no optimizer, backward or dataset download."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from wp4.__main__ import notebook_config
from wp5.plan import build_plan
from wp5.similarity import measure

ROOT=Path(__file__).resolve().parents[1]
TASKS=["a","b","c"]


def plan_fixture():
    base=notebook_config(ROOT/"main.ipynb")
    base.update(task_order=list(TASKS),task_classes={"a":2,"b":3,"c":2},epochs_per_task=10,
                early_stopping={"enabled":True,"patience":3,"min_delta":0.0})
    study={"schema_version":1,"methods":["sequential","replay","ewc","freeze","adapter"],"seeds":[42,43,44],
           "orders":{"similar_first":["a","b","c"],"dissimilar_alternating":["a","c","b"],
                     "random_order_1":["b","a","c"],"random_order_2":["c","b","a"]},
           "buffer_total_size":6,"similarity":{"samples_per_task":2,"seed":42,"primary":"pixel_wasserstein"}}
    return build_plan(base,study)


def make_similarity(root, output, plan, weights_path=None):
    import numpy as np
    root.mkdir(exist_ok=True)
    class Dataset:
        def __init__(self,value):self.imgs=np.full((7,28,28),value,dtype=np.uint8)
        def __len__(self):return len(self.imgs)
    records={}
    for i,task in enumerate(TASKS):
        path=root/(task+".npz");path.write_bytes(("synthetic "+task).encode())
        md5=hashlib.md5(path.read_bytes()).hexdigest()
        records[task]={"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                       "md5":md5,"official_md5":md5,"official_train_samples":7,"split":"train","source_url":"synthetic"}
    def dataset(task, data_root):return Dataset(10+20*TASKS.index(task)),dict(records[task])
    with patch("wp5.similarity._dataset",side_effect=dataset):
        manifest=measure(TASKS,root,output,plan["study"]["similarity"]["samples_per_task"],42,weights_path=weights_path)
    return manifest


def tiny_model(torch, method, classes):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=torch.nn.Linear(3,3,bias=False)
            self.heads=torch.nn.ModuleDict({t:torch.nn.Linear(3,n,bias=False) for t,n in classes.items()})
            if method=="adapter":self.adapters=torch.nn.ModuleDict({t:torch.nn.Linear(3,3,bias=False) for t in classes})
            self.register_buffer("tiny_buffer",torch.zeros(3))
    return Tiny()


def write_run(output,run,model,torch):
    from wp4.parameters import parameter_report
    tasks=run["config"]["task_order"];matrix=[[80,20,20],[70,85,20],[60,75,90]];entries=[]
    for i,t in enumerate(tasks):
        if run["method"] in ("freeze","adapter") and i>=1:
            for p in model.backbone.parameters():p.requires_grad=False
        params=parameter_report(model,tasks[:i+1])
        entry={"task":t,"train_seconds":1.0,"total_parameters":params["total_parameters"],
               "trainable_parameters":params["trainable_parameters"],"parameter_accounting":params,
               "early_stopping":{"restored_best_state":True,"best_epoch":1,"epochs_run":4}}
        if run["method"]=="replay":
            cap=run["buffer_total_size"];counts={k:cap//(i+1) for k in tasks[:i+1]};n=sum(counts.values())
            entry["memory"]={"stored_per_task":counts,"stored_samples":n,"buffer_total_capacity":cap,
                "sample_indices_per_task":{k:list(range(v)) for k,v in counts.items()},
                "image_tensor_bytes":24*n,"label_tensor_bytes":8*n,"buffer_tensor_bytes":32*n}
        if run["method"] in ("freeze","adapter"):
            entry.update(backbone_parameters=params["backbone_parameters"],adapter_parameters_total=params["adapter_parameters_total"],
                         parameter_growth_percent=params["parameter_growth_percent"])
        entries.append(entry)
    log={"per_task":entries,"total_seconds":3.0}
    with (output/run["output_files"][0]).open("w",encoding="utf-8",newline="") as stream:
        csv.writer(stream).writerows([["",*tasks],*[["after_"+t,*row] for t,row in zip(tasks,matrix)]])
    saved={"method":run["method"],"seed":run["seed"],"task_order":tasks,"config":run["config"],"run_log":log}
    # Deliberately emulate Windows CRLF output, including Hungarian config strings.
    text=json.dumps(saved,ensure_ascii=False,indent=2).replace("\n","\r\n")
    (output/run["output_files"][1]).write_bytes(text.encode("utf-8"))
    metrics={"seed":run["seed"],"task_order":tasks,"final_average_accuracy":75,"average_forgetting":15,"backward_transfer":-15}
    (output/run["output_files"][2]).write_text(json.dumps(metrics),encoding="utf-8")
    (output/run["output_files"][3]).write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
    return matrix,log
