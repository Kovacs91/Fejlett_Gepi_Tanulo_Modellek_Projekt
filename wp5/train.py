"""Explicit WP5 training on the target machine; loading this module never trains."""
import argparse
import copy
import math
import sys
import contextlib
import gc
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
from wp4.cuda import prepare_environment, configure_backend, hardware_info
from wp4.data import audit_data, bind_data_root, file_hash
from wp4.parameters import parameter_report
from wp4.runtime import load_runtime
from wp4.telemetry import RunObservation, method_state_bytes
from wp4.train import Tee
from wp4.verification import verify_run
from .artifacts import write_json, normalize_new_run_text
from .plan import final_plan, validate_plan
from .similarity import validate_similarity, measure
from .verification import verify_directory


def run_final(plan, output, data_root, similarity_dir, device="cpu", threads=6, download=False, only_index=None):
    validate_plan(plan)
    if only_index is not None and (type(only_index) is not int or not 1 <= only_index <= len(plan["runs"])):
        raise ValueError("only_index must identify one admitted run")
    similarity_dir=Path(similarity_dir).resolve(); similarity=validate_similarity(similarity_dir,plan)
    output=Path(output).resolve(); data_root=Path(data_root).resolve()
    if output.exists(): raise FileExistsError("new WP5 output directory required")
    if device not in ("cpu","cuda") or type(threads) is not int or threads < 1:
        raise ValueError("WP5 device must be cpu/cuda and threads positive")
    if device == "cuda": prepare_environment()
    # Runtime import/device checks precede creation of any run state.
    runtime=load_runtime(output,all_methods=True);torch=runtime["torch"]
    if device == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    if device == "cuda": configure_backend(torch)
    project=Path(__file__).resolve().parents[1]
    sources=[project/"main.ipynb",project/"wp5_teljes_cuda.ipynb",project/"wp5_task_similarity.ipynb",
             project/"configs/wp4_final_protocol.json",project/"configs/wp5_protocol.json",
             *sorted((project/"wp4").glob("*.py")),*sorted((project/"wp5").glob("*.py")),
             project/"requirements-cuda.txt",project/"requirements-wp4.lock.txt"]
    environment={"schema_version":1,"python":platform.python_version(),"platform":platform.platform(),
        "machine":platform.machine(),"device":device,"torch":torch.__version__,
        "cuda":hardware_info(torch) if device == "cuda" else None,
        "torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
        "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
        "packages":{n:version(n) for n in ("torch","torchvision","numpy","medmnist","scipy","pandas",
                                          "scikit-learn","matplotlib","seaborn","Pillow")},
        "git_head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=project,text=True).strip(),
        "git_dirty":bool(subprocess.check_output(["git","status","--porcelain"],cwd=project,text=True)),
        "source_sha256":{p.relative_to(project).as_posix():file_hash(p) for p in sources},
        "similarity_manifest_sha256":file_hash(similarity_dir/"similarity_manifest.json")}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"plan.json",plan);write_json(output/"environment.json",environment)
    snapshot=output/"similarity";snapshot.mkdir()
    shutil.copyfile(similarity_dir/"similarity_manifest.json",snapshot/"similarity_manifest.json")
    for record in similarity["distance_files"].values():shutil.copyfile(similarity_dir/record["file"],snapshot/record["file"])
    # Snapshot itself must pass the same checks, including hashes.
    validate_similarity(snapshot,plan)
    statuses=[];clock=time.perf_counter();initialized=False
    with (output/"training.log").open("x",encoding="utf-8",newline="\n") as stream:
        for index,run in enumerate(plan["runs"],1):
            if only_index is not None and index != only_index: continue
            try:
                with contextlib.redirect_stdout(Tee(sys.stdout,stream)):
                    if index > 1: runtime=load_runtime(output,all_methods=True)
                    runtime["device"]=torch.device(device)
                    # Fresh namespace/cache plus a reset for each method/order/seed, not once per order grid.
                    runtime["set_seed"](run["seed"])
                    bind_data_root(runtime,data_root,download=download)
                    if not initialized:
                        data=audit_data(runtime,plan["base_config"]["task_order"],data_root,run["config"]["batch_size"])
                        if any(data["datasets"][t]["sha256"] != similarity["datasets"][t]["sha256"] for t in similarity["tasks"]):
                            raise ValueError("similarity/train data hashes differ")
                        write_json(output/"data_manifest.json",data);initialized=True
                    holder={"instance":None};original=runtime["EWC"]
                    def capture(*args,_factory=original,_holder=holder,**kwargs):
                        _holder["instance"]=_factory(*args,**kwargs);return _holder["instance"]
                    runtime["EWC"]=capture
                    gc.collect()
                    if device == "cuda":torch.cuda.empty_cache()
                    print("START",index,"/",len(plan["runs"]),run["order_name"],run["method"],run["seed"],flush=True)
                    observer=RunObservation(torch,device);observer.start()
                    result=runtime["run_continual_experiment"](method=run["method"],task_order=list(run["config"]["task_order"]),
                        seed=run["seed"],cfg=copy.deepcopy(run["config"]),b_single_dict=None,
                        experiment_name=run["experiment_name"])
                    observation=observer.finish();normalize_new_run_text(output,run)
                    stem=run["experiment_name"]+f"_seed{run['seed']}";model=result["model"]
                    params=parameter_report(model,run["config"]["task_order"])
                    buffer=result["run_log"]["per_task"][-1]["memory"]["buffer_tensor_bytes"] if run["method"]=="replay" else 0
                    state=method_state_bytes(holder["instance"])
                    write_json(output/(stem+"_resources.json"),{"schema_version":1,"method":run["method"],"variant":run["variant"],
                        "seed":run["seed"],"device":device,"parameters":params,"observation":observation,
                        "replay_buffer_tensor_bytes":buffer,"method_state_tensor_bytes":state,
                        "persistent_tensor_bytes":params["parameter_tensor_bytes"]+params["model_buffer_tensor_bytes"]+buffer+state,
                        "environment_sha256":file_hash(output/"environment.json"),"data_manifest_sha256":file_hash(output/"data_manifest.json")})
                    verify_run(output,run,require_status=False)
                    accuracies={}
                    with torch.no_grad():
                        for j,task in enumerate(run["config"]["task_order"]):
                            bundle=runtime["get_cl_data"](task,run["config"]["batch_size"],False)
                            task_type=bundle["info"]["task"]
                            accuracy=runtime["evaluate_detailed"](model,bundle["test_loader"],task_type,
                                runtime["get_criterion"](task_type),eval_task=task)["accuracy"]
                            if not math.isfinite(accuracy) or abs(accuracy-result["R_matrix"][-1,j])>.0002:
                                raise ValueError("final model re-evaluation differs: "+task)
                            accuracies[task]=accuracy
                    checkpoint=output/(stem+"_final.pt")
                    with checkpoint.open("xb") as file:torch.save({"model_state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        "config_sha256":run["config_sha256"],"task_order":run["config"]["task_order"]},file)
                    write_json(output/(stem+"_reevaluation.json"),{"final_test_accuracy":accuracies,"checkpoint_sha256":file_hash(checkpoint),
                        "note":"Full test splits, verification only; no model selection."})
                    status={"schema_version":1,"status":"completed","experiment_name":run["experiment_name"],
                        "seed":run["seed"],"method":run["method"],"order_name":run["order_name"]}
                    write_json(output/f"run{index:03d}_status.json",status);statuses.append(status)
                    runtime["plt"].close("all");del result,model
            except (Exception,KeyboardInterrupt,SystemExit) as error:
                write_json(output/f"run{index:03d}_failure.json",{"status":"failed","experiment_name":run["experiment_name"],
                    "order_name":run["order_name"],"method":run["method"],"seed":run["seed"],"error_type":type(error).__name__,"error":str(error)})
                raise
            finally:runtime["plt"].close("all")
    if only_index is not None: return statuses  # Not a completed research grid.
    verification=verify_directory(output,require_checkpoints=True)
    verification["wall_seconds_training_and_verification"]=time.perf_counter()-clock
    write_json(output/"verification.json",verification)
    from .final_analysis import export_final
    export_final(output,output/"analysis",plots=True)
    return statuses


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true");parser.add_argument("--measure-similarity",action="store_true")
    parser.add_argument("--output-dir",type=Path);parser.add_argument("--similarity-dir",type=Path)
    parser.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parents[1]/"data/medmnist")
    parser.add_argument("--weights-path",type=Path);parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args(argv);plan=final_plan()
    if args.train and args.measure_similarity:parser.error("choose one action")
    if args.train or args.measure_similarity:
        if not args.output_dir:parser.error("--output-dir required")
        if args.train:
            if not args.similarity_dir:parser.error("--similarity-dir required")
            result=run_final(plan,args.output_dir,args.data_root,args.similarity_dir,args.device,args.threads)
        else:
            spec=plan["study"]["similarity"]
            result=measure(plan["base_config"]["task_order"],args.data_root,args.output_dir,
                spec["samples_per_task"],spec["seed"],args.weights_path,args.device,args.threads)
    else:result=plan
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__ == "__main__":main()
