"""Explicit final MedMNIST replay-budget training; default plan preview only."""
import argparse
import contextlib
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from .cuda import prepare_environment, configure_backend, hardware_info, preflight as cuda_preflight
from .__main__ import notebook_config
from .data import audit_data, bind_data_root, file_hash
from .replay_budget import execute_plan, load_plan
from .parameters import parameter_report
from .telemetry import RunObservation, method_state_bytes
from .replay_budget import validate_plan
from .runtime import load_runtime
from .verification import verify_directory, verify_run


def final_plan(root):
    cfg = notebook_config(root / "main.ipynb")
    cfg.update(json.loads((root / "configs/wp4_final_protocol.json").read_text()))
    return load_plan(cfg, root / "configs/wp4_replay_final.json")


def source_hashes(root, sources):
    """Portable manifest keys also match reference reports on Windows."""
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sources}


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def run_final(plan, output, data_root, device="cpu", threads=6, download=False, only_index=None):
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    if output.exists():
        raise FileExistsError("a new output directory is required: " + str(output))
    comparison = plan.get("family") == "wp4_method_comparison"
    if comparison:
        from .comparison_plan import validate_comparison_plan
        validate_comparison_plan(plan)
    else:
        validate_plan(plan)
    if only_index is not None and (type(only_index) is not int or not 1 <= only_index <= len(plan["runs"])):
        raise ValueError("only_index must identify one admitted run")
    if device == "cuda":
        prepare_environment()
    runtime = load_runtime(output, all_methods=True) if comparison else load_runtime(output)
    torch = runtime["torch"]
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be positive")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this process")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this process")
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError("unsupported device")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    cuda_info = None
    if device == "cuda":
        configure_backend(torch)
        cuda_info = hardware_info(torch)
    if download:
        data_root.mkdir(parents=True, exist_ok=True)
    runtime["device"] = torch.device(device)
    bind_data_root(runtime, data_root, download=download)
    root = Path(__file__).resolve().parents[1]
    sources = [root / "main.ipynb", root / "wp4_cuda.ipynb", root / "wp4_teljes_cuda.ipynb", root / "requirements-wp4.lock.txt",
               root / "requirements-wp4.txt", root / "requirements-cuda.txt", root / "requirements-notebook.txt", *sorted((root / "wp4").glob("*.py")),
               root / "configs/wp4_replay_final.json", root / "configs/wp4_final_protocol.json",
               root / "configs/wp4_comparison_final.json"]
    environment = {"schema_version": 1, "python": platform.python_version(), "platform": platform.platform(),
                   "machine": platform.machine(), "torch": torch.__version__, "device": device,
                   "cuda": cuda_info,
                   "packages": {name: version(name) for name in
                                ("torch", "torchvision", "medmnist", "numpy", "scipy", "pandas",
                                 "scikit-learn", "matplotlib", "seaborn", "Pillow")},
                   "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                   "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                   "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                   "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)),
                   "source_sha256": source_hashes(root, sources)}
    ewc_holder = {"instance": None}
    if comparison:
        original_ewc = runtime["EWC"]
        def capture_ewc(*args, **kwargs):
            instance = original_ewc(*args, **kwargs)
            ewc_holder["instance"] = instance
            return instance
        runtime["EWC"] = capture_ewc
    stream = None
    initialized = False
    clock = time.perf_counter()
    def run_admitted(**kwargs):
        nonlocal initialized, stream
        if stream is None:
            stream = (output / "training.log").open("x", encoding="utf-8")
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)):
            if not initialized:
                write_new(output / "environment.json", environment)
                write_new(output / "data_manifest.json", audit_data(runtime, kwargs["task_order"], data_root, kwargs["cfg"]["batch_size"]))
                initialized = True
            ewc_holder["instance"] = None
            gc.collect()
            if device == "mps": torch.mps.empty_cache()
            elif device == "cuda": torch.cuda.empty_cache()
            print("START", kwargs["experiment_name"], "seed", kwargs["seed"], flush=True)
            observer = RunObservation(torch, device)
            observer.start()
            result = runtime["run_continual_experiment"](**kwargs)
            observation = observer.finish()
            run = next(r for r in plan["runs"] if r["experiment_name"] == kwargs["experiment_name"] and r["seed"] == kwargs["seed"])
            stem = kwargs["experiment_name"] + "_seed" + str(kwargs["seed"])
            params = parameter_report(result["model"], kwargs["task_order"])
            buffer_bytes = result["run_log"]["per_task"][-1]["memory"]["buffer_tensor_bytes"] if kwargs["method"] == "replay" else 0
            state_bytes = method_state_bytes(ewc_holder["instance"])
            write_new(output / (stem + "_resources.json"),
                      {"schema_version":1,"method":kwargs["method"],"seed":kwargs["seed"],
                       "variant":run.get("variant", f"replay_b{run['buffer_total_size']}"),"device":device,
                       "parameters":params,"observation":observation,
                       "replay_buffer_tensor_bytes":buffer_bytes,"method_state_tensor_bytes":state_bytes,
                       "persistent_tensor_bytes":params["parameter_tensor_bytes"] + params["model_buffer_tensor_bytes"] + buffer_bytes + state_bytes,
                       "environment_sha256":file_hash(output / "environment.json"),
                       "data_manifest_sha256":file_hash(output / "data_manifest.json")})
            verify_run(output, run, require_status=False)
            model = result["model"]
            final_accuracies = {}
            with torch.no_grad():
                for j, task in enumerate(kwargs["task_order"]):
                    bundle = runtime["get_cl_data"](task, kwargs["cfg"]["batch_size"], False)
                    task_type = bundle["info"]["task"]
                    metric = runtime["evaluate_detailed"](model, bundle["test_loader"], task_type,
                                                         runtime["get_criterion"](task_type), eval_task=task)
                    if abs(metric["accuracy"] - result["R_matrix"][-1,j]) > 0.0002:
                        raise ValueError("final model re-evaluation differs: " + task)
                    final_accuracies[task] = metric["accuracy"]
            stem = kwargs["experiment_name"] + "_seed" + str(kwargs["seed"])
            checkpoint = output / (stem + "_final.pt")
            with checkpoint.open("xb") as file:
                torch.save({"model_state_dict": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                            "config_sha256": run["config_sha256"], "task_order": kwargs["task_order"]}, file)
            write_new(output / (stem + "_reevaluation.json"),
                      {"final_test_accuracy": final_accuracies, "checkpoint_sha256": file_hash(checkpoint),
                       "note": "Full test splits; verification only, no model selection."})
            runtime["plt"].close("all")
            print("VERIFIED", stem, flush=True)
            return result
    try:
        if comparison:
            from .comparison_plan import execute_comparison_plan
            summaries = execute_comparison_plan(plan, output, run_admitted, only_index=only_index)
        else:
            summaries = execute_plan(plan, output, run_admitted, only_index=only_index)
        if only_index is not None: return summaries  # Full-grid validation belongs to the collector.
        report = verify_directory(output)
        report["wall_seconds_including_data_and_verification"] = time.perf_counter() - clock
        write_new(output / "verification.json", report)
        if not comparison:
            write_new(output / "budget_summary.json", report["budget_summary"])
        else:
            from .comparison_resources import build_comparison_report
            write_new(output / "comparison_summary.json", build_comparison_report(report))
        return summaries
    finally:
        if stream: stream.close()
        runtime["plt"].close("all")


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", action="store_true", help="full 21-run WP4 suite; still preview unless --train")
    parser.add_argument("--check-cuda", action="store_true", help="GPU inference diagnostics only; no training or downloads")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=root / "data/medmnist")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    if sum((args.train,args.prepare_data,args.verify_only,args.check_cuda)) > 1:
        parser.error("choose a single action")
    if args.check_cuda:
        print(json.dumps(cuda_preflight(), indent=2))
        return
    if args.verify_only:
        if not args.output_dir: parser.error("--output-dir is required")
        print(json.dumps(verify_directory(args.output_dir), indent=2))
        return
    if args.comparison:
        from .comparison_plan import comparison_plan
        plan = comparison_plan(root)
    else:
        plan = final_plan(root)
    if not args.train and not args.prepare_data:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    if args.train and not args.output_dir: parser.error("--output-dir is required")
    with tempfile.TemporaryDirectory(prefix="wp4-plot-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        if args.prepare_data:
            args.data_root.mkdir(parents=True, exist_ok=True)
            runtime = load_runtime(args.data_root / "no-results")
            bind_data_root(runtime, args.data_root, download=True)
            data = audit_data(runtime, plan["runs"][0]["config"]["task_order"], args.data_root, 128)
            print(json.dumps(data, indent=2))
        else:
            print(json.dumps(run_final(plan,args.output_dir,args.data_root,args.device,args.threads,args.download), indent=2))


if __name__ == "__main__": main()
