"""Explicit final single/joint/random-init references. Default CLI is plan only."""
import argparse
import copy
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
from wp4.cuda import prepare_environment, configure_backend, hardware_info
from wp4.data import audit_data, bind_data_root, file_hash
from wp4.early_stopping import ValidationEarlyStopper
from wp4.parameters import parameter_report
from wp4.replay_budget import config_digest
from wp4.runtime import load_runtime
from wp4.telemetry import RunObservation
from wp5.artifacts import write_json
from wp5.plan import final_plan
from .metrics import accuracy

FAMILIES = ("multihead", "freeze", "adapter")
METHOD_FAMILY = {"sequential": "multihead", "replay": "multihead", "ewc": "multihead", "freeze": "freeze", "adapter": "adapter"}


def build_plan(base, seeds):
    # Reuse final max10/patience3/seeds validation, without similarity or new orders.
    from wp4.replay_budget import build_plan as check
    check(base, [base["replay"]["buffer_total_size"]], seeds, scope="final research measurement")
    cfg = copy.deepcopy(base); cfg.pop("seed", None)
    tasks = cfg["task_order"]
    if set(tasks) != set(cfg["task_classes"]) or len(set(tasks)) != len(tasks):
        raise ValueError("canonical task classes/order must match")
    records = []
    for seed in seeds:
        for family in FAMILIES:
            records.append({"kind": "random_init", "model_family": family, "seed": seed, "tasks": list(tasks)})
        for task in tasks:
            records.append({"kind": "single", "model_family": "multihead", "seed": seed, "tasks": [task]})
        records.append({"kind": "joint", "model_family": "multihead", "seed": seed, "tasks": list(tasks)})
    for i, record in enumerate(records, 1): record["name"] = f"reference{i:03d}_{record['kind']}_seed{record['seed']}"
    return {"schema_version": 1, "family": "wp123_final_references", "config": cfg,
            "config_sha256": config_digest(cfg), "seeds": list(seeds), "records": records,
            "joint_protocol": "sum of task mean losses per optimizer step; cyclic loaders; longest train loader rounds/epoch; task-mean validation loss",
            "limitations": ["Single and joint use canonical multihead ResNet18, weights=None.",
                            "Single is a bounded-training reference, not a guaranteed optimum.",
                            "Joint sees all data; it is an upper reference, not a fair CL baseline or guaranteed higher accuracy.",
                            "Max10 epochs and patience3 also apply to joint; an epoch has a different compute budget from CL.",
                            "Random references match each method's constructor; future heads are untrained."]}


def reference_plan():
    p = final_plan()
    return build_plan(p["base_config"], p["study"]["seeds"])


def validate_plan(plan):
    if plan != build_plan(plan["config"], plan["seeds"]): raise ValueError("reference plan was altered")


def _new_model(runtime, family, classes):
    if family == "multihead": return runtime["MultiHeadResNet18"](classes).to(runtime["device"])
    return runtime["AdapterResNet18"](classes, use_adapters=family == "adapter").to(runtime["device"])


def _evaluate(runtime, model, bundle, task, split):
    return runtime["evaluate_detailed"](model, bundle[split+"_loader"], bundle["info"]["task"],
                                       runtime["get_criterion"](bundle["info"]["task"]), eval_task=task)


def _train_epoch(runtime, model, bundles, tasks, optimizer):
    """Single-task or existing joint round-robin loss, no CL regularization/replay."""
    torch = runtime["torch"]; model.train()
    loaders = {t: bundles[t]["train_loader"] for t in tasks}
    iterators = {t: iter(loader) for t, loader in loaders.items()}
    steps = max(len(loader) for loader in loaders.values())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=runtime["device"])
        for task in tasks:
            try: images, labels = next(iterators[task])
            except StopIteration:
                iterators[task] = iter(loaders[task]); images, labels = next(iterators[task])
            task_type = bundles[task]["info"]["task"]
            images = images.to(runtime["device"]); labels = runtime["prepare_labels"](labels, task_type)
            loss = loss + runtime["get_criterion"](task_type)(model(images, task_name=task), labels)
        if not torch.isfinite(loss).item(): raise ValueError("nonfinite reference training loss")
        loss.backward(); optimizer.step()
    return steps


def _fit(runtime, model, bundles, tasks, config):
    torch = runtime["torch"]
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    stop = ValidationEarlyStopper(config["early_stopping"]["patience"], config["early_stopping"]["min_delta"])
    history = []
    for epoch in range(1, config["epochs_per_task"] + 1):
        steps = _train_epoch(runtime, model, bundles, tasks, optimizer)
        values = {t: _evaluate(runtime, model, bundles[t], t, "val") for t in tasks}
        losses = [float(values[t]["loss"]) for t in tasks]
        if any(not math.isfinite(v) or v < 0 for v in losses): raise ValueError("invalid reference validation loss")
        validation_loss = sum(losses) / len(tasks)
        history.append({"epoch": epoch, "optimizer_steps": steps, "validation_loss": validation_loss,
                        "validation_per_task": {t: {"loss": float(values[t]["loss"]), "accuracy": accuracy(values[t]["accuracy"])} for t in tasks}})
        if stop.observe(validation_loss, model, epoch): break
    stop.restore(model)
    return history, stop.report()


def _environment(torch, device):
    root = Path(__file__).resolve().parents[1]
    sources = [root/"main.ipynb", root/"configs/wp4_final_protocol.json", root/"configs/wp5_protocol.json", *sorted(root.glob("wp123*.ipynb")),
               *sorted(root.glob("requirements*.txt")),
               *sorted((root/"wp123").glob("*.py")), *sorted((root/"wp4").glob("*.py"))]
    return {"schema_version": 1, "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "torch": torch.__version__, "device": device,
            "packages": {n: version(n) for n in ("torch", "torchvision", "numpy", "medmnist", "scipy", "pandas", "scikit-learn", "matplotlib", "seaborn", "Pillow")},
            "cuda": hardware_info(torch) if device == "cuda" else None,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)),
            "source_sha256": {p.relative_to(root).as_posix(): file_hash(p) for p in sources}}


def run_references(plan, output, data_root, device="cpu", threads=6, only_index=None):
    validate_plan(plan); output = Path(output).resolve(); data_root = Path(data_root).resolve()
    if only_index is not None and (type(only_index) is not int or not 1 <= only_index <= len(plan["records"])):
        raise ValueError("only_index must identify one admitted reference")
    if output.exists(): raise FileExistsError("new reference output directory required")
    if device not in ("cpu", "cuda") or type(threads) is not int or threads < 1: raise ValueError("CPU/CUDA and positive threads required")
    if device == "cuda": prepare_environment()
    runtime = load_runtime(output, all_methods=True); torch = runtime["torch"]
    if device == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    torch.set_num_threads(threads); torch.use_deterministic_algorithms(True)
    if device == "cuda": configure_backend(torch)
    runtime["device"] = torch.device(device); bind_data_root(runtime, data_root, download=False)
    # Full official local data audit before output state; no download or training.
    data = audit_data(runtime, plan["config"]["task_order"], data_root, plan["config"]["batch_size"])
    env = _environment(torch, device)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"plan.json", plan); write_json(output/"environment.json", env); write_json(output/"data_manifest.json", data)
    for index, record in enumerate(plan["records"]):
        if only_index is not None and index+1 != only_index: continue
        try:
            if index: runtime = load_runtime(output, all_methods=True)
            runtime["device"] = torch.device(device); bind_data_root(runtime, data_root, download=False)
            gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
            runtime["set_seed"](record["seed"])
            # Identical constructor/RNG order to the original CL runner.
            model = _new_model(runtime, record["model_family"], plan["config"]["task_classes"])
            bundles = {t: runtime["get_cl_data"](t, plan["config"]["batch_size"], False) for t in record["tasks"]}
            observation = RunObservation(torch, device); observation.start()
            history, stopping = ([], None) if record["kind"] == "random_init" else _fit(runtime, model, bundles, record["tasks"], plan["config"])
            # Test only after validation-selected state restore; never used by _fit.
            test = {t: accuracy(_evaluate(runtime, model, bundles[t], t, "test")["accuracy"]) for t in record["tasks"]}
            observed = observation.finish()
            observed["note"] = "Wall time covers fitting, validation and final test; excludes data audit/model creation/checkpoint serialization. RSS is process-lifetime."
            checkpoint = output/(record["name"]+".pt")
            with checkpoint.open("xb") as stream:
                torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            "config_sha256": plan["config_sha256"], "identity": record}, stream)
            result = {"schema_version": 1, "status": "completed", "identity": record,
                      "config_sha256": plan["config_sha256"], "test_accuracy": test,
                      "test_samples": {t: data["datasets"][t]["split_counts"]["test"] for t in record["tasks"]},
                      "history": history, "early_stopping": stopping, "parameters": parameter_report(model, record["tasks"]),
                      "observation": observed, "checkpoint_sha256": file_hash(checkpoint),
                      "environment_sha256": file_hash(output/"environment.json"), "data_manifest_sha256": file_hash(output/"data_manifest.json")}
            write_json(output/(record["name"]+".json"), result)
            print("VERIFIED reference", index+1, "/", len(plan["records"]), record["kind"], record["tasks"], "seed", record["seed"], flush=True)
            del model; runtime["plt"].close("all")
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            write_json(output/(record["name"]+"_failure.json"), {"identity": record, "status": "failed", "error_type": type(error).__name__, "error": str(error)})
            raise
        finally: runtime["plt"].close("all")
    if only_index is not None:
        return {"scope":"single_record_pending_full_validation","identity":plan["records"][only_index-1]}
    from .reference_verification import verify_references
    report = verify_references(output, require_checkpoints=True)
    write_json(output/"verification.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true"); parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1]/"data/medmnist")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu"); parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv); plan = reference_plan()
    if args.train:
        if not args.output_dir: parser.error("--output-dir required for training")
        result = run_references(plan, args.output_dir, args.data_root, args.device, args.threads)
    else: result = plan
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__": main()
