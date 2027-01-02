"""Replay-budget planning and isolated execution, with no ML dependencies."""

import copy
import hashlib
import json
from pathlib import Path


def config_digest(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_plan(base_config, buffer_sizes, seeds, scope="engineering pilot; not final research results"):
    """Only replay capacity and seed vary; all other settings are deep-copied."""
    if scope not in {"engineering pilot; not final research results", "final research measurement"}:
        raise ValueError("unsupported experiment scope")
    sizes, seeds = list(buffer_sizes), list(seeds)
    if scope == "final research measurement":
        if len(set(seeds)) < 3:
            raise ValueError("final measurements require at least three independent seeds")
        stopping = base_config.get("early_stopping", {})
        if stopping.get("enabled") is not True or stopping.get("patience") != 3 or stopping.get("min_delta") != 0.0:
            raise ValueError("final WP4 protocol requires validation early stopping: patience=3, min_delta=0")
        if base_config.get("epochs_per_task") != 10:
            raise ValueError("final WP4 protocol requires max 10 epochs per task")
    tasks = base_config["task_order"]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("task_order must be nonempty and unique")
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("buffer_sizes must be nonempty and unique")
    # At least one exemplar per task; smaller capacities require a different policy.
    if any(type(size) is not int or size < len(tasks) for size in sizes):
        raise ValueError("each buffer size must be an integer >= number of tasks")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("seeds must be integers in [0, 2**32)")
    if base_config["eval_drop_last"] is not False:
        raise ValueError("WP4 requires complete validation/test splits: eval_drop_last=False")
    runs = []
    for seed in seeds:
        for size in sizes:
            config = copy.deepcopy(base_config)
            config["seed"] = seed
            config["replay"]["buffer_total_size"] = size
            digest = config_digest(config)
            name = f"wp4_replay_b{size}_cfg{digest[:12]}"
            stem = f"{name}_seed{seed}"
            runs.append({"method": "replay", "seed": seed, "buffer_total_size": size,
                         "experiment_name": name, "config_sha256": digest, "config": config,
                         "output_files": [stem + suffix for suffix in
                                          ("_R_matrix.csv", "_config.json", "_metrics.json", "_heatmap.png")]})
    return {"schema_version": 1, "scope": scope, "runs": runs}


def load_plan(base_config, grid_path):
    grid = json.loads(Path(grid_path).read_text(encoding="utf-8"))
    if type(grid.get("schema_version")) is not int or grid["schema_version"] != 1:
        raise ValueError("unsupported replay-budget grid schema")
    if set(grid) != {"schema_version", "scope", "buffer_sizes", "seeds"}:
        raise ValueError("unexpected or missing replay-budget grid fields")
    return build_plan(base_config, grid["buffer_sizes"], grid["seeds"], scope=grid["scope"])


def validate_plan(plan):
    if type(plan.get("schema_version")) is not int or plan["schema_version"] != 1:
        raise ValueError("unsupported plan schema")
    scope = plan.get("scope")
    if scope not in {"engineering pilot; not final research results", "final research measurement"}:
        raise ValueError("unsupported or missing experiment scope")
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("plan must contain runs")
    expected = []
    for run in runs:
        rebuilt = build_plan(run["config"], [run["buffer_total_size"]], [run["seed"]])["runs"][0]
        if run != rebuilt:
            raise ValueError("plan config, hash, identity or output names were altered")
        expected.extend(run["output_files"])
    if len(expected) != len(set(expected)):
        raise ValueError("plan contains duplicate output names")
    # All runs must share the same protocol except capacity and training seed.
    protocols = []
    for run in runs:
        config = copy.deepcopy(run["config"])
        config.pop("seed")
        config["replay"].pop("buffer_total_size")
        protocols.append(config_digest(config))
    if len(set(protocols)) != 1:
        raise ValueError("runs differ in protocol beyond replay budget and seed")
    if scope == "final research measurement":
        sizes = sorted({r["buffer_total_size"] for r in runs})
        seeds = sorted({r["seed"] for r in runs})
        rebuilt = build_plan(runs[0]["config"], sizes, seeds, scope=scope)
        if {(r["seed"], r["buffer_total_size"]) for r in rebuilt["runs"]} != {(r["seed"], r["buffer_total_size"]) for r in runs}:
            raise ValueError("final plan must include every budget for every seed")


def _write_new_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def execute_plan(plan, output_dir, runner, single_reference=None, plan_validator=validate_plan, only_index=None):
    """runner is an explicit callback; every invocation gets independent config.

    A new directory is mandatory. Existing, incomplete or completed directories
    are never resumed or overwritten. The notebook callback routes RESULT_DIR here.
    """
    plan_validator(plan)
    if only_index is not None and (type(only_index) is not int or not 1 <= only_index <= len(plan["runs"])):
        raise ValueError("only_index must identify one admitted run")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_new_json(output_dir / "plan.json", plan)
    summaries = []
    for index, run in enumerate(plan["runs"], 1):
        if only_index is not None and index != only_index: continue
        try:
            result = runner(method=run["method"], task_order=list(run["config"]["task_order"]),
                            seed=run["seed"], cfg=copy.deepcopy(run["config"]),
                            b_single_dict=copy.deepcopy(single_reference),
                            experiment_name=run["experiment_name"])
            missing = [name for name in run["output_files"] if not (output_dir / name).is_file()]
            if missing:
                raise ValueError("runner did not save required artifacts: " + ", ".join(missing))
            saved = json.loads((output_dir / run["output_files"][1]).read_text(encoding="utf-8"))
            if (saved.get("method") != run["method"] or saved.get("seed") != run["seed"]
                    or saved.get("task_order") != run["config"]["task_order"]
                    or config_digest(saved.get("config")) != run["config_sha256"]):
                raise ValueError("saved config does not match admitted run plan")
            summary = {"schema_version": 1, "status": "completed",
                       "experiment_name": run["experiment_name"], "seed": run["seed"],
                       "buffer_total_size": run["buffer_total_size"], "output_files": run["output_files"]}
            _write_new_json(output_dir / f"run{index:03d}_status.json", summary)
            summaries.append(summary)
            # Do not retain trained models for every budget in memory.
            del result
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            _write_new_json(output_dir / f"run{index:03d}_failure.json",
                            {"status": "failed", "experiment_name": run["experiment_name"],
                             "error_type": type(error).__name__, "error": str(error)})
            raise
    return summaries


def replay_memory_report(store, train_sizes, seen_tasks, capacity, source_indices):
    """Measure buffer tensor payload; this is not process RSS or GPU peak memory."""
    seen_tasks = list(seen_tasks)
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("capacity must be a positive integer")
    if len(set(seen_tasks)) != len(seen_tasks) or set(store) != set(seen_tasks):
        raise ValueError("seen tasks and stored tasks must match uniquely")
    if any(type(train_sizes.get(task)) is not int or train_sizes[task] <= 0 for task in seen_tasks):
        raise ValueError("original train sizes must be known positive integers")
    counts = {task: int(values["x"].shape[0]) for task, values in store.items()}
    stored = sum(counts.values())
    if stored > capacity:
        raise ValueError("replay buffer exceeds total capacity")
    for task, values in store.items():
        indices = source_indices[task]
        if values["y"].shape[0] != counts[task] or len(indices) != counts[task]:
            raise ValueError("buffer images, labels and source indices differ in length")
        if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < train_sizes[task] for i in indices):
            raise ValueError("buffer source indices are duplicated or outside the train split")
    image_bytes = sum(int(v["x"].numel()) * int(v["x"].element_size()) for v in store.values())
    label_bytes = sum(int(v["y"].numel()) * int(v["y"].element_size()) for v in store.values())
    cumulative = sum(train_sizes[task] for task in seen_tasks)
    return {"buffer_total_capacity": capacity, "stored_samples": stored,
            "stored_per_task": counts, "cumulative_train_samples": cumulative,
            "relative_ratio_percent": round(100.0 * stored / cumulative, 4) if cumulative else None,
            "image_tensor_bytes": image_bytes, "label_tensor_bytes": label_bytes,
            "buffer_tensor_bytes": image_bytes + label_bytes,
            # Retain the WP3 field as the nominal float32 RGB image-size estimate.
            "memory_bytes_float32": stored * 3 * 28 * 28 * 4,
            "memory_scope": "buffer tensor payload; excludes model, optimizer, allocator and dataset cache",
            "sample_indices_per_task": {task: list(source_indices[task]) for task in store}}
