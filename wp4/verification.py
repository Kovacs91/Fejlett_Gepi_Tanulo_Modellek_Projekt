"""Independent checks and three-seed summaries from saved CSV/JSON only."""
import csv
import json
import math
from pathlib import Path
import statistics
from .replay_budget import config_digest, validate_plan
from .data import file_hash


def verify_run(directory, run, require_status=True):
    directory = Path(directory)
    files = run["output_files"]
    for name in files:
        if not (directory / name).is_file():
            raise ValueError("missing artifact: " + name)
    cfg = json.loads((directory / files[1]).read_text(encoding="utf-8"))
    if (cfg["method"] != run["method"] or cfg["seed"] != run["seed"] or
            cfg["task_order"] != run["config"]["task_order"] or
            config_digest(cfg["config"]) != run["config_sha256"]):
        raise ValueError("saved configuration differs")
    tasks = cfg["task_order"]
    with (directory / files[0]).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if rows[0][1:] != tasks or [r[0] for r in rows[1:]] != ["after_" + t for t in tasks]:
        raise ValueError("performance matrix task labels differ")
    matrix = [[float(v) for v in row[1:]] for row in rows[1:]]
    if len(matrix) != len(tasks) or any(len(r) != len(tasks) for r in matrix):
        raise ValueError("performance matrix shape differs")
    if any(not math.isfinite(v) or not 0 <= v <= 100 for r in matrix for v in r):
        raise ValueError("performance matrix contains invalid accuracies")
    n = len(tasks)
    expected = {"final_average_accuracy": statistics.mean(matrix[-1]),
                "backward_transfer": statistics.mean(matrix[-1][j] - matrix[j][j] for j in range(n-1)) if n > 1 else 0,
                "average_forgetting": statistics.mean(max(matrix[i][j] for i in range(j,n-1)) - matrix[-1][j] for j in range(n-1)) if n > 1 else 0}
    metrics = json.loads((directory / files[2]).read_text(encoding="utf-8"))
    for key, value in expected.items():
        if not math.isfinite(metrics[key]) or abs(metrics[key] - value) > 0.0002:
            raise ValueError("metric differs from raw matrix: " + key)
    if metrics["seed"] != run["seed"] or metrics["task_order"] != tasks:
        raise ValueError("metric identity differs")
    entries = cfg["run_log"]["per_task"]
    if [e["task"] for e in entries] != tasks:
        raise ValueError("resource log task order differs")
    for i, entry in enumerate(entries, 1):
        if run["method"] == "replay":
            memory = entry["memory"]
            counts = memory["stored_per_task"]
            indices = memory["sample_indices_per_task"]
            if set(counts) != set(tasks[:i]) or sum(counts.values()) != memory["stored_samples"]:
                raise ValueError("buffer task counts differ")
            if memory["stored_samples"] > run["buffer_total_size"] or memory["buffer_total_capacity"] != run["buffer_total_size"]:
                raise ValueError("buffer capacity differs")
            if memory["buffer_tensor_bytes"] != memory["image_tensor_bytes"] + memory["label_tensor_bytes"]:
                raise ValueError("buffer byte accounting differs")
            for task, count in counts.items():
                if len(indices[task]) != count or len(set(indices[task])) != count:
                    raise ValueError("buffer indices differ")
        if cfg["config"].get("early_stopping", {}).get("enabled"):
            stopping = entry["early_stopping"]
            if not stopping["restored_best_state"] or not 1 <= stopping["best_epoch"] <= stopping["epochs_run"] <= cfg["config"]["epochs_per_task"]:
                raise ValueError("early stopping state differs")
    if not (directory / files[3]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("heatmap is not a PNG")
    if require_status:
        index = next(i for i, r in enumerate(json.loads((directory / "plan.json").read_text(encoding="utf-8"))["runs"], 1) if r["experiment_name"] == run["experiment_name"])
        status = json.loads((directory / f"run{index:03d}_status.json").read_text(encoding="utf-8"))
        if status["status"] != "completed" or status["experiment_name"] != run["experiment_name"]:
            raise ValueError("run has no matching completed status")
    result = {"seed": run["seed"], "buffer_total_size": run["buffer_total_size"], **expected,
            "total_seconds": cfg["run_log"]["total_seconds"],
            "final_buffer_tensor_bytes": entries[-1]["memory"]["buffer_tensor_bytes"] if run["method"] == "replay" else 0,
            "sha256": {name: file_hash(directory / name) for name in files}}
    if "variant" in run:
        from .comparison_verification import verify_resources
        result.update(verify_resources(directory, run, cfg))
    return result


def verify_directory(directory):
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if plan.get("family") == "wp4_method_comparison":
        from .comparison_plan import validate_comparison_plan
        validate_comparison_plan(plan)
    else:
        validate_plan(plan)
    runs = [verify_run(directory, run) for run in plan["runs"]]
    if plan.get("family") == "wp4_method_comparison":
        return {"schema_version": 1, "scope": plan["scope"], "family": plan["family"], "verified_runs": runs}
    groups = []
    for budget in sorted({r["buffer_total_size"] for r in runs}):
        selected = [r for r in runs if r["buffer_total_size"] == budget]
        group = {"buffer_total_size": budget, "seeds": [r["seed"] for r in selected], "n": len(selected)}
        for key in ("final_average_accuracy", "backward_transfer", "average_forgetting", "total_seconds", "final_buffer_tensor_bytes"):
            values = [r[key] for r in selected]
            group[key + "_mean"] = statistics.mean(values)
            group[key + "_sample_std"] = statistics.stdev(values) if len(values) > 1 else None
        groups.append(group)
    return {"schema_version": 1, "scope": plan["scope"], "verified_runs": runs, "budget_summary": groups,
            "note": "Same fixed task order; no FWT reference or cross-method Pareto claim."}
