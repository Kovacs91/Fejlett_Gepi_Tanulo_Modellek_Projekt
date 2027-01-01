"""Replay accuracy/resource analysis from independently verified saved artifacts.

No training, model construction, data downloads, or PyTorch imports.
"""
import csv
import json
import math
from pathlib import Path
import statistics

from .data import file_hash
from .replay_budget import validate_plan
from .verification import verify_directory

FINAL_SCOPE = "final research measurement"
MEASURES = ("final_average_accuracy", "backward_transfer", "average_forgetting",
            "total_seconds", "final_buffer_tensor_bytes")


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid finite number: " + name)
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError("number outside allowed range: " + name)
    return value


def pareto_budgets(points, resource_key):
    """Maximize mean accuracy, minimize one resource; ties stay nondominated.

    A dominates B iff both objectives are no worse and at least one is better.
    Comparisons are exact on saved aggregate numbers, with no epsilon/tolerance.
    """
    for point in points:
        _number(point["final_average_accuracy_mean"], "accuracy", 0, 100)
        _number(point[resource_key], resource_key, 0)
    selected = []
    for candidate in points:
        accuracy = candidate["final_average_accuracy_mean"]
        resource = candidate[resource_key]
        dominated = any(other["final_average_accuracy_mean"] >= accuracy and other[resource_key] <= resource
                        and (other["final_average_accuracy_mean"] > accuracy or other[resource_key] < resource)
                        for other in points)
        if not dominated:
            selected.append(candidate["buffer_total_size"])
    return sorted(selected)


def build_report(verified):
    """Recompute mean/sample SD from verified runs; do not trust saved summaries."""
    if verified.get("scope") != FINAL_SCOPE:
        raise ValueError("resource analysis requires a complete final protocol; pilot results cannot be mixed")
    runs = verified.get("verified_runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("no verified runs")
    groups = {}
    pairs = set()
    for run in runs:
        budget, seed = run["buffer_total_size"], run["seed"]
        if type(budget) is not int or budget < 1 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid budget or seed")
        if (budget, seed) in pairs:
            raise ValueError("duplicate budget/seed pair")
        pairs.add((budget, seed))
        for key in MEASURES:
            limits = (0, 100) if key == "final_average_accuracy" else (-100, 100) if key in ("backward_transfer", "average_forgetting") else (0, None)
            _number(run[key], key, *limits)
        if type(run["final_buffer_tensor_bytes"]) is not int:
            raise ValueError("buffer payload must be an integer byte count")
        groups.setdefault(budget, []).append(run)
    seed_sets = {tuple(sorted(r["seed"] for r in group)) for group in groups.values()}
    if len(seed_sets) != 1 or len(next(iter(seed_sets))) < 3:
        raise ValueError("every budget must have the same set of at least three seeds")
    points = []
    for budget, group in sorted(groups.items()):
        point = {"buffer_total_size": budget, "seeds": sorted(r["seed"] for r in group), "n": len(group)}
        for key in MEASURES:
            values = [r[key] for r in group]
            point[key + "_mean"] = statistics.mean(values)
            point[key + "_sample_std"] = statistics.stdev(values)
        points.append(point)
    fronts = {"buffer_payload": pareto_budgets(points, "final_buffer_tensor_bytes_mean"),
              "logged_run_time": pareto_budgets(points, "total_seconds_mean")}
    for point in points:
        for axis, budgets in fronts.items(): point["pareto_" + axis] = point["buffer_total_size"] in budgets
    return {"schema_version": 1, "scope": FINAL_SCOPE, "method": "replay", "points": points,
            "pareto_fronts": fronts, "verified_runs": runs,
            "resource_axes": {
                "buffer_payload": {"field": "final_buffer_tensor_bytes_mean", "unit": "bytes",
                                   "meaning": "Final replay image+label tensor payload; excludes model, optimizer, cache and allocator."},
                "logged_run_time": {"field": "total_seconds_mean", "unit": "seconds",
                                    "meaning": "Runner's logged elapsed duration; includes evaluation and buffer work, not an isolated FLOP/compute measurement."}},
            "limitations": ["Same fixed task order and validated protocol; replay budgets only, no cross-method ranking.",
                            "Nondominance of arithmetic means is descriptive, not statistical significance or robust dominance.",
                            "No full process RAM or GPU peak memory measurement.",
                            "No reference-based FWT comparison or automatic selection of a recommended budget.",
                            "Input validation cannot establish the runtime environment of manually mixed/copied artifacts."]}


def analyze_directory(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    validate_plan(plan)
    report = build_report(verify_directory(directory))
    report["task_order"] = plan["runs"][0]["config"]["task_order"]
    report["input_plan_sha256"] = file_hash(directory / "plan.json")
    report["config_sha256"] = {r["experiment_name"] + "_seed" + str(r["seed"]): r["config_sha256"] for r in plan["runs"]}
    return report


def save_tables(report, output):
    """Create a fresh report directory; never overwrite input artifacts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "resource_analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    with (output / "resource_comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        points = report["points"]
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        for point in points:
            writer.writerow({**point, "seeds": json.dumps(point["seeds"])})


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true", help="CSV/JSON only, no matplotlib dependency")
    args = parser.parse_args(argv)
    from .resource_plots import export_analysis
    try:
        report = export_analysis(args.results_dir, args.output_dir, plots=not args.no_plots)
    except (ValueError, OSError, ImportError, KeyError) as error:
        parser.exit(1, "Resource analysis rejected: " + str(error) + "\n")
    print("Verified replay resource report:", args.output_dir.resolve())
    print(json.dumps(report["pareto_fronts"], indent=2))


if __name__ == "__main__": main()
