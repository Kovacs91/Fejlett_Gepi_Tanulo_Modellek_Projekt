"""Link historical task distances to saved order/forgetting results; no ML imports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ORDERS = ("similar_first", "dissimilar_alternating", "random_order_1", "random_order_2")
DISTANCES = {"feature_cosine": "task_distance_matrix.csv",
             "pixel_wasserstein": "task_pixel_wasserstein_matrix.csv"}


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid finite number: " + name)
    return float(value)


def read_distance(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or len(rows[0]) < 3:
        raise ValueError("distance matrix must contain at least two tasks")
    tasks = rows[0][1:]
    if any(not t for t in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError("distance task labels must be nonempty and unique")
    if len(rows) != len(tasks) + 1 or any(len(r) != len(tasks) + 1 for r in rows):
        raise ValueError("distance matrix shape differs")
    if {r[0] for r in rows[1:]} != set(tasks):
        raise ValueError("distance row labels differ")
    matrix = {}
    for row in rows[1:]:
        for task, text in zip(tasks, row[1:]):
            value = finite(float(text), "distance")
            if value < 0:
                raise ValueError("distance must be nonnegative")
            matrix[row[0], task] = value
    if any(abs(matrix[t, t]) > 0.0002 for t in tasks):
        raise ValueError("distance diagonal must be zero")
    if any(abs(matrix[a, b] - matrix[b, a]) > 0.0002 for a in tasks for b in tasks):
        raise ValueError("distance matrix must be symmetric")
    return tasks, matrix


def ranks(values):
    """Average ranks, including ties."""
    return [1 + sum(v < x for v in values) + (sum(v == x for v in values) - 1) / 2
            for x in values]


def correlation(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("correlation requires matching observations")
    x = [finite(v, "correlation x") for v in x]
    y = [finite(v, "correlation y") for v in y]
    dx = [v - statistics.mean(x) for v in x]
    dy = [v - statistics.mean(y) for v in y]
    scale = math.sqrt(sum(v*v for v in dx) * sum(v*v for v in dy))
    return max(-1.0, min(1.0, sum(a*b for a, b in zip(dx, dy)) / scale)) if scale else None


def analyze(source):
    """Historical one-seed analysis only; does not combine protocols or infer causality."""
    source = Path(source).resolve()
    matrices = {kind: read_distance(source / name) for kind, name in DISTANCES.items()}
    tasks = matrices["feature_cosine"][0]
    if any(set(labels) != set(tasks) for labels, _ in matrices.values()):
        raise ValueError("distance matrices contain different tasks")
    order_rows, exposure_rows, paths = [], [], list(DISTANCES.values())
    for name in ORDERS:
        filename = name + "_seed42_metrics.json"
        saved = json.loads((source / filename).read_text(encoding="utf-8"))
        order = saved["task_order"]
        if (not isinstance(order, list) or len(order) != len(tasks) or set(order) != set(tasks)
                or saved["experiment_name"] != name or type(saved["seed"]) is not int or saved["seed"] != 42):
            raise ValueError("historical order identity differs: " + name)
        metric = {k: finite(saved[k], k) for k in
                  ("final_average_accuracy", "average_forgetting", "backward_transfer")}
        if not 0 <= metric["final_average_accuracy"] <= 100:
            raise ValueError("accuracy outside [0, 100]")
        per_task = {}
        for key, average in (("forgetting_per_task", "average_forgetting"),
                             ("bwt_per_task", "backward_transfer")):
            if set(saved[key]) != set(order[:-1]):
                raise ValueError("per-task metric identities differ: " + key)
            per_task[key] = {t: finite(saved[key][t], key) for t in order[:-1]}
            if abs(statistics.mean(per_task[key].values()) - metric[average]) > 0.0002:
                raise ValueError("per-task metric average differs: " + average)
        for kind, (_, matrix) in matrices.items():
            edges = [matrix[a, b] for a, b in zip(order, order[1:])]
            order_rows.append({"distance_kind": kind, "order_name": name, "seed": 42,
                               "task_order": list(order), "adjacent_distance_mean": statistics.mean(edges),
                               "adjacent_distance_min": min(edges), "adjacent_distance_max": max(edges), **metric})
            for i, task in enumerate(order[:-1]):
                later = order[i+1:]
                exposure_rows.append({"distance_kind": kind, "order_name": name, "seed": 42,
                    "task": task, "position": i+1, "next_task": later[0], "later_task_count": len(later),
                    "next_task_distance": matrix[task, later[0]],
                    "mean_later_task_distance": statistics.mean(matrix[task, t] for t in later),
                    "final_forgetting": per_task["forgetting_per_task"][task],
                    "final_bwt": per_task["bwt_per_task"][task]})
        paths.append(filename)
    coefficients = []
    for kind in matrices:
        rows = [r for r in order_rows if r["distance_kind"] == kind]
        x = [r["adjacent_distance_mean"] for r in rows]
        for key in ("final_average_accuracy", "average_forgetting", "backward_transfer"):
            y = [r[key] for r in rows]
            coefficients.append({"distance_kind": kind, "outcome": key, "n_orders": len(rows),
                                 "pearson_r": correlation(x, y), "spearman_rho": correlation(ranks(x), ranks(y))})
    pairs = [{"distance_kind": kind, "task_a": a, "task_b": b, "distance": matrix[a, b]}
             for kind, (_, matrix) in matrices.items() for i, a in enumerate(tasks) for b in tasks[i+1:]]
    return {"schema_version": 1, "scope": "historical single-seed exploratory analysis; not final research results",
            "seeds": [42], "tasks": tasks, "order_rows": order_rows, "task_exposure_rows": exposure_rows,
            "pairwise_distances": pairs, "descriptive_correlations": coefficients,
            "source_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in paths},
            "limitations": [
                "Four historical orders, one training seed; no p-values, significance or causal claims.",
                "Orders share tasks and seed; observations are not independent replications.",
                "Final forgetting reflects all later tasks; next-task distance is not an isolated transition effect.",
                "Task position, last task and training difficulty can confound order-level correlations.",
                "Historical WP2 uses one epoch and drop_last=True for evaluation; not comparable to final WP4.",
                "No historical raw order matrices/config manifests are available to independently verify reported metrics.",
                "Saved distances have incomplete generation provenance; current hashes only identify available artifacts.",
                "Current feature helper ignores its requested sample limit and lacks pretrained-weight preprocessing.",
                "Pixel Wasserstein uses a fixed train prefix and discards spatial information; it is a proxy, not semantic similarity.",
                "No test-based ordering selection or modification of existing task orders is performed."]}


def export(source, output, plots=False):
    report = analyze(source)  # Reject invalid inputs before creating output state.
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "similarity_analysis.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for key in ("order_rows", "task_exposure_rows", "pairwise_distances", "descriptive_correlations"):
        with (output / (key + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[key][0]), lineterminator="\n")
            writer.writeheader()
            for row in report[key]:
                row = dict(row)
                if "task_order" in row: row["task_order"] = json.dumps(row["task_order"], ensure_ascii=False)
                writer.writerow(row)
    if plots:
        from .plotting import plot_report
        plot_report(report, output)
    return report
