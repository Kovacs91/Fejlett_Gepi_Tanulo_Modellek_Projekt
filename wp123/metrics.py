"""Raw-matrix curves and explicitly referenced transfer, all accuracies in percent."""
import csv
import math
from pathlib import Path
import statistics
from wp5.artifacts import write_json


def accuracy(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("accuracy must be finite and in [0,100]")
    return float(value)


def validate_matrix(matrix, tasks):
    n = len(tasks)
    if n < 2 or len(set(tasks)) != n or len(matrix) != n or any(len(r) != n for r in matrix):
        raise ValueError("unique tasks and square task-by-time matrix required")
    return [[accuracy(v) for v in row] for row in matrix]


def read_matrix(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    tasks = rows[0][1:]
    if [r[0] for r in rows[1:]] != ["after_" + t for t in tasks]:
        raise ValueError("matrix row/task labels differ")
    return tasks, validate_matrix([[float(v) for v in r[1:]] for r in rows[1:]], tasks)


def curves(matrix, tasks):
    """Signed peak-before-current forgetting, matching existing final metric exactly.

    Only learned tasks are included. At acquisition forgetting is zero; at later
    steps max(R[j:i,j])-R[i,j] may be negative (positive backward transfer).
    """
    r = validate_matrix(matrix, tasks)
    rows = []
    for i in range(len(tasks)):
        for j in range(i + 1):
            peak = max(r[k][j] for k in range(j, i)) if i > j else r[i][j]
            rows.append({"step": i + 1, "training_task": tasks[i], "evaluated_task": tasks[j],
                         "accuracy_percent": r[i][j], "signed_forgetting_pp": peak - r[i][j],
                         "backward_transfer_pp": r[i][j] - r[j][j]})
    return rows


def transfer(matrix, tasks, random_init, single_task):
    r = validate_matrix(matrix, tasks)
    if set(random_init) != set(tasks) or set(single_task) != set(tasks):
        raise ValueError("complete task-matched references required")
    b0 = {t: accuracy(v) for t, v in random_init.items()}
    single = {t: accuracy(v) for t, v in single_task.items()}
    rows = [{"task": tasks[j], "before_learning_accuracy_percent": r[j-1][j],
             "random_init_accuracy_percent": b0[tasks[j]], "fwt_random_init_pp": r[j-1][j] - b0[tasks[j]],
             "after_learning_accuracy_percent": r[j][j], "single_task_accuracy_percent": single[tasks[j]],
             "learning_gain_vs_single_pp": r[j][j] - single[tasks[j]]} for j in range(1, len(tasks))]
    return {"schema_version": 1, "fwt_definition": "mean_j>0(R[j-1,j] - random_init[j])",
            "fwt_random_init_pp": statistics.mean(row["fwt_random_init_pp"] for row in rows),
            "learning_gain_vs_single_pp": statistics.mean(row["learning_gain_vs_single_pp"] for row in rows),
            "per_task": rows,
            "limitations": ["Future task heads are untrained in task-incremental inference; this is zero-shot transfer, not learning speed.",
                            "learning_gain_vs_single_pp is measured AFTER task training and is not FWT."]}


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def export_curves(matrix_path, output):
    tasks, matrix = read_matrix(matrix_path)
    rows = curves(matrix, tasks)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    write_json(output / "forgetting_curves.json", {"schema_version": 1, "source": str(Path(matrix_path).resolve()),
               "rows": rows, "definition": "max accuracy after acquisition BEFORE current step minus current accuracy; signed pp"})
    write_csv(output / "forgetting_curves.csv", rows)
    plot_curves(rows, output)
    return rows


def plot_curves(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    try:
        for task in dict.fromkeys(r["evaluated_task"] for r in rows):
            selected = [r for r in rows if r["evaluated_task"] == task]
            for ax, field in zip(axes, ("accuracy_percent", "signed_forgetting_pp")):
                ax.plot([r["step"] for r in selected], [r[field] for r in selected], "o-", label=task)
        for ax, label in zip(axes, ("Test accuracy (%)", "Signed forgetting (pp)")):
            ax.set_xlabel("Completed training tasks"); ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend()
        for ext in ("png", "svg"):
            with (Path(output) / ("forgetting_curves." + ext)).open("xb") as stream:
                fig.savefig(stream, format=ext, dpi=300)
    finally:
        plt.close(fig)
