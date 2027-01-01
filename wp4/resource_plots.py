"""Standalone replay Pareto plots; lazy matplotlib import, no ML runtime."""
import os
from pathlib import Path
import tempfile

from .resources import analyze_directory, save_tables


def make_figure(report):
    """Error bars are seed sample SD, never confidence intervals."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(11, 4.7), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    points = report["points"]
    for axis, name, field, scale, xlabel in (
        (axes[0], "buffer_payload", "final_buffer_tensor_bytes", 1024**2, "Final replay tensor payload (MiB)"),
        (axes[1], "logged_run_time", "total_seconds", 1, "Logged runner elapsed time (seconds)")):
        for point in points:
            x, y = point[field + "_mean"] / scale, point["final_average_accuracy_mean"]
            axis.errorbar(x, y, xerr=point[field + "_sample_std"] / scale,
                          yerr=point["final_average_accuracy_sample_std"], fmt="o", color="#2455a4",
                          capsize=4, markersize=6)
            rightmost = point[field + "_mean"] == max(p[field + "_mean"] for p in points)
            axis.annotate(str(point["buffer_total_size"]) + " samples", (x, y),
                          xytext=(-7 if rightmost else 7, 7), textcoords="offset points",
                          ha="right" if rightmost else "left", fontsize=9)
        frontier = sorted((p for p in points if p["pareto_" + name]), key=lambda p: p[field + "_mean"])
        axis.plot([p[field + "_mean"] / scale for p in frontier],
                  [p["final_average_accuracy_mean"] for p in frontier],
                  "--s", color="#d66b20", markersize=6, label="Nondominated means")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Final average test accuracy (%)")
        axis.set_title("Accuracy vs " + ("replay payload" if name == "buffer_payload" else "logged time"))
        axis.grid(True, alpha=0.25)
        axis.margins(x=0.20, y=0.25)
        axis.legend(loc="best", fontsize=9)
    figure.suptitle("Replay budgets: mean ± seed sample SD (fixed task order)", fontsize=12)
    return figure


def export_analysis(directory, output, plots=True):
    """Validate original inputs first; create only a fresh sibling report folder.

    An export failure can leave a partial report folder; it is never overwritten.
    """
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output == directory or directory in output.parents:
        raise ValueError("analysis output must be outside the original run directory")
    if output.exists():
        raise FileExistsError("a new analysis output directory is required: " + str(output))
    report = analyze_directory(directory)
    figure = None
    with tempfile.TemporaryDirectory(prefix="wp4-resource-plot-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            if plots: figure = make_figure(report)
            save_tables(report, output)
            if figure is not None:
                for extension in ("png", "svg"):
                    with (output / ("accuracy_resource_pareto." + extension)).open("xb") as stream:
                        figure.savefig(stream, format=extension, dpi=300)
        finally:
            if figure is not None: figure.clear()
            if previous is None: os.environ.pop("MPLCONFIGDIR", None)
            else: os.environ["MPLCONFIGDIR"] = previous
    return report
