"""Publication exports from saved order data, with explicit exploratory scope."""
from pathlib import Path


def plot_report(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    try:
        for row_index, kind in enumerate(("feature_cosine", "pixel_wasserstein")):
            rows = [r for r in report["order_rows"] if r["distance_kind"] == kind]
            for column, (outcome, label) in enumerate((("final_average_accuracy", "Final average accuracy (%)"),
                                                     ("average_forgetting", "Average forgetting (pp)"))):
                ax = axes[row_index, column]
                x_mid = (min(r["adjacent_distance_mean"] for r in rows) +
                         max(r["adjacent_distance_mean"] for r in rows)) / 2
                y_mid = (min(r[outcome] for r in rows) + max(r[outcome] for r in rows)) / 2
                for row in rows:
                    ax.scatter(row["adjacent_distance_mean"], row[outcome])
                    ax.annotate(row["order_name"], (row["adjacent_distance_mean"], row[outcome]),
                                xytext=(-4 if row["adjacent_distance_mean"] > x_mid else 4,
                                        -4 if row[outcome] > y_mid else 4),
                                ha="right" if row["adjacent_distance_mean"] > x_mid else "left",
                                va="top" if row[outcome] > y_mid else "bottom",
                                textcoords="offset points", fontsize=8)
                ax.margins(x=0.15, y=0.15)
                ax.set_xlabel("Mean adjacent task distance: " + kind)
                ax.set_ylabel(label)
                ax.grid(alpha=0.25)
        figure.suptitle("Historical task orders: seed 42, exploratory association (no causal claim)")
        for extension in ("png", "svg"):
            with (output / ("similarity_order_outcomes." + extension)).open("xb") as stream:
                figure.savefig(stream, format=extension, dpi=300)
    finally:
        plt.close(figure)
