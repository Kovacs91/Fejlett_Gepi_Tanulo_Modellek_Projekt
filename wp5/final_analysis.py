"""Multi-seed similarity/order analysis of the new, uniform WP5 protocol only."""
import json
from pathlib import Path
import statistics
from .analysis import read_distance, correlation, ranks
from .artifacts import write_json
from .verification import verify_directory, read_matrix


def analyze_final(directory, require_checkpoints=False):
    directory = Path(directory)
    verified = verify_directory(directory,require_checkpoints)
    plan = json.loads((directory/"plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory/"similarity/similarity_manifest.json").read_text(encoding="utf-8"))
    rows, interference = [], []
    keys = ("final_average_accuracy","average_forgetting","backward_transfer",
            "measured_run_wall_seconds","persistent_tensor_bytes","total_parameters")
    for kind, record in manifest["distance_files"].items():
        _, distance = read_distance(directory/"similarity"/record["file"])
        for order_name, order in plan["study"]["orders"].items():
            adjacent = statistics.mean(distance[a,b] for a,b in zip(order,order[1:]))
            for method in plan["study"]["methods"]:
                selected = [r for r in verified["verified_runs"] if r["order_name"]==order_name and r["method"]==method]
                if sorted(r["seed"] for r in selected) != sorted(plan["study"]["seeds"]):
                    raise ValueError("incomplete/duplicate final seed group")
                row = {"distance_kind":kind,"order_name":order_name,"method":method,"first_task":order[0],"last_task":order[-1],"task_order":list(order),"seeds":sorted(r["seed"] for r in selected),
                       "n":len(selected),"adjacent_distance_mean":adjacent}
                for key in keys:
                    values=[r[key] for r in selected]
                    row[key+"_mean"]=statistics.mean(values);row[key+"_sample_std"]=statistics.stdev(values)
                rows.append(row)
        for run in plan["runs"]:
            order=run["config"]["task_order"];matrix=read_matrix(directory,run)
            for i in range(1,len(order)):
                for j in range(i):
                    interference.append({"distance_kind":kind,"order_name":run["order_name"],"method":run["method"],
                        "seed":run["seed"],"old_task":order[j],"new_task":order[i],"step":i+1,"lag":i-j,
                        "distance":distance[order[j],order[i]],
                        "accuracy_drop_at_step":matrix[i-1][j]-matrix[i][j]})
    coefficients=[]
    for kind in manifest["distance_files"]:
        for method in plan["study"]["methods"]:
            group=[r for r in rows if r["method"]==method and r["distance_kind"]==kind]
            x=[r["adjacent_distance_mean"] for r in group]
            for outcome in ("final_average_accuracy_mean","average_forgetting_mean"):
                y=[r[outcome] for r in group]
                coefficients.append({"distance_kind":kind,"method":method,"outcome":outcome,"n_orders":len(group),
                                     "pearson_r":correlation(x,y),"spearman_rho":correlation(ranks(x),ranks(y))})
    rankings={name:sorted([r for r in rows if r["distance_kind"]==manifest["primary"] and r["order_name"]==name],
                         key=lambda r:(-r["final_average_accuracy_mean"],r["method"])) for name in plan["study"]["orders"]}
    return {**verified,"order_summary":rows,"step_interference_rows":interference,
            "descriptive_correlations":coefficients,"method_rankings_by_order":rankings,
            "limitations":["Three seeds quantify training variation, not similarity-sampling uncertainty.",
                           "Fixed orders share tasks; order-level correlations are descriptive, not causal or significance tests.",
                           "Step interference pairs share model states; do not treat pair rows as independent samples.",
                           "Distance is a train-only proxy; no test-based new ordering selection is performed.",
                           "Existing replay/EWC approximations are retained; no final joint/single references or FWT claims."]}


def export_final(directory, output, plots=False):
    import csv
    report=analyze_final(directory)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_json(output/"final_similarity_analysis.json",report)
    for key in ("order_summary","step_interference_rows","descriptive_correlations"):
        with (output/(key+".csv")).open("x",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(report[key][0]),lineterminator="\n")
            writer.writeheader()
            for row in report[key]:
                row=dict(row)
                for key,value in row.items():
                    if isinstance(value,list):row[key]=json.dumps(value,ensure_ascii=False)
                writer.writerow(row)
    if plots: plot_final(report,output)
    return report


def plot_final(report,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds=list(dict.fromkeys(r["distance_kind"] for r in report["order_summary"]))
    fig,axes=plt.subplots(len(kinds),2,figsize=(12,5*len(kinds)),squeeze=False,constrained_layout=True)
    try:
        for i,kind in enumerate(kinds):
            for j,(outcome,label) in enumerate((("final_average_accuracy","Final accuracy (%)"),("average_forgetting","Forgetting (pp)"))):
                ax=axes[i,j]
                for method in dict.fromkeys(r["method"] for r in report["order_summary"]):
                    rows=[r for r in report["order_summary"] if r["method"]==method and r["distance_kind"]==kind]
                    ax.errorbar([r["adjacent_distance_mean"] for r in rows],[r[outcome+"_mean"] for r in rows],
                                yerr=[r[outcome+"_sample_std"] for r in rows],
                                fmt={"sequential":"o","replay":"s","ewc":"^","freeze":"D","adapter":"x"}.get(method,"o"),
                                markersize=6,alpha=.85,capsize=3,label=method)
                ax.set_xlabel("Mean adjacent distance: "+kind);ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend()
        fig.suptitle("WP5: predefined orders, mean ± training-seed sample SD")
        for ext in ("png","svg"):
            with (Path(output)/("final_similarity_outcomes."+ext)).open("xb") as stream:fig.savefig(stream,format=ext,dpi=300)
    finally:plt.close(fig)
