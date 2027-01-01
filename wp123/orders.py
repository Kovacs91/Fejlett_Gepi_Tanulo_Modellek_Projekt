"""WP2 multi-seed order report plus WP1 curves and WP3 reference comparison."""
import argparse
import copy
import json
from pathlib import Path
import statistics
from wp4.comparison_plan import validate_comparison_plan
from wp4.data import file_hash
from wp4.verification import verify_run
from wp5.artifacts import write_json
from wp5.plan import validate_plan
from .metrics import curves, read_matrix, transfer, write_csv
from .reference_verification import verify_references
from .references import METHOD_FAMILY

PROTOCOL_FIELDS = ("setting", "backbone", "task_classes", "optimizer", "learning_rate", "batch_size",
                   "augmentation", "train_drop_last", "eval_drop_last", "epochs_per_task", "early_stopping")
ENVIRONMENT_FIELDS = ("python", "platform", "machine", "torch", "device", "packages", "torch_threads",
                      "torch_interop_threads", "deterministic_algorithms", "cuda")


def _match_references(directory, references_dir, plan, reference_report):
    reference_config = reference_report["config"]
    if reference_report["seeds"] != sorted({r["seed"] for r in plan["runs"]}): raise ValueError("reference seeds differ")
    for run in plan["runs"]:
        for field in PROTOCOL_FIELDS:
            if field not in run["config"] or field not in reference_config or run["config"][field] != reference_config[field]:
                raise ValueError("reference protocol differs: "+field)
    old = json.loads((Path(directory)/"environment.json").read_text(encoding="utf-8"))
    ref = json.loads((Path(references_dir)/"environment.json").read_text(encoding="utf-8"))
    for field in ENVIRONMENT_FIELDS:
        if field not in old or field not in ref or old[field] != ref[field]: raise ValueError("reference environment differs/missing: "+field)
    for source in ("main.ipynb", "wp4/early_stopping.py"):
        if source not in old["source_sha256"] or source not in ref["source_sha256"] or old["source_sha256"][source] != ref["source_sha256"][source]:
            raise ValueError("reference training source differs/missing: "+source)
    data = json.loads((Path(directory)/"data_manifest.json").read_text(encoding="utf-8"))["datasets"]
    reference_data = json.loads((Path(references_dir)/"data_manifest.json").read_text(encoding="utf-8"))["datasets"]
    if set(data) != set(reference_data): raise ValueError("reference datasets differ")
    for task in data:
        if data[task]["sha256"] != reference_data[task]["sha256"]: raise ValueError("reference data hash differs: "+task)


def analyze(directory, references_dir=None, require_order_study=True):
    directory = Path(directory)
    plan = json.loads((directory/"plan.json").read_text(encoding="utf-8"))
    if plan.get("family") == "wp5_order_similarity": validate_plan(plan)
    elif plan.get("family") == "wp4_method_comparison": validate_comparison_plan(plan)
    else: raise ValueError("final WP4/WP5 structured plan required; legacy seed42 results cannot be mixed")
    references = verify_references(references_dir) if references_dir is not None else None
    if references is not None: _match_references(directory, references_dir, plan, references)
    runs, curve_rows, inputs = [], [], {"plan.json":file_hash(directory/"plan.json")}
    for run in plan["runs"]:
        # Raw/config/metric/status verification only. Historical Windows/Git
        # byte conversion prevents pretending to validate original resource hashes.
        basic = copy.deepcopy(run); basic.pop("variant", None)
        verified = verify_run(directory, basic)
        tasks, matrix = read_matrix(directory/run["output_files"][0])
        order = run.get("order_name", "canonical")
        row = {"order_name":order,"method":run["method"],"variant":run.get("variant",run["method"]),"seed":run["seed"],
               "task_order":tasks,"first_task":tasks[0],"last_task":tasks[-1],
               **{k:verified[k] for k in ("final_average_accuracy","backward_transfer","average_forgetting")}}
        if references is not None:
            records = [r for r in references["records"] if r["identity"]["seed"] == run["seed"]]
            random = next(r for r in records if r["identity"]["kind"]=="random_init" and r["identity"]["model_family"]==METHOD_FAMILY[run["method"]])
            single = {r["identity"]["tasks"][0]:next(iter(r["test_accuracy"].values())) for r in records if r["identity"]["kind"]=="single"}
            joint = next(r for r in records if r["identity"]["kind"]=="joint")
            outcome = transfer(matrix,tasks,random["test_accuracy"],single)
            row.update(fwt_random_init_pp=outcome["fwt_random_init_pp"],learning_gain_vs_single_pp=outcome["learning_gain_vs_single_pp"],
                       transfer_per_task=outcome["per_task"],joint_reference_accuracy=statistics.mean(joint["test_accuracy"].values()),
                       joint_gap_pp=statistics.mean(joint["test_accuracy"].values())-row["final_average_accuracy"])
        curve_rows.extend({"order_name":order,"method":run["method"],"variant":row["variant"],"seed":run["seed"],**c} for c in curves(matrix,tasks))
        runs.append(row); inputs.update(verified["sha256"])
    groups = {}
    for row in runs: groups.setdefault((row["order_name"],row["variant"]),[]).append(row)
    seed_sets = {tuple(sorted(r["seed"] for r in selected)) for selected in groups.values()}
    if len(seed_sets)!=1 or len(next(iter(seed_sets)))<3 or len(set(next(iter(seed_sets))))!=len(next(iter(seed_sets))):
        raise ValueError("same three or more independent seeds required per order/variant")
    orders = {r["order_name"]:r["task_order"] for r in runs}
    if require_order_study and len({tuple(v) for v in orders.values()})<3: raise ValueError("at least three distinct task orders required")
    if len({tuple(sorted(r["variant"] for r in runs if r["order_name"]==o and r["seed"]==next(iter(seed_sets))[0])) for o in orders}) != 1:
        raise ValueError("methods/variants differ across orders")
    summary = []
    fields = ["final_average_accuracy","average_forgetting","backward_transfer"]
    if references is not None: fields += ["fwt_random_init_pp","learning_gain_vs_single_pp","joint_reference_accuracy","joint_gap_pp"]
    for (order,variant),selected in sorted(groups.items()):
        row = {"order_name":order,"variant":variant,"method":selected[0]["method"],"n":len(selected),"seeds":sorted(r["seed"] for r in selected),
               "task_order":selected[0]["task_order"],"first_task":selected[0]["first_task"],"last_task":selected[0]["last_task"]}
        for field in fields:
            row[field+"_mean"] = statistics.mean(r[field] for r in selected)
            row[field+"_sample_std"] = statistics.stdev(r[field] for r in selected)
        summary.append(row)
    averaged_curves = []
    groups = {}
    for row in curve_rows: groups.setdefault((row["order_name"],row["variant"],row["step"],row["evaluated_task"]),[]).append(row)
    for (order,variant,step,task),selected in sorted(groups.items()):
        row={"order_name":order,"variant":variant,"step":step,"evaluated_task":task,"n":len(selected)}
        for field in ("accuracy_percent","signed_forgetting_pp","backward_transfer_pp"):
            row[field+"_mean"]=statistics.mean(r[field] for r in selected);row[field+"_sample_std"]=statistics.stdev(r[field] for r in selected)
        averaged_curves.append(row)
    rankings={order:sorted([r for r in summary if r["order_name"]==order],key=lambda r:(-r["final_average_accuracy_mean"],r["variant"])) for order in orders}
    cross_order_summary = []
    for variant in sorted({r["variant"] for r in runs}):
        selected = [r for r in runs if r["variant"] == variant]
        row = {"variant":variant,"n_orders":len(orders),"n_seeds":len(next(iter(seed_sets)))}
        # Aggregate the same seed across orders first: order rows are not IID replicates.
        for field in fields:
            values = [statistics.mean(r[field] for r in selected if r["seed"] == seed) for seed in next(iter(seed_sets))]
            row[field+"_mean"] = statistics.mean(values)
            row[field+"_seed_sample_std"] = statistics.stdev(values)
        order_means = [r for r in summary if r["variant"] == variant]
        best = max(order_means,key=lambda r:r["final_average_accuracy_mean"])
        worst = min(order_means,key=lambda r:r["final_average_accuracy_mean"])
        row.update(best_observed_order=best["order_name"],worst_observed_order=worst["order_name"],
                   accuracy_order_span_pp=best["final_average_accuracy_mean"]-worst["final_average_accuracy_mean"])
        cross_order_summary.append(row)
    cross_order_summary.sort(key=lambda r:(-r["final_average_accuracy_mean"],r["variant"]))
    reference_hashes = {} if references is None else {r["identity"]["name"]+".json":r["record_sha256"] for r in references["records"]}
    return {"schema_version":1,"family":"wp123_order_reference_analysis","order_study_complete":len(orders)>=3,
            "reference_comparison_available":references is not None,"cross_order_summary":cross_order_summary,"runs":runs,"summary":summary,"curve_rows":curve_rows,
            "curve_summary":averaged_curves,"method_rankings_by_order":rankings,"input_sha256":inputs,"reference_sha256":reference_hashes,
            "limitations":["Raw matrices/config/metrics/completed status verified; historical resource/checkpoint provenance is not certified here.",
                            "FWT uses before-learning accuracy minus architecture-matched random-init accuracy; future task heads are untrained.",
                            "Single/joint references use the base multihead architecture, not each adapter variant's extra capacity.",
                            "Signed forgetting follows the existing peak-before-final convention; improvements may be negative.",
                            "Order means share tasks and three seeds; rankings are descriptive, not significance tests."]}


def export(directory, output, references_dir=None, require_order_study=True, plots=False):
    report = analyze(directory, references_dir, require_order_study)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    write_json(output/"wp123_analysis.json",report)
    for key in ("summary","cross_order_summary","curve_rows","curve_summary"):
        rows=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in row.items()} for row in report[key]]
        write_csv(output/(key+".csv"),rows)
    if plots: plot_order_curves(report,output)
    return report


def plot_order_curves(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for order,variant in sorted({(r["order_name"],r["variant"]) for r in report["curve_summary"]}):
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
        try:
            rows=[r for r in report["curve_summary"] if r["order_name"]==order and r["variant"]==variant]
            for task in dict.fromkeys(r["evaluated_task"] for r in rows):
                selected=[r for r in rows if r["evaluated_task"]==task]
                for ax,field in zip(axes,("accuracy_percent","signed_forgetting_pp")):
                    ax.errorbar([r["step"] for r in selected],[r[field+"_mean"] for r in selected],
                                yerr=[r[field+"_sample_std"] for r in selected],fmt="o-",capsize=3,label=task)
            for ax,label in zip(axes,("Test accuracy (%)","Signed forgetting (pp)")):
                ax.set_xlabel("Completed training tasks");ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend()
            fig.suptitle(order+" / "+variant+": mean ± seed sample SD")
            for ext in ("png","svg"):
                with (Path(output)/(order+"_"+variant+"_curves."+ext)).open("xb") as stream: fig.savefig(stream,format=ext,dpi=300)
        finally:plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir",required=True,type=Path);parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--references-dir",type=Path);parser.add_argument("--single-order",action="store_true");parser.add_argument("--plots",action="store_true")
    args=parser.parse_args(argv)
    report=export(args.results_dir,args.output_dir,args.references_dir,not args.single_order,args.plots)
    print("Verified",len(report["runs"]),"runs; reference comparison:",report["reference_comparison_available"])


if __name__ == "__main__":main()
