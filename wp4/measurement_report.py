"""Finish WP4 interpretation from verified saved measurements; never train."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tempfile
from .comparison_plan import validate_comparison_plan
from .comparison_resources import build_comparison_report
from .data import file_hash
from .verification import verify_directory
from wp5.artifacts import write_json
from wp123.metrics import write_csv


def _digest(data): return hashlib.sha256(data).hexdigest()


def _restore_text(path, expected):
    """Restore only an explicitly hash-proven Windows representation in a temp copy."""
    original = path.read_bytes()
    if _digest(original) == expected: return "exact"
    text = original.decode("utf-8")
    if "\r" in text: raise ValueError("unexpected provenance text/hash mismatch: "+path.name)
    candidate = text.replace("\n", "\r\n").encode("utf-8")
    if _digest(candidate) != expected: raise ValueError("provenance hash mismatch: "+path.name)
    path.write_bytes(candidate)
    return "CRLF reconstructed in temporary copy"


def analyze(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory/"plan.json").read_text(encoding="utf-8")); validate_comparison_plan(plan)
    names = {"plan.json","environment.json","data_manifest.json"}
    resources = []
    for i, run in enumerate(plan["runs"],1):
        names.update(run["output_files"]); names.add(f"run{i:03d}_status.json")
        name=run["experiment_name"]+f"_seed{run['seed']}_resources.json"
        names.add(name); resources.append(json.loads((directory/name).read_text(encoding="utf-8")))
    if any(Path(n).name != n for n in names): raise ValueError("unsafe measurement artifact path")
    input_sha = {name:file_hash(directory/name) for name in sorted(names)}
    with tempfile.TemporaryDirectory(prefix="wp4-report-verification-") as temp:
        snapshot=Path(temp)
        for name in names: shutil.copyfile(directory/name,snapshot/name)
        representation={}
        for key in ("environment","data_manifest"):
            hashes={r[key+"_sha256"] for r in resources}
            if len(hashes)!=1: raise ValueError("inconsistent resource provenance: "+key)
            representation[key]=_restore_text(snapshot/(key+".json"),hashes.pop())
        verified=verify_directory(snapshot)
        report=build_comparison_report(verified)
    # Saved summary is optional; when present its numerical contents must agree.
    summary=directory/"comparison_summary.json"
    if summary.exists():
        saved=json.loads(summary.read_text(encoding="utf-8")); input_sha[summary.name]=file_hash(summary)
        for key in ("points","pareto_fronts","adapter_allocation","resource_axes"):
            if saved[key] != report[key]: raise ValueError("saved comparison summary differs: "+key)
    points=sorted(report["points"],key=lambda p:(-p["final_average_accuracy_mean"],p["variant"]))
    baseline=next(p for p in points if p["method"]=="sequential")
    differences=[]
    baseline_runs={r["seed"]:r for r in verified["verified_runs"] if r["method"]=="sequential"}
    for point in points:
        selected=[r for r in verified["verified_runs"] if r["variant"]==point["variant"]]
        values=[r["final_average_accuracy"]-baseline_runs[r["seed"]]["final_average_accuracy"] for r in selected]
        differences.append({"variant":point["variant"],"n_seeds":len(values),"accuracy_difference_vs_sft_mean_pp":statistics.mean(values),
                            "accuracy_difference_vs_sft_seed_sample_std_pp":statistics.stdev(values),
                            "forgetting_difference_vs_sft_mean_pp":point["average_forgetting_mean"]-baseline["average_forgetting_mean"]})
    return {"schema_version":1,"family":"wp4_measurement_closure","task_order":plan["runs"][0]["config"]["task_order"],
            "points":points,"paired_seed_differences":differences,"pareto_fronts":report["pareto_fronts"],
            "adapter_allocation":report["adapter_allocation"],"resource_axes":report["resource_axes"],
            "verified_runs_count":len(verified["verified_runs"]),"input_sha256":input_sha,"verification_representation":representation,
            "checkpoint_archive_verified":False,"limitations":report["limitations"]+[
                "One fixed order; first-task representation affects freezing/adapters. No universal best-method claim.",
                "Original checkpoints are absent from Git; final-model archive is not certified by this report.",
                "CRLF reconstruction is hash-verified in temporary copies; original result files remain untouched.",
                "Replay task-mean loss sum, shared BatchNorm and minibatch-gradient EWC are retained approximations; not causal explanations."]}


def markdown(report):
    lines=["# WP4 – lezárt mérési kör értelmezése", "",f"Ellenőrzött futások: {report['verified_runs_count']}. Sorrend: {' → '.join(report['task_order'])}.",
           "Átlag ± seed-mintaszórás; a rangsor megfigyelt eredmény, nem szignifikanciateszt.","",
           "| Változat | Accuracy (%) | Forgetting (pp) | Persistent payload (MiB) | Runner idő (s) |",
           "|---|---:|---:|---:|---:|"]
    for p in report["points"]:
        lines.append(f"| {p['variant']} | {p['final_average_accuracy_mean']:.2f} ± {p['final_average_accuracy_sample_std']:.2f} | "
                     f"{p['average_forgetting_mean']:.2f} ± {p['average_forgetting_sample_std']:.2f} | "
                     f"{p['persistent_tensor_bytes_mean']/2**20:.2f} | {p['measured_run_wall_seconds_mean']:.2f} ± {p['measured_run_wall_seconds_sample_std']:.2f} |")
    winner=report["points"][0]
    lines += ["",f"A legmagasabb megfigyelt átlagpontosság: {winner['variant']}. Ez a rögzített sorrendre és a meglévő implementációkra vonatkozik.",
              "", "## Negatív eredmények és kompromisszumok", ""]
    for row in report["paired_seed_differences"]:
        if row["variant"] != "sequential":
            lines.append(f"- {row['variant']}: accuracy-eltérés SFT-hez {row['accuracy_difference_vs_sft_mean_pp']:+.2f} ± "
                         f"{row['accuracy_difference_vs_sft_seed_sample_std_pp']:.2f} pp; forgetting-eltérés {row['forgetting_difference_vs_sft_mean_pp']:+.2f} pp.")
    lines += ["", "A kisebb forgetting önmagában nem jelent jobb tanulást: alacsonyabb saját-task pontosság mellett is előfordulhat. "
              "A freezing/adapter stabilitása az első taskon megszerzett, később fagyasztott reprezentációhoz kötött.",
              "", "## Erőforrás/performance Pareto-frontok", ""]
    lines += [f"- {axis}: {', '.join(variants)}" for axis,variants in report["pareto_fronts"].items()]
    allocation=report["adapter_allocation"]
    lines += ["",f"Adaptertöbblet: {allocation['adapter_parameters_total']:,} paraméter, "
              f"a backbone-hoz képest {allocation['parameter_growth_percent']:.2f}%. A taskmodulok előre allokáltak.",
              "", "## Értelmezési és archiválási korlátok", ""]
    lines += ["- "+line for line in report["limitations"]]
    lines += ["", "A loss/BatchNorm/Fisher diagnosztika lehetséges magyarázatokat ad, de új ablation nélkül nem bizonyítja azok hatását. "
              "A negatív eredményeket megőrizzük; a tesztpontosság nem használható a lezárt kör utólagos hangolására.",
              "A similarity és sorrendfüggés következő vizsgálata a WP5. Új WP4 tanítás ehhez a riporthoz nem történt.", ""]
    return "\n".join(lines)


def export(directory,output):
    report=analyze(directory);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_json(output/"measurement_report.json",report)
    write_csv(output/"paired_seed_differences.csv",report["paired_seed_differences"])
    with (output/"MERESI_ERTEKELÉS.md").open("x",encoding="utf-8",newline="\n") as stream: stream.write(markdown(report))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--results-dir",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path);args=parser.parse_args(argv)
    result=export(args.results_dir,args.output_dir);print("WP4 closure:",result["verified_runs_count"],"verified runs")


if __name__=="__main__":main()
