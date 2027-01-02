"""Verified WP5 research closure, with optional WP1–WP3 references; no training."""
import argparse
import json
from pathlib import Path
import statistics
from wp4.data import file_hash
from wp123.metrics import write_csv
from wp123.orders import analyze as analyze_orders, plot_order_curves
from .artifacts import write_json
from .final_analysis import analyze_final,plot_final


def adjacency_contrasts(report,plan):
    """Compare min/max adjacent distances within method using paired seed means.

    Tied orders are averaged within each seed. These are descriptive contrasts,
    not independent order replicates, significance tests or causal effects.
    """
    result=[]
    for kind in dict.fromkeys(r["distance_kind"] for r in report["order_summary"]):
        for method in plan["study"]["methods"]:
            points=[r for r in report["order_summary"] if r["distance_kind"]==kind and r["method"]==method]
            low=min(r["adjacent_distance_mean"] for r in points);high=max(r["adjacent_distance_mean"] for r in points)
            nearest=[r["order_name"] for r in points if abs(r["adjacent_distance_mean"]-low)<=1e-12]
            furthest=[r["order_name"] for r in points if abs(r["adjacent_distance_mean"]-high)<=1e-12]
            row={"distance_kind":kind,"method":method,"closest_orders":nearest,"furthest_orders":furthest,
                 "closest_adjacent_distance":low,"furthest_adjacent_distance":high,"n_seeds":len(plan["study"]["seeds"])}
            if high-low<=1e-12:
                row.update(closest_minus_furthest_forgetting_mean_pp=None,closest_minus_furthest_forgetting_seed_sample_std_pp=None,
                           interpretation="indeterminate_equal_distances")
            else:
                values=[]
                for seed in plan["study"]["seeds"]:
                    near=[r["average_forgetting"] for r in report["verified_runs"] if r["method"]==method and r["seed"]==seed and r["order_name"] in nearest]
                    far=[r["average_forgetting"] for r in report["verified_runs"] if r["method"]==method and r["seed"]==seed and r["order_name"] in furthest]
                    values.append(statistics.mean(near)-statistics.mean(far))
                mean=statistics.mean(values)
                row.update(closest_minus_furthest_forgetting_mean_pp=mean,closest_minus_furthest_forgetting_seed_sample_std_pp=statistics.stdev(values),
                           interpretation="less_forgetting_in_closest_observed_orders" if mean<0 else "more_forgetting_in_closest_observed_orders" if mean>0 else "no_observed_mean_difference")
            result.append(row)
    return result


def analyze(directory,references_dir=None,require_checkpoints=False):
    directory=Path(directory)
    final=analyze_final(directory,require_checkpoints=require_checkpoints)
    plan=json.loads((directory/"plan.json").read_text(encoding="utf-8"))
    # Strict WP5 resource/similarity checks above precede the raw order/reference report.
    reference_archive = None
    if references_dir is not None and require_checkpoints:
        from wp123.reference_verification import verify_references
        reference_archive = verify_references(references_dir, require_checkpoints=True)["checkpoint_archive_complete"]
    orders=analyze_orders(directory,references_dir,require_order_study=True)
    contrasts=adjacency_contrasts(final,plan)
    return {"schema_version":1,"family":"wp5_research_closure","similarity_analysis":final,"order_reference_analysis":orders,
            "adjacency_contrasts":contrasts,"best_observed_combination":max(orders["summary"],key=lambda r:r["final_average_accuracy_mean"]),
            "reference_checkpoint_archive_complete":reference_archive,"primary_distance":plan["study"]["similarity"]["primary"],
            "input_plan_sha256":file_hash(directory/"plan.json"),"reference_comparison_available":orders["reference_comparison_available"],
            "limitations":["Closest/furthest labels follow measured train-only distances; predefined order names are not assumed to prove similarity.",
                            "Paired seed means describe the observed fixed orders only; no causal or statistical-significance claim.",
                            "Task position, last task, task difficulty and frozen first-task representation remain confounded with order.",
                            "Similarity sampling uncertainty is not estimated by training seeds.",
                            "Future test results may describe observed winners, never tune hyperparameters or choose new training orders.",
                            "A report without references has no FWT/single/joint conclusions; missing checkpoints are disclosed."]}


def markdown(report):
    final=report["similarity_analysis"];orders=report["order_reference_analysis"]
    lines=["# WP5 – task similarity és sorrendérzékenység", "",
           f"Ellenőrzött futások: {len(final['verified_runs'])}. Primary similarity: {report['primary_distance']}.",
           "Az alábbi következtetések a mentett teljes mérésből származnak. A seed-szórás tanítási variabilitás, nem független sorrendismétlés.",
           "", "## Csökkenti-e a hasonló taskok közelsége a felejtést?", "",
           "A legkisebb és legnagyobb szomszédtávolságú sorrendcsoportot hasonlítjuk össze, seedenként párosítva. "
           "Negatív eltérés: kisebb forgetting a közelebbi taskokat tartalmazó megfigyelt sorrendekben. Ez nem oksági hatásbecslés.", ""]
    for row in report["adjacency_contrasts"]:
        mean=row["closest_minus_furthest_forgetting_mean_pp"]
        value="nem értelmezhető, a távolságok azonosak" if mean is None else f"{mean:+.2f} ± {row['closest_minus_furthest_forgetting_seed_sample_std_pp']:.2f} pp"
        lines.append(f"- {row['distance_kind']} / {row['method']}: {value}; közeli sorrendek: {', '.join(row['closest_orders'])}; távoli sorrendek: {', '.join(row['furthest_orders'])}.")
    lines += ["", "A Pearson/Spearman eredmények a JSON/CSV kimenetben leíró értékek. Konstans változó esetén null szerepel, "
              "nem kitalált nulla korreláció. Négy közös taskokat tartalmazó sorrendből nem állítunk szignifikáns kapcsolatot.",
              "", "## Módszerek több sorrend felett", "",
              "| Változat | Accuracy (%) | Forgetting (pp) | Megfigyelt accuracy-sorrendspan (pp) |", "|---|---:|---:|---:|"]
    for row in orders["cross_order_summary"]:
        lines.append(f"| {row['variant']} | {row['final_average_accuracy_mean']:.2f} ± {row['final_average_accuracy_seed_sample_std']:.2f} | "
                     f"{row['average_forgetting_mean']:.2f} ± {row['average_forgetting_seed_sample_std']:.2f} | {row['accuracy_order_span_pp']:.2f} |")
    winner=orders["cross_order_summary"][0]
    lines += ["",f"A vizsgált sorrendek felett legmagasabb átlagpontosságú változat: {winner['variant']}. "
              "Ez megfigyelt rangsor a rögzített protokollon; nem általános optimalitási vagy szignifikanciaállítás.",
              "", "## Referenciák és archiválás", ""]
    if report["reference_comparison_available"]:
        lines.append("A kompatibilis single/joint/random-init referenciák ellenőrzöttek. FWT, külön single learning gain és joint gap az order-summary táblában szerepel.")
    else: lines.append("Nincs csatolt végső referenciamérés: FWT/single/joint következtetés nem készül. A WP1–WP3 referenciafuttató eredménye később illeszthető.")
    lines.append("Checkpoint-archívum teljes: "+str(final["checkpoint_archive_complete"])+". A hiányzó checkpointok mellett a numerikus táblázatok ellenőrizhetők, a modellarchívum nem igazolt.")
    lines += ["", "## Korlátok és feltételes ajánlás", ""]
    lines += ["- "+line for line in report["limitations"]]
    lines += ["", "Az ajánlás a mért sorrendérzékenység és erőforrásigény figyelembevételével használható. "
              "A similarity önmagában nem ad garantált sorrendet; a first/last task és a freezing/adapter első-task hatását is közölni kell. "
              "A replay/EWC negatív eredményeit megőrizzük, javításuk csak külön, validation-alapú ablation lehet.", ""]
    return "\n".join(lines)


def export(directory,output,references_dir=None,require_checkpoints=False,plots=False):
    report=analyze(directory,references_dir,require_checkpoints)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_json(output/"research_closure.json",report)
    with (output/"KUTATASI_ERTEKELES.md").open("x",encoding="utf-8",newline="\n") as stream:stream.write(markdown(report))
    tables={"adjacency_contrasts":report["adjacency_contrasts"],
            "order_summary":report["order_reference_analysis"]["summary"],
            "cross_order_summary":report["order_reference_analysis"]["cross_order_summary"],
            "forgetting_curves":report["order_reference_analysis"]["curve_summary"],
            "descriptive_correlations":report["similarity_analysis"]["descriptive_correlations"]}
    for name,rows in tables.items():
        write_csv(output/(name+".csv"),[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in row.items()} for row in rows])
    if plots:
        plot_final(report["similarity_analysis"],output)
        target=output/"task_curves";target.mkdir();plot_order_curves(report["order_reference_analysis"],target)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--results-dir",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path);parser.add_argument("--references-dir",type=Path)
    parser.add_argument("--require-checkpoints",action="store_true");parser.add_argument("--plots",action="store_true")
    args=parser.parse_args(argv);report=export(args.results_dir,args.output_dir,args.references_dir,args.require_checkpoints,args.plots)
    print("WP5 closure:",len(report["similarity_analysis"]["verified_runs"]),"verified runs; references:",report["reference_comparison_available"])


if __name__=="__main__":main()
