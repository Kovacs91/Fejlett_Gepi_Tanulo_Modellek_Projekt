"""Same-protocol method/resource tables and Pareto fronts from saved runs only."""
import json
import statistics
from pathlib import Path

from .comparison_plan import FAMILY, METHODS, validate_comparison_plan
from .data import file_hash
from .parameters import validate_parameter_report
from .resources import _number
from .verification import verify_directory


def pareto_variants(points, field):
    selected=[]
    for point in points:
        if not any(other["final_average_accuracy_mean"] >= point["final_average_accuracy_mean"]
                   and other[field] <= point[field]
                   and (other["final_average_accuracy_mean"] > point["final_average_accuracy_mean"] or other[field] < point[field])
                   for other in points):selected.append(point["variant"])
    return sorted(selected)


def build_comparison_report(verified):
    if verified.get("family") != FAMILY or verified.get("scope") != "final research measurement":
        raise ValueError("complete same-protocol WP4 method comparison required; no pilot or legacy mixing")
    runs=verified["verified_runs"];groups={};pairs=set()
    if not runs or {r["method"] for r in runs} != set(METHODS):raise ValueError("missing comparison methods")
    measures=("final_average_accuracy","backward_transfer","average_forgetting","measured_run_wall_seconds",
              "persistent_tensor_bytes","total_parameters","extra_adapter_parameters","parameter_growth_percent")
    for r in runs:
        identity=(r["variant"],r["seed"])
        if identity in pairs:raise ValueError("duplicate variant/seed pair")
        pairs.add(identity)
        for key in measures:
            bounds=(0,100) if key=="final_average_accuracy" else (-100,100) if key in ("backward_transfer","average_forgetting") else (0,None)
            _number(r[key],key,*bounds)
        groups.setdefault(r["variant"],[]).append(r)
    seeds={tuple(sorted(r["seed"] for r in group)) for group in groups.values()}
    if len(seeds)!=1 or len(next(iter(seeds)))<3:raise ValueError("every variant needs the same three or more seeds")
    points=[]
    optional=("cuda_peak_allocated_bytes","cuda_peak_reserved_bytes","process_lifetime_peak_rss_bytes")
    for variant,group in sorted(groups.items()):
        if len({r["method"] for r in group}) != 1:raise ValueError("variant method differs")
        if len({(r["total_parameters"],r["extra_adapter_parameters"]) for r in group}) != 1:raise ValueError("architecture varies across seeds")
        p={"variant":variant,"method":group[0]["method"],"buffer_total_size":group[0]["buffer_total_size"],
           "seeds":sorted(r["seed"] for r in group),"n":len(group)}
        for key in (*measures,*optional):
            values=[r[key] for r in group]
            if key == "process_lifetime_peak_rss_bytes":p["process_lifetime_peak_rss_available_n"]=sum(v is not None for v in values)
            if any(v is None for v in values):
                if key != "process_lifetime_peak_rss_bytes" and not all(v is None for v in values):
                    raise ValueError("partial unknown observation: "+key)
                p[key+"_mean"]=p[key+"_sample_std"]=None
            else:
                for v in values:_number(v,key,0 if key in optional else None)
                p[key+"_mean"]=statistics.mean(values);p[key+"_sample_std"]=statistics.stdev(values)
        points.append(p)
    axes={"persistent_tensors":"persistent_tensor_bytes_mean","allocated_model_parameters":"total_parameters_mean",
          "observed_wall_time":"measured_run_wall_seconds_mean"}
    gpu=[p["cuda_peak_allocated_bytes_mean"] for p in points]
    if any(v is None for v in gpu) and not all(v is None for v in gpu):raise ValueError("mixed CUDA/non-CUDA comparisons forbidden")
    if all(v is not None for v in gpu):axes["cuda_peak_allocated"]="cuda_peak_allocated_bytes_mean"
    fronts={name:pareto_variants(points,field) for name,field in axes.items()}
    for p in points:
        for name,front in fronts.items():p["pareto_"+name]=p["variant"] in front
    adapter=next(r for r in runs if r["method"]=="adapter")["parameters"]
    for r in runs:
        if r["method"]=="adapter" and r["parameters"]["adapter_parameters_per_task"]!=adapter["adapter_parameters_per_task"]:
            raise ValueError("adapter allocation varies across seeds")
    return {"schema_version":1,"scope":verified["scope"],"family":FAMILY,"points":points,"pareto_fronts":fronts,
            "adapter_allocation":adapter,"verified_runs":runs,
            "resource_axes":{name:{"field":field,"unit":"parameters" if name=="allocated_model_parameters" else "seconds" if name=="observed_wall_time" else "bytes"} for name,field in axes.items()},
            "limitations":["Persistent tensor payload = model parameters + model buffers + replay payload + EWC Fisher/reference tensors; excludes optimizer, gradients, activations, Python and dataset cache.",
                           "CUDA peaks include runtime allocations and activations; allocator-reserved memory is recorded separately.",
                           "RSS is process-lifetime high water, not resettable per-run; never used for Pareto ranking.",
                           "Means and seed sample SD describe variation; Pareto membership is not statistical significance.",
                           "No test-driven hyperparameter selection, cross-order ranking, joint upper-reference comparison or reference-based FWT."]}


def analyze_comparison(directory):
    directory=Path(directory).resolve()
    plan=json.loads((directory/"plan.json").read_text(encoding="utf-8"));validate_comparison_plan(plan)
    report=build_comparison_report(verify_directory(directory))
    report["task_order"]=plan["runs"][0]["config"]["task_order"]
    report["input_plan_sha256"]=file_hash(directory/"plan.json")
    report["environment_sha256"]=file_hash(directory/"environment.json")
    report["data_manifest_sha256"]=file_hash(directory/"data_manifest.json")
    return report


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--no-plots",action="store_true");args=parser.parse_args(argv)
    from .comparison_plots import export_comparison
    try:report=export_comparison(args.results_dir,args.output_dir,plots=not args.no_plots)
    except (ValueError,OSError,ImportError,KeyError) as error:parser.exit(1,"WP4 comparison rejected: "+str(error)+"\n")
    print("Verified full WP4 comparison:",args.output_dir.resolve());print(json.dumps(report["pareto_fronts"],indent=2))


if __name__=="__main__":main()
