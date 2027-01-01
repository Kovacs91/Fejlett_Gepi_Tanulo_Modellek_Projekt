"""Publication exports for the complete WP4 suite; no model or training imports."""
import os
from pathlib import Path
import tempfile

from .comparison_resources import analyze_comparison
from .resources import save_tables


def make_comparison_figures(report):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    points=report["points"]
    figure=Figure(figsize=(12,9));FigureCanvasAgg(figure)
    axes=figure.subplots(2,2).ravel()
    figure.subplots_adjust(left=.09,right=.98,bottom=.18,top=.91,hspace=.35,wspace=.28)
    specifications=(("persistent_tensors","persistent_tensor_bytes",1024**2,"Persistent tensor storage (MiB)"),
                    ("allocated_model_parameters","total_parameters",1e6,"Allocated model parameters (millions)"),
                    ("observed_wall_time","measured_run_wall_seconds",1,"Observed runner wall time (seconds)"),
                    ("cuda_peak_allocated","cuda_peak_allocated_bytes",1024**2,"CUDA peak allocated (MiB)"))
    colors=("#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#333333")
    markers=("o","s","^","D","v","P","X")
    for axis,(name,field,scale,label) in zip(axes,specifications):
        if name not in report["pareto_fronts"]:
            axis.axis("off");axis.text(.5,.5,"CUDA peak unavailable\nNo value imputed",ha="center",va="center",transform=axis.transAxes)
            continue
        for i,p in enumerate(points):
            axis.errorbar(p[field+"_mean"]/scale,p["final_average_accuracy_mean"],
                          xerr=p[field+"_sample_std"]/scale,yerr=p["final_average_accuracy_sample_std"],
                          fmt=markers[i%len(markers)],color=colors[i%len(colors)],capsize=3,markersize=6,label=p["variant"])
        front=sorted((p for p in points if p["variant"] in report["pareto_fronts"][name]),key=lambda p:p[field+"_mean"])
        axis.plot([p[field+"_mean"]/scale for p in front],[p["final_average_accuracy_mean"] for p in front],
                  "--",color="#777777",label="Nondominated means")
        axis.set_xlabel(label);axis.set_ylabel("Final average test accuracy (%)")
        axis.grid(True,alpha=.25);axis.margins(x=.12,y=.2)
    handles,labels=axes[0].get_legend_handles_labels();figure.legend(handles,labels,loc="lower center",ncol=4,fontsize=9,bbox_to_anchor=(.5,.035))
    figure.suptitle("WP4 continual methods: mean ± seed sample SD (fixed task order)",fontsize=13)
    allocation=report["adapter_allocation"];tasks=report["task_order"]
    second=Figure(figsize=(9,4.5),constrained_layout=True);FigureCanvasAgg(second);axis=second.subplots()
    seen=[];count=0
    for task in tasks:count+=allocation["adapter_parameters_per_task"][task];seen.append(count)
    axis.plot(range(1,len(tasks)+1),[allocation["adapter_parameters_total"]]*len(tasks),"s--",label="All allocated task adapters")
    axis.plot(range(1,len(tasks)+1),seen,"o-",label="Seen-task adapters (descriptive)")
    axis.set_xticks(range(1,len(tasks)+1),tasks,rotation=20,ha="right")
    axis.set_ylabel("Adapter parameters");axis.set_xlabel("Task phase")
    axis.set_title("Adapter allocation is upfront; allocated growth/backbone = " + format(allocation["parameter_growth_percent"],".2f") + "%")
    axis.grid(True,alpha=.25);axis.legend(loc="best",fontsize=9)
    return {"method_accuracy_resource_pareto":figure,"adapter_parameter_allocation":second}


def export_comparison(directory,output,plots=True):
    directory,output=Path(directory).resolve(),Path(output).resolve()
    if output==directory or directory in output.parents:raise ValueError("analysis output must be outside the original run directory")
    if output.exists():raise FileExistsError("a new analysis output directory is required")
    report=analyze_comparison(directory);figures={}
    with tempfile.TemporaryDirectory(prefix="wp4-comparison-plot-") as cache:
        previous=os.environ.get("MPLCONFIGDIR");os.environ["MPLCONFIGDIR"]=cache
        try:
            if plots:figures=make_comparison_figures(report)
            save_tables(report,output)
            for name,figure in figures.items():
                for extension in ("png","svg"):
                    with (output/(name+"."+extension)).open("xb") as stream:figure.savefig(stream,format=extension,dpi=300)
        finally:
            for figure in figures.values():figure.clear()
            if previous is None:os.environ.pop("MPLCONFIGDIR",None)
            else:os.environ["MPLCONFIGDIR"]=previous
    return report
