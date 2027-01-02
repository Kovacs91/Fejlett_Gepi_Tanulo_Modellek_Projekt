"""Unattended, isolated final WP1–WP5 execution. CLI defaults to preview."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from wp5.artifacts import write_json

ROOT = Path(__file__).resolve().parent
REQUIRED_REPORTS = ("wp4_interpretation", "wp4_resources", "wp4_curves_references", "wp5_research")


def build_plan():
    from wp123.references import reference_plan
    from wp4.comparison_plan import comparison_plan
    from wp5.plan import final_plan
    references=reference_plan();wp4=comparison_plan(ROOT);wp5=final_plan(ROOT)
    jobs=[]
    for phase,records in (("references",references["records"]),("wp4",wp4["runs"]),("wp5",wp5["runs"])):
        for index,record in enumerate(records,1):
            jobs.append({"id":f"{phase}_{index:03d}","phase":phase,"index":index,"seed":record["seed"],
                         "description":record.get("kind",record.get("variant",record.get("method")))})
    return {"schema_version":1,"references":references,"wp4":wp4,"wp5":wp5,"jobs":jobs,
            "training_jobs":sum(r["kind"]!="random_init" for r in references["records"])+len(wp4["runs"])+len(wp5["runs"]),
            "random_init_jobs":sum(r["kind"]=="random_init" for r in references["records"])}


def source_inventory():
    files=[ROOT/"overnight.py",*sorted(ROOT.glob("*.ipynb")),*sorted(ROOT.glob("requirements*.txt")),
           *sorted((ROOT/"configs").glob("*.json"))]
    for folder in ("wp4","wp5","wp123"):files.extend(sorted((ROOT/folder).glob("*.py")))
    inventory={}
    for p in files:
        content=p.read_bytes()
        if p.suffix==".ipynb":
            # Jupyter autosaves outputs/execution counts while Run All is running.
            # Only executable/authored cell content is a source dependency.
            nb=json.loads(content)
            content=json.dumps([{"cell_type":c["cell_type"],"source":"".join(c["source"])}
                                for c in nb["cells"]],ensure_ascii=False,sort_keys=True).encode("utf-8")
        inventory[p.relative_to(ROOT).as_posix()]=hashlib.sha256(content).hexdigest()
    return inventory


def check_sources(expected):
    if source_inventory()!=expected:raise ValueError("project source/configuration changed during the session; no further training admitted")


class WorkerLaunchError(OSError):
    """No worker process was created; safe to try another independent job."""


def run_process(argv,log_path,timeout_seconds,env=None):
    """No stdin, bounded wait, kill and reap before another worker can start."""
    options={"cwd":ROOT,"env":env,"stdin":subprocess.DEVNULL,"stderr":subprocess.STDOUT}
    if os.name=="nt":options["creationflags"]=subprocess.CREATE_NEW_PROCESS_GROUP
    else:options["start_new_session"]=True
    started=time.perf_counter();timed_out=False
    with Path(log_path).open("xb") as stream:
        try:process=subprocess.Popen(argv,stdout=stream,**options)
        except OSError as error:raise WorkerLaunchError(str(error)) from error
        try:returncode=process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out=True
            if os.name=="nt":
                try:
                    killed=subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30,check=False)
                except (OSError,subprocess.TimeoutExpired):
                    if process.poll() is None: process.kill()
                    process.wait(timeout=30)
                    # Cannot establish that descendants were stopped: stop admission.
                    raise RuntimeError("could not terminate worker process tree")
                if killed.returncode != 0:
                    if process.poll() is None:process.kill()
                    process.wait(timeout=30)
                    raise RuntimeError("worker tree termination was not confirmed")
            else:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            returncode=process.wait(timeout=30)
        except BaseException:
            process.kill();process.wait(timeout=30);raise
    return {"returncode":returncode,"timed_out":timed_out,"wall_seconds":time.perf_counter()-started}


def _worker_environment():
    env=os.environ.copy()
    env.update(MPLBACKEND="Agg",PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8",PYTHONUTF8="1",PYTHONHASHSEED="0",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return env


def _invoke(session,phase,index,payload,data_root,threads,timeout,log,allow_downloads=True):
    argv=[sys.executable,"-B","-m","overnight","--worker",phase,"--index",str(index),
          "--session",str(session),"--output",str(payload),"--data-root",str(data_root),"--threads",str(threads)]
    if allow_downloads:argv.append("--allow-downloads")
    return run_process(argv,log,timeout,_worker_environment())


def _preflight(data_root,threads,allow_downloads):
    from wp4.cuda import preflight
    from wp4.data import audit_data,bind_data_root,file_hash
    from wp4.runtime import load_runtime
    from medmnist import INFO
    import medmnist
    if sys.version_info[:2]!=(3,12):raise ValueError("select the project's Python 3.12 RTX kernel")
    hardware=preflight();plan=build_plan();tasks=plan["wp5"]["base_config"]["task_order"]
    data_root=Path(data_root);data_root.mkdir(parents=True,exist_ok=True)
    for task in tasks:
        path=data_root/(task+".npz");info=INFO[task]
        if path.exists():
            if file_hash(path,"md5")!=info["MD5"]:raise ValueError("existing dataset checksum differs; preserved: "+str(path))
        elif allow_downloads:
            dataset=getattr(medmnist,info["python_class"])(root=str(data_root),split="train",download=True,size=28,as_rgb=True)
            del dataset
        else:raise FileNotFoundError("missing official local dataset: "+str(path))
    runtime=load_runtime(data_root,all_methods=True);runtime["torch"].set_num_threads(threads)
    bind_data_root(runtime,data_root,download=False)
    data=audit_data(runtime,tasks,data_root,plan["wp5"]["base_config"]["batch_size"])
    return {"hardware":hardware,"data":data}


def worker(phase,index,session,output,data_root,threads,allow_downloads):
    session=Path(session);output=Path(output)
    check_sources(json.loads((session/"source.json").read_text(encoding="utf-8")))
    plan=json.loads((session/"session_plan.json").read_text(encoding="utf-8"))
    if phase=="preflight":
        result=_preflight(data_root,threads,allow_downloads);write_json(output,result);return
    if phase=="similarity":
        from wp5.similarity import measure
        spec=plan["wp5"]["study"]["similarity"]
        measure(plan["wp5"]["base_config"]["task_order"],data_root,output,spec["samples_per_task"],spec["seed"],device="cuda",threads=threads)
        check_sources(json.loads((session/"source.json").read_text(encoding="utf-8")))
        return
    if phase=="references":
        from wp123.references import run_references
        run_references(plan[phase],output,data_root,device="cuda",threads=threads,only_index=index)
    elif phase=="wp4":
        from wp4.train import run_final
        run_final(plan[phase],output,data_root,device="cuda",threads=threads,download=False,only_index=index)
    elif phase=="wp5":
        from wp5.train import run_final
        run_final(plan[phase],output,data_root,session/"similarity",device="cuda",threads=threads,download=False,only_index=index)
    else:raise ValueError("unknown worker phase")
    check_sources(json.loads((session/"source.json").read_text(encoding="utf-8")))


def _copy_new(source,target):
    if target.exists():raise FileExistsError("collector must never overwrite an artifact: "+str(target))
    # Same-volume hardlink keeps full model archives without duplicating every checkpoint.
    if source.suffix==".pt":
        try:os.link(source,target);return
        except OSError:pass
    shutil.copyfile(source,target)


def collect_phase(session,phase,successful):
    from wp4.data import file_hash
    session=Path(session);plan=json.loads((session/"session_plan.json").read_text(encoding="utf-8"))
    expected=[j for j in plan["jobs"] if j["phase"]==phase]
    jobs=[j for j in successful if j["phase"]==phase]
    if {j["id"] for j in jobs}!={j["id"] for j in expected} or len(jobs)!=len(expected):
        return {"status":"incomplete","missing_jobs":sorted({j["id"] for j in expected}-{j["id"] for j in jobs})}
    target=session/(phase+"_complete");target.mkdir(exist_ok=False)
    common=None
    for job in sorted(jobs,key=lambda j:j["index"]):
        payload=Path(job["payload"])
        measured={name:(payload/name).read_bytes() for name in ("plan.json","environment.json","data_manifest.json")}
        if common is None:
            common=measured
            for name in common:_copy_new(payload/name,target/name)
        elif measured!=common:raise ValueError("worker plan/environment/data differs; not merged: "+job["id"])
        if phase=="references":
            record=plan[phase]["records"][job["index"]-1];names=[record["name"]+".json",record["name"]+".pt"]
        else:
            run=plan[phase]["runs"][job["index"]-1];stem=run["experiment_name"]+f"_seed{run['seed']}"
            names=[*run["output_files"],stem+"_resources.json",stem+"_reevaluation.json",stem+"_final.pt",f"run{job['index']:03d}_status.json"]
            evaluation=json.loads((payload/(stem+"_reevaluation.json")).read_text(encoding="utf-8"))
            if file_hash(payload/(stem+"_final.pt"))!=evaluation["checkpoint_sha256"]:raise ValueError("worker checkpoint hash differs")
        for name in names:_copy_new(payload/name,target/name)
    if phase=="wp5":shutil.copytree(session/"similarity",target/"similarity")
    if phase=="references":
        from wp123.reference_verification import verify_references
        verified=verify_references(target,require_checkpoints=True)
    elif phase=="wp4":
        from wp4.verification import verify_directory
        verified=verify_directory(target)
        from wp123.metrics import accuracy,read_matrix
        for run in plan[phase]["runs"]:
            stem=run["experiment_name"]+f"_seed{run['seed']}"
            evaluation=json.loads((target/(stem+"_reevaluation.json")).read_text(encoding="utf-8"))
            tasks,matrix=read_matrix(target/run["output_files"][0])
            if set(evaluation["final_test_accuracy"])!=set(tasks) or any(abs(accuracy(evaluation["final_test_accuracy"][t])-matrix[-1][i])>.0002 for i,t in enumerate(tasks)):
                raise ValueError("WP4 final re-evaluation differs")
    else:
        from wp5.verification import verify_directory
        verified=verify_directory(target,require_checkpoints=True)
    write_json(target/"verification.json",verified)
    return {"status":"completed","directory":str(target)}


def create_reports(session,phases):
    session=Path(session);reports={}
    references=Path(phases["references"]["directory"]) if phases["references"]["status"]=="completed" else None
    actions=[]
    if phases["wp4"]["status"]=="completed":
        directory=Path(phases["wp4"]["directory"])
        from wp4.measurement_report import export as wp4_report
        from wp4.comparison_plots import export_comparison
        from wp123.orders import export as order_report
        actions += [("wp4_interpretation",lambda:wp4_report(directory,session/"wp4_report")),
                    ("wp4_resources",lambda:export_comparison(directory,session/"wp4_resources",plots=True)),
                    ("wp4_curves_references",lambda:order_report(directory,session/"wp4_curves_references",references,require_order_study=False,plots=True))]
    if phases["wp5"]["status"]=="completed":
        from wp5.closing_report import export as wp5_report
        target=Path(phases["wp5"]["directory"])
        actions.append(("wp5_research",lambda:wp5_report(target,session/"wp5_report",references,require_checkpoints=True,plots=True)))
    for name,action in actions:
        try:action();reports[name]={"status":"completed","directory":str(session/name.replace("wp4_interpretation","wp4_report").replace("wp5_research","wp5_report"))}
        except Exception as error:reports[name]={"status":"failed","error":str(error),"traceback":traceback.format_exc()}
    return reports


def run_suite(output=None,data_root=None,threads=6,max_attempts=2,job_timeout_seconds=7200,allow_downloads=True,min_free_gib=20):
    if any(type(v) is not int or v<1 for v in (threads,max_attempts,job_timeout_seconds)) or not 1<=max_attempts<=3:
        raise ValueError("positive threads/timeout and 1..3 attempts required")
    if isinstance(min_free_gib,bool) or not isinstance(min_free_gib,(int,float)) or (not math.isfinite(min_free_gib) or min_free_gib<0):raise ValueError("invalid minimum disk space")
    started=time.perf_counter()
    plan=build_plan();stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    session=Path(output).resolve() if output is not None else ROOT/"results"/("full_research_"+stamp+"_"+uuid.uuid4().hex[:8])
    if session.exists():raise FileExistsError("a new session directory is required")
    session.mkdir(parents=True,exist_ok=False);data_root=Path(data_root).resolve() if data_root else ROOT/"data/medmnist"
    write_json(session/"session_plan.json",plan);sources=source_inventory();write_json(session/"source.json",sources)
    state={"schema_version":1,"status":"running","session":str(session),"training_jobs":plan["training_jobs"],"jobs":[],"phases":{},"reports":{}}
    try:
        if shutil.disk_usage(session).free<min_free_gib*2**30:raise RuntimeError(f"at least {min_free_gib} GiB free space required before training")
        bootstrap=_invoke(session,"preflight",0,session/"preflight.json",data_root,threads,3600,session/"preflight.log",allow_downloads)
        write_json(session/"preflight_process.json",bootstrap)
        if bootstrap["returncode"]!=0 or bootstrap["timed_out"]:raise RuntimeError("CUDA/data preflight failed; see preflight.log")
        check_sources(sources)
        similarity=_invoke(session,"similarity",0,session/"similarity",data_root,threads,3600,session/"similarity.log",False)
        write_json(session/"similarity_process.json",similarity)
        similarity_ok=similarity["returncode"]==0 and not similarity["timed_out"]
        successful=[]
        for number,job in enumerate(plan["jobs"],1):
            check_sources(sources)
            if job["phase"]=="wp5" and not similarity_ok:
                state["jobs"].append({**job,"status":"skipped","reason":"similarity failed"});continue
            result={**job,"status":"failed","attempts":[]}
            for attempt in range(1,max_attempts+1):
                folder=session/(job["id"]+f"_attempt{attempt}");folder.mkdir(exist_ok=False);payload=folder/"output"
                print(f"[{number}/{len(plan['jobs'])}] {job['id']} seed={job['seed']} attempt={attempt}",flush=True)
                try:
                    process=_invoke(session,job["phase"],job["index"],payload,data_root,threads,job_timeout_seconds,folder/"worker.log",False)
                except WorkerLaunchError as error:
                    # Launch failure: no child was admitted. Other independent jobs may continue.
                    process={"returncode":None,"timed_out":False,"launch_error":str(error)}
                process.update(attempt=attempt,payload=str(payload));write_json(folder/"process.json",process);result["attempts"].append(process)
                if process["returncode"]==0 and not process["timed_out"]:
                    result.update(status="worker_succeeded_pending_validation",payload=str(payload));successful.append(result);break
            state["jobs"].append(result)
            # Separate immutable progress snapshots; never rewrite original run artifacts.
            write_json(session/f"progress_{number:03d}.json",{"completed_workers":len(successful),"processed":number,"job":result})
        for phase in ("references","wp4","wp5"):
            try:state["phases"][phase]=collect_phase(session,phase,successful)
            except Exception as error:state["phases"][phase]={"status":"failed","error":str(error),"traceback":traceback.format_exc()}
        state["reports"]=create_reports(session,state["phases"])
        check_sources(sources)
        state["status"]="completed" if all(p["status"]=="completed" for p in state["phases"].values()) and set(state["reports"])==set(REQUIRED_REPORTS) and all(r["status"]=="completed" for r in state["reports"].values()) else "incomplete"
    except Exception as error:
        state.update(status="failed",error=str(error),traceback=traceback.format_exc())
    except KeyboardInterrupt:
        state.update(status="interrupted");write_json(session/"session_result.json",state);raise
    state["session_wall_seconds"]=time.perf_counter()-started
    state["attempt_worker_wall_seconds"]=sum(a.get("wall_seconds",0) for j in state["jobs"] for a in j.get("attempts",[]))
    write_json(session/"session_result.json",state)
    summary=["# Teljes kutatási futás", "", "Állapot: **"+state["status"]+"**", "",
             "A részletes, géppel olvasható eredmény: session_result.json.",
             "A worker.log fájlok tartalmazzák az egyes kísérletek kimenetét.", ""]
    for job in state["jobs"]:
        if job["status"] != "worker_succeeded_pending_validation":summary.append("- "+job["id"]+": "+job["status"])
    for phase,result in state["phases"].items():summary.append("- "+phase+": "+result["status"])
    for report,result in state["reports"].items():summary.append("- "+report+": "+result["status"])
    if "error" in state:summary.extend(["",state["error"]])
    with (session/"OSSZEFOGLALO.md").open("x",encoding="utf-8",newline="\n") as stream:stream.write("\n".join(summary)+"\n")
    print("SESSION",state["status"],session,flush=True)
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true")
    parser.add_argument("--worker",choices=("preflight","similarity","references","wp4","wp5"));parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--session",type=Path);parser.add_argument("--output",type=Path);parser.add_argument("--data-root",type=Path,default=ROOT/"data/medmnist")
    parser.add_argument("--threads",type=int,default=6);parser.add_argument("--allow-downloads",action="store_true")
    args=parser.parse_args(argv)
    if args.worker:
        if args.session is None or args.output is None:parser.error("worker requires session/output")
        worker(args.worker,args.index,args.session,args.output,args.data_root,args.threads,args.allow_downloads)
    elif args.run:run_suite(args.output,args.data_root,args.threads,allow_downloads=True)
    else:print(json.dumps(build_plan(),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
