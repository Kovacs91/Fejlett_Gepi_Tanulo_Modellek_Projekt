"""Independent reference artifact validation, no torch/model import."""
import json
import math
from pathlib import Path
import re
import statistics
from wp4.data import file_hash
from wp4.parameters import validate_parameter_report
from .metrics import accuracy
from .references import validate_plan


def verify_references(directory, require_checkpoints=False):
    directory = Path(directory)
    plan = json.loads((directory/"plan.json").read_text(encoding="utf-8")); validate_plan(plan)
    data = json.loads((directory/"data_manifest.json").read_text(encoding="utf-8"))
    if set(data["datasets"]) != set(plan["config"]["task_order"]): raise ValueError("reference dataset identities differ")
    environment = json.loads((directory/"environment.json").read_text(encoding="utf-8"))
    records = []
    for identity in plan["records"]:
        path = directory/(identity["name"]+".json"); result = json.loads(path.read_text(encoding="utf-8"))
        if type(result.get("schema_version")) is not int or result.get("schema_version") != 1 or result.get("status") != "completed" or result["identity"] != identity or result["config_sha256"] != plan["config_sha256"]:
            raise ValueError("reference identity/config/completion differs")
        for name in ("environment", "data_manifest"):
            if result[name+"_sha256"] != file_hash(directory/(name+".json")): raise ValueError("reference provenance differs: "+name)
        if set(result["test_accuracy"]) != set(identity["tasks"]) or set(result["test_samples"]) != set(identity["tasks"]): raise ValueError("reference test tasks differ")
        for t, v in result["test_accuracy"].items():
            accuracy(v)
            if result["test_samples"][t] != data["datasets"][t]["split_counts"]["test"]: raise ValueError("reference test samples differ")
        validation_order = identity["tasks"] + [t for t in plan["config"]["task_order"] if t not in identity["tasks"]]
        validate_parameter_report(result["parameters"], validation_order)
        if result["parameters"]["seen_tasks"] != identity["tasks"]: raise ValueError("reference parameter phase differs")
        h = result["history"]; stop = result["early_stopping"]
        if identity["kind"] == "random_init":
            if h or stop is not None: raise ValueError("random-init reference must be untrained")
        else:
            if not h or len(h) > plan["config"]["epochs_per_task"] or [r["epoch"] for r in h] != list(range(1,len(h)+1)):
                raise ValueError("reference epoch history differs")
            best = float("inf"); best_epoch = None; bad = 0
            for row in h:
                values = row["validation_per_task"]
                if set(values) != set(identity["tasks"]): raise ValueError("reference validation tasks differ")
                losses = [v["loss"] for v in values.values()]
                if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v < 0 for v in losses): raise ValueError("invalid validation loss")
                for value in values.values(): accuracy(value["accuracy"])
                if (isinstance(row["validation_loss"],bool) or not isinstance(row["validation_loss"],(int,float)) or not math.isfinite(row["validation_loss"])
                    or abs(statistics.mean(losses)-row["validation_loss"]) > 1e-10) or type(row["optimizer_steps"]) is not int or row["optimizer_steps"] < 1:
                    raise ValueError("validation aggregate/optimizer steps differ")
                if bad >= plan["config"]["early_stopping"]["patience"]: raise ValueError("training continued after patience")
                if row["validation_loss"] < best-plan["config"]["early_stopping"]["min_delta"]:
                    best = row["validation_loss"]; best_epoch = row["epoch"]; bad = 0
                else: bad += 1
            expected_reason = "patience" if bad >= plan["config"]["early_stopping"]["patience"] else "max_epochs"
            if (not stop["restored_best_state"] or stop["criterion"] != "validation_loss" or stop["mode"] != "min"
                or stop["best_epoch"] != best_epoch or stop["best_validation_loss"] != best or stop["epochs_run"] != len(h)
                or stop["patience"] != plan["config"]["early_stopping"]["patience"] or stop["min_delta"] != plan["config"]["early_stopping"]["min_delta"]
                or stop["stop_reason"] != expected_reason or expected_reason == "max_epochs" and len(h) != plan["config"]["epochs_per_task"]):
                raise ValueError("reference early stopping differs")
        observed = result["observation"]; seconds = observed["measured_run_wall_seconds"]
        if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds < 0: raise ValueError("invalid reference timing")
        for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes", "process_lifetime_peak_rss_bytes"):
            value = observed[key]
            if value is not None and (type(value) is not int or value < 0): raise ValueError("invalid reference peak bytes")
            if key.startswith("cuda_") and ((environment["device"] == "cuda") != (value is not None)):
                raise ValueError("missing/invented reference CUDA observation")
        if environment["device"] == "cuda" and observed["cuda_peak_reserved_bytes"] < observed["cuda_peak_allocated_bytes"]:
            raise ValueError("reference CUDA reserved peak below allocated")
        checkpoint = directory/(identity["name"]+".pt"); present = checkpoint.is_file()
        if not isinstance(result["checkpoint_sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",result["checkpoint_sha256"]): raise ValueError("invalid checkpoint hash")
        if require_checkpoints and not present: raise ValueError("reference checkpoint missing")
        if present and file_hash(checkpoint) != result["checkpoint_sha256"]: raise ValueError("reference checkpoint hash differs")
        records.append({**result, "record_sha256": file_hash(path), "checkpoint_present": present})
    summary = []
    groups = {(r["identity"]["kind"],r["identity"]["model_family"],tuple(r["identity"]["tasks"])) for r in records}
    for kind, family, tasks in sorted(groups):
        selected = [r for r in records if (r["identity"]["kind"],r["identity"]["model_family"],tuple(r["identity"]["tasks"])) == (kind,family,tasks)]
        summary.append({"kind":kind,"model_family":family,"tasks":list(tasks),"seeds":plan["seeds"],"n":len(selected),
                        "accuracy_mean":statistics.mean(statistics.mean(r["test_accuracy"].values()) for r in selected),
                        "accuracy_sample_std":statistics.stdev(statistics.mean(r["test_accuracy"].values()) for r in selected)})
    return {"schema_version":1,"family":plan["family"],"config":plan["config"],"seeds":plan["seeds"],"records":records,
            "summary":summary,"checkpoint_archive_complete":all(r["checkpoint_present"] for r in records)}
