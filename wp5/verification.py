"""Verify complete WP5 outputs from raw files; no model loading or training."""
import csv
import json
from pathlib import Path
from wp4.data import file_hash
from wp4.verification import verify_run
from .plan import validate_plan
from .similarity import validate_similarity


def read_matrix(directory, run):
    with (Path(directory) / run["output_files"][0]).open(encoding="utf-8",newline="") as stream:
        rows = list(csv.reader(stream))
    return [[float(v) for v in row[1:]] for row in rows[1:]]


def verify_directory(directory, require_checkpoints=False):
    directory = Path(directory)
    plan = json.loads((directory/"plan.json").read_text(encoding="utf-8")); validate_plan(plan)
    manifest = validate_similarity(directory/"similarity",plan)
    environment = json.loads((directory/"environment.json").read_text(encoding="utf-8"))
    if environment["similarity_manifest_sha256"] != file_hash(directory/"similarity/similarity_manifest.json"):
        raise ValueError("similarity snapshot provenance differs")
    data = json.loads((directory/"data_manifest.json").read_text(encoding="utf-8"))
    if set(data["datasets"]) != set(manifest["tasks"]): raise ValueError("training dataset identities differ")
    for task in manifest["tasks"]:
        if data["datasets"][task]["sha256"] != manifest["datasets"][task]["sha256"]:
            raise ValueError("similarity and training dataset hashes differ: " + task)
    verified = []
    for index, run in enumerate(plan["runs"],1):
        result = verify_run(directory,run)
        status = json.loads((directory/f"run{index:03d}_status.json").read_text(encoding="utf-8"))
        if status["seed"] != run["seed"] or status["order_name"] != run["order_name"] or status["method"] != run["method"]:
            raise ValueError("completed status identity differs")
        stem = run["experiment_name"] + f"_seed{run['seed']}"
        evaluation = json.loads((directory/(stem+"_reevaluation.json")).read_text(encoding="utf-8"))
        matrix = read_matrix(directory,run); tasks=run["config"]["task_order"]
        from .analysis import finite
        if set(evaluation["final_test_accuracy"]) != set(tasks) or any(
            abs(finite(evaluation["final_test_accuracy"][t],"reevaluation accuracy")-matrix[-1][j]) > 0.0002 for j,t in enumerate(tasks)):
            raise ValueError("final re-evaluation differs from matrix")
        import re
        if not isinstance(evaluation.get("checkpoint_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", evaluation["checkpoint_sha256"]):
            raise ValueError("invalid checkpoint hash")
        path = directory/(stem+"_final.pt"); present=path.is_file()
        if require_checkpoints and not present: raise ValueError("final checkpoint missing")
        if present and file_hash(path) != evaluation["checkpoint_sha256"]: raise ValueError("checkpoint hash differs")
        verified.append({**result,"order_name":run["order_name"],"experiment_name":run["experiment_name"],
                         "checkpoint_present":present,"checkpoint_sha256":evaluation["checkpoint_sha256"]})
    return {"schema_version":1,"family":plan["family"],"scope":plan["scope"],"verified_runs":verified,
            "checkpoint_archive_complete":all(r["checkpoint_present"] for r in verified)}
