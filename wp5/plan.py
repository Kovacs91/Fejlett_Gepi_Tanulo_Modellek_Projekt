"""Fixed, predeclared WP5 orders/methods/seeds; no ML imports or test-based selection."""
import copy
import json
from pathlib import Path
import re
from wp4.__main__ import notebook_config
from wp4.replay_budget import build_plan as replay_plan, config_digest

METHODS = ("sequential", "replay", "ewc", "freeze", "adapter")
FAMILY = "wp5_order_similarity"


def build_plan(base, study):
    if set(study) != {"schema_version", "methods", "seeds", "orders", "buffer_total_size", "similarity"} or type(study["schema_version"]) is not int or study["schema_version"] != 1:
        raise ValueError("invalid WP5 study schema")
    if study["methods"] != list(METHODS):
        raise ValueError("WP5 retains all five existing methods")
    tasks = base["task_order"]
    if set(base["task_classes"]) != set(tasks): raise ValueError("task classes must match canonical tasks")
    orders = study["orders"]
    if not isinstance(orders, dict) or len(orders) < 3:
        raise ValueError("at least three predefined orders are required")
    for name, order in orders.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or not isinstance(order, list) or len(order) != len(tasks) or set(order) != set(tasks):
            raise ValueError("invalid order identity/permutation: " + str(name))
    if len({tuple(o) for o in orders.values()}) != len(orders): raise ValueError("orders must be distinct")
    spec = study["similarity"]
    if set(spec) != {"samples_per_task", "seed", "primary"} or spec["primary"] != "pixel_wasserstein":
        raise ValueError("invalid similarity protocol")
    if type(spec["samples_per_task"]) is not int or spec["samples_per_task"] < 1 or type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32:
        raise ValueError("invalid similarity sample count/seed")
    # Reuse the accepted max10/patience3, complete evaluation and seed validation.
    replay_plan(base, [study["buffer_total_size"]], study["seeds"], scope="final research measurement")
    runs = []
    for order_name, order in orders.items():
        for seed in study["seeds"]:
            for method in study["methods"]:
                cfg = copy.deepcopy(base); cfg["task_order"] = list(order); cfg["seed"] = seed
                cfg["replay"]["buffer_total_size"] = study["buffer_total_size"]
                digest = config_digest(cfg)
                name = f"wp5_{order_name}_{method}_cfg{digest[:12]}"; stem = name + f"_seed{seed}"
                runs.append({"method":method,"variant":method,"order_name":order_name,"seed":seed,
                             "buffer_total_size":study["buffer_total_size"] if method == "replay" else 0,
                             "experiment_name":name,"config_sha256":digest,"config":cfg,
                             "output_files":[stem+s for s in ("_R_matrix.csv","_config.json","_metrics.json","_heatmap.png")]})
    return {"schema_version":1,"family":FAMILY,"scope":"final research measurement",
            "base_config":copy.deepcopy(base),"study":copy.deepcopy(study),"runs":runs,
            "limitations":["Existing replay and minibatch-gradient EWC approximations are retained; see diagnostics.",
                           "No final single-task/joint references or FWT ranking in this WP5 grid.",
                           "Orders are fixed before this new measurement, not selected from its test results."]}


def validate_plan(plan):
    if plan != build_plan(plan["base_config"], plan["study"]):
        raise ValueError("WP5 plan grid/protocol/identity was altered")


def final_plan(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    base = notebook_config(root / "main.ipynb")
    base.update(json.loads((root / "configs/wp4_final_protocol.json").read_text(encoding="utf-8")))
    study = json.loads((root / "configs/wp5_protocol.json").read_text(encoding="utf-8"))
    return build_plan(base, study)
