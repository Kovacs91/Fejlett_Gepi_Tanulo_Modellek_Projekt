"""Complete WP4 continual-method grid; preview and validation use stdlib only."""
import copy
import json
from pathlib import Path

from .replay_budget import build_plan, config_digest, execute_plan

FAMILY = "wp4_method_comparison"
METHODS = ("sequential", "replay", "ewc", "freeze", "adapter")


def build_comparison_plan(config, budgets, seeds):
    replay = build_plan(config, budgets, seeds, scope="final research measurement")
    runs = []
    for seed in seeds:
        for method in METHODS:
            sizes = list(budgets) if method == "replay" else [max(budgets)]
            for size in sizes:
                cfg = copy.deepcopy(config);cfg["seed"] = seed;cfg["replay"]["buffer_total_size"] = size
                digest = config_digest(cfg)
                variant = f"replay_b{size}" if method == "replay" else method
                name = f"wp4_cmp_{variant}_cfg{digest[:12]}";stem = f"{name}_seed{seed}"
                runs.append({"method": method, "variant": variant, "seed": seed,
                             "buffer_total_size": size if method == "replay" else 0,
                             "experiment_name": name, "config_sha256": digest, "config": cfg,
                             "output_files": [stem + s for s in ("_R_matrix.csv", "_config.json", "_metrics.json", "_heatmap.png")]})
    return {"schema_version": 1, "scope": replay["scope"], "family": FAMILY, "runs": runs}


def validate_comparison_plan(plan):
    if plan.get("schema_version") != 1 or plan.get("family") != FAMILY or plan.get("scope") != "final research measurement":
        raise ValueError("invalid WP4 comparison schema/family/scope")
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("comparison plan requires runs")
    if any(r.get("method") not in METHODS for r in runs): raise ValueError("unknown comparison method")
    budgets = sorted({r["buffer_total_size"] for r in runs if r["method"] == "replay"})
    seeds = sorted({r["seed"] for r in runs})
    if not budgets: raise ValueError("comparison requires replay budgets")
    expected = build_comparison_plan(runs[0]["config"], budgets, seeds)
    # Compare by identity; ordering does not change the scientific protocol.
    def identity(r):return r["variant"], r["seed"]
    if len({identity(r) for r in runs}) != len(runs): raise ValueError("duplicate method/seed pair")
    if sorted(runs,key=identity) != sorted(expected["runs"],key=identity):
        raise ValueError("comparison grid incomplete or protocol/configuration altered")


def comparison_plan(root=None):
    from .train import final_plan
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    grid = json.loads((root / "configs/wp4_comparison_final.json").read_text(encoding="utf-8"))
    if set(grid) != {"schema_version", "methods", "buffer_sizes", "seeds"} or grid["schema_version"] != 1 or grid["methods"] != list(METHODS):
        raise ValueError("invalid comparison grid configuration")
    cfg = final_plan(root)["runs"][0]["config"]
    return build_comparison_plan(cfg, grid["buffer_sizes"], grid["seeds"])


def execute_comparison_plan(plan, output, runner, only_index=None):
    return execute_plan(plan, output, runner, single_reference=None, plan_validator=validate_comparison_plan, only_index=only_index)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print(json.dumps(comparison_plan(), indent=2, ensure_ascii=False))


if __name__ == "__main__":main()
