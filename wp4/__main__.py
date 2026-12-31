"""Print a replay-budget plan without importing ML libraries or running cells."""
import argparse
import ast
import copy
import json
from pathlib import Path

from .replay_budget import load_plan


def notebook_config(path):
    """Read only WP3 constants; reject executable expressions instead of eval."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    names = ("WP3_TASK_ORDER", "WP3_TASK_CLASSES", "WP3_CONFIG")
    values = {}

    def literal(node):
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError("unknown config reference: " + node.id)
            return copy.deepcopy(values[node.id])
        if isinstance(node, ast.Dict):
            return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.List):
            return [literal(item) for item in node.elts]
        return ast.literal_eval(node)

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                if target.id in values:
                    raise ValueError("duplicate notebook config: " + target.id)
                values[target.id] = literal(node.value)
    if set(values) != set(names):
        raise ValueError("missing WP3 notebook constants")
    return values["WP3_CONFIG"]


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=root / "main.ipynb")
    parser.add_argument("--grid", type=Path, default=root / "configs/wp4_replay_budget.json")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(notebook_config(args.notebook), args.grid)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        parser.error(str(error))
    print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
