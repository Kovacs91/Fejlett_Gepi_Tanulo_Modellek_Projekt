"""Load selected notebook definitions, never its experiment-launching cells."""
import ast
import json
from pathlib import Path

from .__main__ import notebook_config

DEFINITIONS = (
    "set_seed", "save_publication_matrix", "compute_and_save_cl_metrics",
    "MultiHeadResNet18", "evaluate_detailed", "get_cl_data", "get_criterion",
    "prepare_labels", "count_parameters", "ExemplarBuffer", "run_continual_experiment",
)


def load_runtime(output_dir, notebook_path=None, all_methods=False):
    """CPU replay runtime; loading creates no model, dataset or result directory.

    ML imports are lazy so the plan preview still needs only standard Python.
    A fresh namespace is returned on each call, including an empty dataset cache.
    Replay remains the default; all_methods=True loads the existing EWC/isolation definitions.
    """
    import copy
    import random
    import os
    import time
    from datetime import datetime
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import torchvision.transforms as transforms
    import torchvision.models as models
    import medmnist
    from medmnist import INFO
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    path = Path(notebook_path) if notebook_path else Path(__file__).resolve().parents[1] / "main.ipynb"
    cfg = notebook_config(path)
    namespace = {
        "copy": copy, "random": random, "os": os, "time": time, "datetime": datetime, "json": json,
        "np": np, "torch": torch, "nn": nn, "F": F, "DataLoader": DataLoader,
        "transforms": transforms, "models": models, "medmnist": medmnist, "INFO": INFO,
        "precision_recall_fscore_support": precision_recall_fscore_support,
        "roc_auc_score": roc_auc_score, "confusion_matrix": confusion_matrix,
        "pd": pd, "plt": plt, "sns": sns, "__name__": "wp4_notebook_runtime",
        "RESULT_DIR": str(Path(output_dir).resolve()), "WP3_CONFIG": cfg,
        "WP3_TASK_ORDER": cfg["task_order"], "WP3_TASK_CLASSES": cfg["task_classes"],
        "_WP3_DATA_CACHE": {}, "device": torch.device("cpu"),
    }
    definitions = DEFINITIONS
    if all_methods:
        definitions = (*DEFINITIONS[:-1], "EWC", "TaskAdapter", "AdapterResNet18",
                       "freeze_backbone", "set_backbone_bn_eval", DEFINITIONS[-1])
    found = {}
    for index, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions:
                if node.name in found:
                    raise ValueError("duplicate runtime definition: " + node.name)
                found[node.name] = (index, node)
    missing = set(definitions) - set(found)
    if missing:
        raise ValueError("missing runtime definitions: " + ", ".join(sorted(missing)))
    for name in definitions:
        index, node = found[name]
        exec(compile(ast.Module(body=[node], type_ignores=[]),
                     f"{path}:cell{index}:{name}", "exec"), namespace)
    return namespace
