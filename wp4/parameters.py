"""Exact allocated parameter/tensor accounting without training or ML imports."""


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def parameter_report(model, seen_tasks=None):
    named = list(model.named_parameters())
    heads = {task: sum(p.numel() for p in head.parameters()) for task, head in model.heads.items()}
    adapters = getattr(model, "adapters", {})
    per_task = {task: sum(p.numel() for p in module.parameters()) for task, module in adapters.items()}
    total = sum(p.numel() for _, p in named)
    adapter_count, head_count = sum(per_task.values()), sum(heads.values())
    backbone = total - adapter_count - head_count
    seen = list(heads) if seen_tasks is None else list(seen_tasks)
    if len(seen) != len(set(seen)) or not set(seen) <= set(heads):
        raise ValueError("seen tasks must be unique model heads")
    return {"schema_version": 1, "total_parameters": total,
            "trainable_parameters": sum(p.numel() for _, p in named if p.requires_grad),
            "backbone_parameters": backbone, "head_parameters": head_count,
            "head_parameters_per_task": heads, "adapter_parameters_total": adapter_count,
            "adapter_parameters_per_task": per_task,
            "seen_task_adapter_parameters": sum(per_task.get(t, 0) for t in seen),
            "seen_tasks": seen,
            "parameter_growth_percent": 100.0 * adapter_count / backbone if backbone else 0.0,
            "parameter_tensor_bytes": tensor_bytes(p for _, p in named),
            "model_buffer_tensor_bytes": tensor_bytes(model.buffers()),
            "note": "All heads/adapters are allocated upfront. Seen-task count is descriptive, not incremental allocation."}


def validate_parameter_report(report, task_order):
    import math
    integer_fields = ("total_parameters", "trainable_parameters", "backbone_parameters", "head_parameters",
                      "adapter_parameters_total", "seen_task_adapter_parameters", "parameter_tensor_bytes", "model_buffer_tensor_bytes")
    if report.get("schema_version") != 1:
        raise ValueError("invalid parameter report schema")
    for key in integer_fields:
        if type(report.get(key)) is not int or report[key] < 0:
            raise ValueError("invalid parameter report: " + key)
    if report["total_parameters"] != report["backbone_parameters"] + report["head_parameters"] + report["adapter_parameters_total"]:
        raise ValueError("parameter partition differs")
    if report["trainable_parameters"] > report["total_parameters"]:
        raise ValueError("trainable parameter count exceeds allocation")
    heads, adapters = report["head_parameters_per_task"], report["adapter_parameters_per_task"]
    if set(heads) != set(task_order) or not set(adapters) <= set(task_order):
        raise ValueError("parameter task identities differ")
    if any(type(n) is not int or n < 0 for n in [*heads.values(), *adapters.values()]):
        raise ValueError("invalid per-task parameter count")
    if sum(heads.values()) != report["head_parameters"] or sum(adapters.values()) != report["adapter_parameters_total"]:
        raise ValueError("per-task parameter sums differ")
    seen = report["seen_tasks"]
    if seen != list(task_order[:len(seen)]) or len(seen) > len(task_order):
        raise ValueError("seen parameter tasks differ")
    if report["seen_task_adapter_parameters"] != sum(adapters.get(t, 0) for t in seen):
        raise ValueError("seen-task adapter sum differs")
    expected = 100.0 * report["adapter_parameters_total"] / report["backbone_parameters"] if report["backbone_parameters"] else 0.0
    value = report["parameter_growth_percent"]
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or abs(value-expected) > 0.0002:
        raise ValueError("adapter growth ratio differs")
