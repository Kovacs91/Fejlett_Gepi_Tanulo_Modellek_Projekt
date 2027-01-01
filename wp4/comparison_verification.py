"""Strict method/resource identity and allocation checks for the new WP4 suite."""
import json
import math

from .parameters import validate_parameter_report
from .data import file_hash


def verify_resources(directory, run, saved):
    stem = run["experiment_name"] + "_seed" + str(run["seed"])
    path = directory / (stem + "_resources.json")
    resource = json.loads(path.read_text(encoding="utf-8"))
    if (resource.get("schema_version") != 1 or resource.get("method") != run["method"]
        or resource.get("seed") != run["seed"] or resource.get("variant") != run["variant"]):
        raise ValueError("resource identity differs")
    for name in ("environment", "data_manifest"):
        if resource.get(name + "_sha256") != file_hash(directory / (name + ".json")):
            raise ValueError("resource provenance differs: " + name)
    for index, entry in enumerate(saved["run_log"]["per_task"],1):
        params = entry["parameter_accounting"]
        validate_parameter_report(params,saved["task_order"])
        if params["seen_tasks"] != saved["task_order"][:index]:raise ValueError("parameter phase differs")
        if params["total_parameters"] != entry["total_parameters"] or params["trainable_parameters"] != entry["trainable_parameters"]:
            raise ValueError("resource parameter counts differ from log")
        if run["method"] in ("adapter", "freeze"):
            if (params["backbone_parameters"] != entry["backbone_parameters"] or
                params["adapter_parameters_total"] != entry["adapter_parameters_total"] or
                abs(params["parameter_growth_percent"] - entry["parameter_growth_percent"]) > 0.0002):
                raise ValueError("isolation resource counts differ")
    params = resource["parameters"]
    if params != saved["run_log"]["per_task"][-1]["parameter_accounting"]:
        raise ValueError("final parameter report differs")
    if run["method"] == "adapter" and (set(params["adapter_parameters_per_task"]) != set(saved["task_order"]) or params["adapter_parameters_total"] <= 0):
        raise ValueError("adapter allocation missing")
    if run["method"] != "adapter" and params["adapter_parameters_total"] != 0:
        raise ValueError("unexpected allocated adapters")
    integer_fields = ("replay_buffer_tensor_bytes", "method_state_tensor_bytes", "persistent_tensor_bytes")
    for key in integer_fields:
        if type(resource.get(key)) is not int or resource[key] < 0:raise ValueError("invalid resource bytes: " + key)
    expected_buffer = saved["run_log"]["per_task"][-1]["memory"]["buffer_tensor_bytes"] if run["method"] == "replay" else 0
    if resource["replay_buffer_tensor_bytes"] != expected_buffer:raise ValueError("resource replay payload differs")
    if run["method"] != "ewc" and resource["method_state_tensor_bytes"] != 0:raise ValueError("unexpected method state")
    expected = params["parameter_tensor_bytes"] + params["model_buffer_tensor_bytes"] + resource["replay_buffer_tensor_bytes"] + resource["method_state_tensor_bytes"]
    if expected != resource["persistent_tensor_bytes"]:raise ValueError("persistent tensor byte sum differs")
    observed = resource["observation"]
    seconds = observed["measured_run_wall_seconds"]
    if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid observed runtime")
    for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes", "process_lifetime_peak_rss_bytes"):
        value=observed[key]
        if value is not None and (type(value) is not int or value < 0):raise ValueError("invalid peak bytes")
        if key.startswith("cuda_") and ((resource["device"] == "cuda") != (value is not None)):
            raise ValueError("missing CUDA observation or invented non-CUDA value")
    if resource["device"] == "cuda" and observed["cuda_peak_reserved_bytes"] < observed["cuda_peak_allocated_bytes"]:
        raise ValueError("CUDA reserved peak is below allocated peak")
    if resource["device"] not in ("cpu", "mps", "cuda"):raise ValueError("invalid observation device")
    environment=json.loads((directory/"environment.json").read_text(encoding="utf-8"))
    if resource["device"] != environment["device"]:raise ValueError("resource device differs from environment")
    return {"method":run["method"],"variant":run["variant"],"total_parameters":params["total_parameters"],
            "extra_adapter_parameters":params["adapter_parameters_total"],
            "parameter_growth_percent":params["parameter_growth_percent"],
            "persistent_tensor_bytes":resource["persistent_tensor_bytes"],
            "measured_run_wall_seconds":seconds,
            "cuda_peak_allocated_bytes":observed["cuda_peak_allocated_bytes"],
            "cuda_peak_reserved_bytes":observed["cuda_peak_reserved_bytes"],
            "process_lifetime_peak_rss_bytes":observed["process_lifetime_peak_rss_bytes"],
            "resources_sha256":file_hash(path),"parameters":params}
