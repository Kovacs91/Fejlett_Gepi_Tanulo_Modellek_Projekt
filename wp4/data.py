"""Explicit MedMNIST root/download policy and official split/checksum audit."""
import hashlib
from pathlib import Path
from types import SimpleNamespace


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bind_data_root(runtime, data_root, download=False):
    """Retain notebook transformations/loaders; override only root/download."""
    root = Path(data_root).resolve()
    module = runtime["medmnist"]
    constructors = {}
    def constructor(base):
        def create(*args, **kwargs):
            kwargs.update(root=str(root), download=download)
            return base(*args, **kwargs)
        return create
    for info in runtime["INFO"].values():
        name = info["python_class"]
        constructors[name] = constructor(getattr(module, name))
    runtime["medmnist"] = SimpleNamespace(**constructors)


def audit_data(runtime, task_order, data_root, batch_size):
    root = Path(data_root).resolve()
    records = {}
    for task in task_order:
        info = runtime["INFO"][task]
        bundle = runtime["get_cl_data"](task, batch_size, False)
        path = root / (task + ".npz")
        md5 = file_hash(path, "md5")
        if md5 != info["MD5"]:
            raise ValueError("official dataset checksum differs: " + task)
        counts = {split: len(bundle[split + "_loader"].dataset) for split in ("train", "val", "test")}
        if counts != info["n_samples"]:
            raise ValueError("official split counts differ: " + task)
        if bundle["val_loader"].drop_last or bundle["test_loader"].drop_last:
            raise ValueError("evaluation splits must be complete: " + task)
        records[task] = {"file": str(path), "bytes": path.stat().st_size,
                         "sha256": file_hash(path), "md5": md5, "official_md5": info["MD5"],
                         "source_url": info["url"], "split_counts": counts,
                         "effective_train_samples_per_epoch": len(bundle["train_loader"]) * batch_size,
                         "eval_drop_last": False}
    return {"schema_version": 1, "datasets": records}
