"""Reproducible train-only similarity; local official datasets/weights only, no training."""
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
from wp4.data import file_hash
from .analysis import read_distance
from .artifacts import write_json

FAMILY = "wp5_train_similarity"


def sample_indices(size, count, seed, task):
    if any(type(v) is not int for v in (size, count, seed)) or size < 1 or count < 1 or not 0 <= seed < 2**32:
        raise ValueError("invalid train sample size/count/seed")
    # Per-task RNG means input order cannot change the sampled image identities.
    return sorted(random.Random(f"{seed}:{task}").sample(range(size), min(size, count)))


def histogram_wasserstein(a, b):
    if len(a) != 256 or len(b) != 256 or any(type(v) is not int or v < 0 for v in [*a, *b]) or not sum(a) or not sum(b):
        raise ValueError("expected nonempty uint8 intensity histograms")
    sa, sb = sum(a), sum(b); ca = cb = total = 0.0
    for x, y in zip(a[:-1], b[:-1]):
        ca += x / sa; cb += y / sb; total += abs(ca-cb)
    return total / 255  # Exact 1D W1 for empirical intensities scaled to [0, 1].


def cosine_distance(a, b):
    if len(a) != len(b) or not a or any(not math.isfinite(v) for v in [*a, *b]):
        raise ValueError("invalid feature centroids")
    norm = math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    if not norm: raise ValueError("zero feature centroid")
    return max(0.0, min(2.0, 1-sum(x*y for x,y in zip(a,b))/norm))


def _dataset(task, root):
    import medmnist
    from medmnist import INFO
    info = INFO[task]; path = root / (task + ".npz")
    md5 = file_hash(path, "md5")
    if md5 != info["MD5"]: raise ValueError("official dataset checksum differs: " + task)
    dataset = getattr(medmnist, info["python_class"])(root=str(root), split="train", size=28,
                                                    download=False, as_rgb=True)
    if len(dataset) != info["n_samples"]["train"]: raise ValueError("official train count differs")
    return dataset, {"file":str(path),"sha256":file_hash(path),"md5":md5,"official_md5":info["MD5"],
                     "official_train_samples":len(dataset),"split":"train","source_url":info["url"]}


def _feature_encoder(weights_path, device, threads):
    from wp4.cuda import prepare_environment, configure_backend
    if device == "cuda": prepare_environment()
    import torch
    from torchvision import models
    from PIL import Image
    if not file_hash(weights_path).startswith("f37072fd"):
        raise ValueError("expected official ResNet18 IMAGENET1K_V1 weights (SHA256 prefix f37072fd)")
    if device not in ("cpu", "cuda"): raise ValueError("feature device must be cpu/cuda")
    if type(threads) is not int or threads < 1: raise ValueError("threads must be positive")
    if device == "cuda":
        prepare_environment()
        if not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
        configure_backend(torch)
    torch.set_num_threads(threads); torch.use_deterministic_algorithms(True)
    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.fc = torch.nn.Identity(); model.to(device); model.eval()
    preprocessing = models.ResNet18_Weights.IMAGENET1K_V1.transforms()
    def encode(images):
        total = None
        with torch.inference_mode():
            for start in range(0, len(images), 32):
                batch = torch.stack([preprocessing(Image.fromarray(image.squeeze()).convert("RGB"))
                                     for image in images[start:start+32]]).to(device)
                features = model(batch).double().sum(dim=0).cpu()
                total = features if total is None else total + features
        return (total / len(images)).tolist()
    return encode, {"weights":"ResNet18 IMAGENET1K_V1","weights_sha256":file_hash(weights_path),
                    "preprocessing":str(preprocessing),"device":device,"torch":torch.__version__,
                    "torchvision":version("torchvision"),"pillow":version("Pillow"),
                    "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
                    "inference_only":True,"batch_size":32,"threads":torch.get_num_threads()}


def measure(tasks, data_root, output, samples=500, seed=42, weights_path=None, device="cpu", threads=6):
    """Compute first, create a new output directory only after all inputs pass."""
    import numpy as np
    tasks = list(tasks); output = Path(output).resolve(); root = Path(data_root).resolve()
    if output.exists(): raise FileExistsError("new similarity directory required")
    if len(tasks) < 2 or len(set(tasks)) != len(tasks): raise ValueError("unique task list required")
    sample_indices(1, samples, seed, tasks[0])
    encoder = None; feature_info = None; clock = time.perf_counter()
    if weights_path is not None:
        weights_path = Path(weights_path).resolve()
        encoder, feature_info = _feature_encoder(weights_path, device, threads)
    histograms, centroids, datasets = {}, {}, {}
    for task in tasks:
        dataset, record = _dataset(task, root)
        indices = sample_indices(len(dataset), samples, seed, task)
        images = np.asarray(dataset.imgs)[indices]
        if images.dtype != np.uint8 or images.ndim not in (3,4): raise ValueError("expected uint8 2D images")
        histograms[task] = np.bincount(images.ravel(), minlength=256).tolist()
        if encoder: centroids[task] = encoder(images)
        record.update(sample_indices=indices, selected_samples=len(indices)); datasets[task] = record
        del dataset, images
    matrices = {"pixel_wasserstein": [[histogram_wasserstein(histograms[a], histograms[b]) if a != b else 0.0
                                      for b in tasks] for a in tasks]}
    if encoder:
        matrices["feature_cosine"] = [[cosine_distance(centroids[a], centroids[b]) if a != b else 0.0 for b in tasks] for a in tasks]
    filenames = {"pixel_wasserstein":"task_pixel_wasserstein_matrix.csv", "feature_cosine":"task_distance_matrix.csv"}
    project = Path(__file__).resolve().parents[1]
    manifest = {"schema_version":1,"family":FAMILY,"tasks":tasks,"split":"train",
                "samples_per_task":samples,"seed":seed,"primary":"pixel_wasserstein",
                "sampling":"sorted random.Random(f'{seed}:{task}').sample; independent per task; without replacement",
                "pixel_preprocessing":"native 28x28 uint8, empirical intensity histogram, intensity/255; no spatial information",
                "feature":feature_info,"datasets":datasets,"python":platform.python_version(),
                "packages":{name:version(name) for name in ("numpy","medmnist","Pillow")},
                "git_head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=project,text=True).strip(),
                "source_sha256":{p.relative_to(project).as_posix():file_hash(p) for p in sorted((project/"wp5").glob("*.py"))},
                "measured_seconds":time.perf_counter()-clock}
    output.mkdir(parents=True, exist_ok=False)
    manifest["distance_files"] = {}
    for kind, matrix in matrices.items():
        path = output / filenames[kind]
        with path.open("x",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream,lineterminator="\n");writer.writerow(["",*tasks])
            for task,row in zip(tasks,matrix):writer.writerow([task,*row])
        manifest["distance_files"][kind] = {"file":path.name,"sha256":file_hash(path)}
    write_json(output / "similarity_manifest.json", manifest)
    return manifest


def validate_similarity(directory, plan):
    directory = Path(directory).resolve()
    m = json.loads((directory/"similarity_manifest.json").read_text(encoding="utf-8"))
    spec = plan["study"]["similarity"]; tasks = plan["base_config"]["task_order"]
    if (type(m.get("schema_version")) is not int or m["schema_version"] != 1 or m.get("family") != FAMILY
        or m.get("split") != "train" or m.get("tasks") != tasks or m.get("primary") != spec["primary"]
        or type(m.get("seed")) is not int or m["seed"] != spec["seed"]
        or type(m.get("samples_per_task")) is not int or m["samples_per_task"] != spec["samples_per_task"]):
        raise ValueError("similarity manifest does not match the train-only WP5 protocol")
    if set(m["datasets"]) != set(tasks): raise ValueError("similarity dataset identities differ")
    for task, record in m["datasets"].items():
        n = record["official_train_samples"]; indices = record["sample_indices"]
        if (type(n) is not int or n < 1 or record["split"] != "train" or record["md5"] != record["official_md5"]
            or record["selected_samples"] != min(n,spec["samples_per_task"])
            or indices != sample_indices(n,spec["samples_per_task"],spec["seed"],task)):
            raise ValueError("similarity sampling/dataset provenance differs: " + task)
    files = m["distance_files"]
    if "pixel_wasserstein" not in files or set(files) - {"pixel_wasserstein","feature_cosine"}:
        raise ValueError("missing/unknown similarity distance metric")
    if ("feature_cosine" in files) != (m.get("feature") is not None):
        raise ValueError("feature distance/encoder provenance differs")
    if m.get("feature") is not None:
        info=m["feature"]
        if (info.get("weights") != "ResNet18 IMAGENET1K_V1" or info.get("inference_only") is not True
            or not str(info.get("weights_sha256", "")).startswith("f37072fd") or not info.get("preprocessing")):
            raise ValueError("missing official encoder/preprocessing provenance")
    for kind, record in files.items():
        if Path(record["file"]).name != record["file"]: raise ValueError("unsafe similarity file path")
        path = directory / record["file"]
        if file_hash(path) != record["sha256"]: raise ValueError("similarity distance hash differs")
        if read_distance(path)[0] != tasks: raise ValueError("similarity distance tasks differ")
    return m
