"""CUDA notebook preflight: diagnostics and inference only, never training."""
import os
import platform
import sys


def prepare_environment(environ=None, initialized=None):
    """Set cuBLAS determinism before importing/initializing CUDA."""
    env = os.environ if environ is None else environ
    value = env.get("CUBLAS_WORKSPACE_CONFIG")
    if value is not None and value not in (":4096:8", ":16:8"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8; restart the kernel after changing it")
    if initialized is None:
        loaded = sys.modules.get("torch")
        initialized = loaded is not None and loaded.cuda.is_initialized()
    if value is None:
        if initialized:
            raise RuntimeError("CUDA was already initialized without CUBLAS_WORKSPACE_CONFIG; restart the kernel")
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return env["CUBLAS_WORKSPACE_CONFIG"]


def configure_backend(torch):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def hardware_info(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use scripts/setup_cuda.py, select the .venv kernel, and check the NVIDIA driver.")
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    arches = torch.cuda.get_arch_list()
    if capability[0] >= 12 and (torch.version.cuda is None or tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8)
                              or "sm_120" not in arches):
        raise RuntimeError("RTX 5070 / Blackwell requires the CUDA 12.8+ build with sm_120; rerun scripts/setup_cuda.py")
    return {"python": platform.python_version(), "interpreter": sys.executable,
            "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": props.name,
            "compute_capability": list(capability), "vram_bytes": props.total_memory,
            "compiled_architectures": arches,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32}


def preflight():
    prepare_environment()
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is missing; run scripts/setup_cuda.py and select the .venv kernel") from error
    configure_backend(torch)
    report = hardware_info(torch)
    # Exercise a cuBLAS and cuDNN kernel without gradients, optimizer or data.
    with torch.inference_mode():
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        actual = (x.cuda() @ x.cuda()).cpu()
        torch.testing.assert_close(actual, x @ x)
        image = torch.ones(1, 1, 8, 8, device="cuda")
        weight = torch.ones(1, 1, 3, 3, device="cuda")
        actual = torch.nn.functional.conv2d(image, weight).cpu()
        torch.testing.assert_close(actual, torch.full((1, 1, 6, 6), 9.0))
        torch.cuda.synchronize()
    report["inference_checks"] = "matrix multiplication and convolution passed"
    return report
