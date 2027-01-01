"""Create the project-local VS Code notebook environment on Windows/Linux.

Invoke with Python 3.12. Installs dependencies only, never downloads data or trains.
"""
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import venv


def validate_host():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Python 3.12 required: Windows: py -3.12 scripts/setup_cuda.py; Linux: python3.12 scripts/setup_cuda.py")
    if platform.system() not in ("Windows", "Linux") or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("This CUDA environment requires Windows/Linux x86_64. macOS is not an RTX CUDA target.")
    if shutil.which("git") is None:
        raise RuntimeError("Install Git and ensure git is on PATH; the runner records the source commit.")


def setup(root=None):
    validate_host()
    root = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    for name in ("requirements-cuda.txt", "requirements-notebook.txt", "main.ipynb", "wp4/train.py"):
        if not (root / name).is_file(): raise RuntimeError("Missing project file: " + name)
    environment = root / ".venv"
    interpreter = environment / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    if environment.exists():
        if not (environment / "pyvenv.cfg").is_file() or not interpreter.is_file():
            raise RuntimeError("Existing .venv is not a recognized virtual environment; nothing was overwritten")
    else:
        venv.EnvBuilder(with_pip=True).create(environment)
    probe = subprocess.run([str(interpreter), "-B", "-c",
                            "import json,sys;print(json.dumps(list(sys.version_info[:2])))"],
                           check=True, capture_output=True, text=True, cwd=root)
    if json.loads(probe.stdout) != [3, 12]:
        raise RuntimeError("Existing .venv must use Python 3.12; select another checkout or move it manually")
    def run(*args):
        subprocess.run([str(interpreter), *args], check=True, cwd=root)
    run("-m", "pip", "install", "-r", str(root / "requirements-cuda.txt"))
    run("-m", "pip", "install", "-r", str(root / "requirements-notebook.txt"))
    run("-m", "pip", "check")
    # Project-local registration: no modification to another project's user kernel.
    run("-m", "ipykernel", "install", "--sys-prefix", "--name", "cl-medmnist-rtx",
        "--display-name", "CL MedMNIST (RTX 5070)")
    frozen = subprocess.run([str(interpreter), "-m", "pip", "freeze"],
                            check=True, capture_output=True, text=True, cwd=root).stdout
    # Append a snapshot, preserving earlier installations' evidence.
    with (environment / "installed-requirements-history.txt").open("a", encoding="utf-8") as stream:
        stream.write("\n# Successful CUDA notebook setup\n" + frozen)
    print("Environment ready:", interpreter)
    print("In VS Code open wp4_teljes_cuda.ipynb and select this .venv Python environment as the kernel.")
    print("Run All previews the plan and checks CUDA; training requires RUN_EXPERIMENTS = True.")
    return interpreter


if __name__ == "__main__":
    try:
        setup()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit("CUDA setup failed: " + str(error)) from error
