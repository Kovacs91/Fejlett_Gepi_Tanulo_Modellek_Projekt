"""WP5 text artifacts use UTF-8/LF and exclusive writes; never modify prior runs."""
import json
from pathlib import Path


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def normalize_new_run_text(directory, run):
    """Only this newly admitted runner's CSV/JSON files, before recording hashes."""
    directory = Path(directory).resolve()
    for name in run["output_files"]:
        if Path(name).name != name: raise ValueError("unsafe output filename")
        path = directory / name
        if path.suffix in (".json", ".csv"):
            original = path.read_bytes()
            normalized = original.decode("utf-8").replace("\r\n", "\n").encode("utf-8")
            if normalized != original: path.write_bytes(normalized)
