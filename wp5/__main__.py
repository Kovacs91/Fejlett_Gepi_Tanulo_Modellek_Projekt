"""python -m wp5: analyze saved artifacts; never train or download."""
import argparse
import json
from pathlib import Path
from .analysis import analyze, export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.plots and args.output_dir is None: parser.error("--plots requires --output-dir")
    try:
        report = export(args.results_dir, args.output_dir, args.plots) if args.output_dir else analyze(args.results_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, "WP5 analysis error: " + str(error) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__": main()
