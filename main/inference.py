"""Unified inference entry point for all six models."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("lczformer", "transformer", "mlp", "informer", "lstnet", "lightgbm")

def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--model", choices=MODELS, default="lczformer")
    parser.add_argument("-h", "--help", action="store_true")
    args, extra = parser.parse_known_args()
    model = args.model
    prefix = []
    if model == "lczformer":
        script = "main/inference_lczformer.py"
    elif model == "informer":
        script = "baseline/Informer/inference_lcz.py"
    elif model == "lightgbm":
        script = "baseline/LightGBM/inference.py"
    else:
        script = "baseline/inference_lcz.py"
        prefix = ["--model-type", model]
    if args.help:
        parser.print_help()
        extra = ["--help"]
    return subprocess.call([sys.executable, str(ROOT / script), *prefix, *extra])

if __name__ == "__main__":
    sys.exit(main())
