#!/usr/bin/env python3
"""Unified training CLI; delegates to the original model-specific trainers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAINERS = {
    "lczformer": "main/train_lczformer.py",
    "transformer": "baseline/Transformer/train.py",
    "mlp": "baseline/MLP_CSB/train.py",
    "informer": "baseline/Informer/train_lcz.py",
    "lstnet": "baseline/LSTnet/src/train_lcz.py",
    "lightgbm": "baseline/LightGBM/train_and_eval.py",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--model", choices=TRAINERS, default=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument("-h", "--help", action="store_true")
    args, extra = parser.parse_known_args()
    config = json.loads(args.config.read_text()) if args.config else {}
    if not isinstance(config, dict) or set(config) - {"model", "args"}:
        parser.error("Config must contain only model and args")
    model = args.model or config.get("model", "lczformer")
    if model not in TRAINERS:
        parser.error("Unknown model: " + str(model))
    if args.model and config.get("model", args.model) != args.model:
        parser.error("--model conflicts with config model")
    defaults = config.get("args", [])
    if not isinstance(defaults, list) or not all(isinstance(x, str) for x in defaults):
        parser.error("Config args must be a list of CLI strings")
    if args.help:
        parser.print_help()
        print("\nModel-specific options:", flush=True)
        extra = ["--help"]
        defaults = []
    return subprocess.call([sys.executable, str(ROOT / TRAINERS[model]), *defaults, *extra])

if __name__ == "__main__":
    sys.exit(main())
