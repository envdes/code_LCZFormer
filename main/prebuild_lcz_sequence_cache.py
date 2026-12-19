#!/usr/bin/env python3
"""Prebuild LCZ sequence cache for train/val/test splits."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataloader_lcz import get_data


def parse_args():
    parser = argparse.ArgumentParser(description="Prebuild LCZ sequence cache")
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--holdout-city", type=str, default=None)
    parser.add_argument("--selected-cities", type=str, nargs="*", default=None)
    parser.add_argument("--max-sequences-per-city", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--rebuild-cache", action="store_true")
    # These are part of the cache key: use the same values as the training run.
    parser.add_argument(
        "--target-mode",
        type=str,
        default="absolute",
        choices=["absolute", "t_delta", "persistence_residual", "forcing_residual", "forcing_residual_clim"],
    )
    parser.add_argument("--surface-ablation", type=str, default="none", choices=["none", "shuffle_lcz", "urban_mean"])
    parser.add_argument("--surface-feature-set", type=str, default="all", choices=["all", "core", "paper"])
    parser.add_argument(
        "--forcing-feature-set", type=str, default="all", choices=["all", "paper", "condition", "condition_roll"]
    )
    parser.add_argument("--test-split", type=str, default="test")
    return parser.parse_args()


def main():
    args = parse_args()
    get_data(
        args.datapath,
        bs=64,
        seq_len=args.seq_len,
        holdout_city=args.holdout_city,
        selected_cities=args.selected_cities,
        max_sequences_per_city=args.max_sequences_per_city,
        num_workers=args.num_workers,
        seed=args.seed,
        cache_dir=args.cache_dir,
        rebuild_cache=args.rebuild_cache,
        target_mode=args.target_mode,
        surface_ablation=args.surface_ablation,
        surface_feature_set=args.surface_feature_set,
        forcing_feature_set=args.forcing_feature_set,
        test_split=args.test_split,
    )
    print(f"Cache ready under {Path(args.cache_dir).resolve()}")


if __name__ == "__main__":
    main()
