#!/usr/bin/env python3
"""Inference for UCFormer / LCZTransformer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.UCformer import LCZTransformerModel
from src.dataloader_lcz import get_data
from src.eval_utils import (
    add_absolute_timestamps,
    batch_prediction_frame,
    check_loader_matches_checkpoint,
    dedupe_predictions,
    summarize_prediction_frame,
)
from src.lcz_pipeline import compose_absolute_pred_phys, compose_absolute_true_phys, forward_lcz_model
from utils.tools import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="UCFormer LCZ inference")
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--save-predictions", type=str, required=True)
    parser.add_argument("--save-metrics", type=str, default=None)
    parser.add_argument("--save-deduped-predictions", type=str, default=None)
    parser.add_argument(
        "--holdout-city",
        type=str,
        default=None,
        help="Defaults to the holdout city used at training time (stored in the checkpoint).",
    )
    parser.add_argument(
        "--selected-cities",
        type=str,
        nargs="*",
        default=None,
        help="Defaults to the cities selected at training time (stored in the checkpoint).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for prebuilt LCZ sequence cache (.npz).",
    )
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--keep-duplicate-steps",
        action="store_true",
        help="Keep all sliding-window rows in saved predictions (default: save deduplicated frame).",
    )
    parser.add_argument(
        "--test-split",
        type=str,
        default="test",
        help="Parquet split name for evaluation (e.g. test, future_2070to2074_test).",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Which loaded split to evaluate. Use --test-split to change the parquet backing for eval-split=test.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    set_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    train_args = ckpt.get("args", {})
    target_mode = train_args.get("target_mode") or meta.get("target_mode", "absolute")
    surface_ablation = train_args.get("surface_ablation") or meta.get("surface_ablation", "none")
    surface_feature_set = train_args.get("surface_feature_set") or meta.get("surface_feature_set", "all")
    forcing_feature_set = train_args.get("forcing_feature_set") or meta.get("forcing_feature_set", "all")

    # Scalers are re-fit on the training cities, so they must be the same cities as in training.
    holdout_city = args.holdout_city if args.holdout_city is not None else train_args.get("holdout_city")
    selected_cities = args.selected_cities if args.selected_cities is not None else train_args.get("selected_cities")
    train_loader, val_loader, test_loader, loader_meta = get_data(
        args.datapath,
        bs=args.batch_size,
        seq_len=args.seq_len or meta.get("seq_len", 8),
        holdout_city=holdout_city,
        selected_cities=selected_cities,
        num_workers=args.num_workers,
        seed=args.seed,
        cache_dir=args.cache_dir,
        target_mode=target_mode,
        surface_ablation=surface_ablation,
        surface_feature_set=surface_feature_set,
        forcing_feature_set=forcing_feature_set,
        test_split=args.test_split,
    )
    check_loader_matches_checkpoint(loader_meta, meta)
    loader_by_split = {"train": train_loader, "val": val_loader, "test": test_loader}
    eval_loader = loader_by_split[args.eval_split]

    device = resolve_device(args.device)
    model = LCZTransformerModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        d_model=train_args.get("d_model", 128),
        heads=train_args.get("heads", 4),
        num_time_layers=train_args.get("num_time_layers", 4),
        num_lcz_layers=train_args.get("num_lcz_layers", 1),
        ffn_hidden=train_args.get("ffn_hidden", 384),
        dropout=train_args.get("dropout", 0.1),
        variant=train_args.get("model_variant", "cross_attn_v3_pe"),
        physics_decoder=train_args.get("physics_decoder", "v1"),
        n_cities=meta.get("n_cities", len(meta.get("city_names", []))),
        use_city_lcz_bias=train_args.get("city_lcz_bias", False),
        use_condition_adapter=train_args.get("condition_adapter", False),
        use_city_temporal_moe=train_args.get("city_temporal_moe", False),
        moe_experts=train_args.get("moe_experts", 4),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    target_names = meta["target_names"]
    target_mode = meta.get("target_mode", "absolute")
    non_blocking = device.type == "cuda"

    frames = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_loader):
            forcing, surface, lcz_frac, lcz_mask, targets, city_idx, start_mcdate, start_mcsec, *rest = batch
            targets_abs = forcing_prev = climatology = None
            if target_mode == "persistence_residual" and len(batch) >= 10:
                targets_abs, forcing_prev = rest[-2], rest[-1]
            elif target_mode == "forcing_residual_clim" and len(batch) >= 10:
                targets_abs, climatology = rest[-2], rest[-1]
            to_dev = lambda x: None if x is None else x.to(device, non_blocking=non_blocking)  # noqa: E731
            forcing, surface, lcz_frac, lcz_mask, targets = map(to_dev, (forcing, surface, lcz_frac, lcz_mask, targets))
            targets_abs, forcing_prev, climatology = map(to_dev, (targets_abs, forcing_prev, climatology))

            pred_scaled = forward_lcz_model(model, forcing, surface, lcz_frac, lcz_mask, city_idx=to_dev(city_idx))
            pred_phys = compose_absolute_pred_phys(
                pred_scaled, forcing, meta, forcing_prev_scaled=forcing_prev, climatology_phys=climatology,
            ).cpu().numpy()
            true_phys = compose_absolute_true_phys(
                targets, forcing, meta, targets_abs_scaled=targets_abs,
            ).cpu().numpy()
            frames.append(
                batch_prediction_frame(
                    pred_phys,
                    true_phys,
                    lcz_mask.cpu().numpy(),
                    lcz_frac.cpu().numpy(),
                    city_idx.numpy(),
                    start_mcdate.numpy(),
                    start_mcsec.numpy(),
                    meta["city_names"],
                    target_names,
                )
            )

            if args.max_test_batches is not None and (batch_idx + 1) >= args.max_test_batches:
                break

    raw_df = pd.concat(frames, ignore_index=True)
    dataset_root = Path(args.datapath)
    # eval-split "test" is backed by --test-split (e.g. future_2070to2074_test).
    parquet_split = args.test_split if args.eval_split == "test" else args.eval_split
    with_ts = add_absolute_timestamps(raw_df, dataset_root, split=parquet_split)
    dedup_df = dedupe_predictions(with_ts)

    save_pred = Path(args.save_predictions)
    save_pred.parent.mkdir(parents=True, exist_ok=True)
    output_df = with_ts if args.keep_duplicate_steps else dedup_df
    output_df.to_parquet(save_pred, index=False)

    dedup_path = Path(args.save_deduped_predictions) if args.save_deduped_predictions else save_pred
    if args.keep_duplicate_steps:
        dedup_df.to_parquet(dedup_path, index=False)

    eval_cities_key = "test_cities" if args.eval_split == "test" else "train_cities"
    metrics = summarize_prediction_frame(
        dedup_df,
        target_names,
        list(loader_meta.get(eval_cities_key, meta.get("city_names", []))),
    )
    metrics_path = Path(args.save_metrics or save_pred.with_suffix(".metrics.json"))
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote predictions to {save_pred} ({len(output_df):,} rows)")
    if args.keep_duplicate_steps:
        print(f"Wrote deduplicated predictions to {dedup_path} ({len(dedup_df):,} rows)")
    print(f"Wrote metrics to {metrics_path}")
    for target, stats in metrics["per_lcz"].items():
        print(f"per_lcz {target}: RMSE={stats['rmse']:.6f} MAE={stats['mae']:.6f} R2={stats['r2']:.6f}")


if __name__ == "__main__":
    main()
