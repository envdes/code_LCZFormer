import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baseline.Informer.models.model import LCZInformerModel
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-predictions", type=str, required=True)
    parser.add_argument("--save-metrics", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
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

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint["args"]
    meta = checkpoint["meta"]
    target_mode = saved_args.get("target_mode") or meta.get("target_mode", "absolute")
    surface_ablation = saved_args.get("surface_ablation") or meta.get("surface_ablation", "none")

    _, _, test_loader, loader_meta = get_data(
        args.datapath,
        bs=args.batch_size,
        seq_len=saved_args["seq_len"],
        holdout_city=saved_args.get("holdout_city"),
        selected_cities=saved_args.get("selected_cities"),
        # Evaluate on every test window (training-time subsampling must not shrink the test set).
        max_sequences_per_city=None,
        num_workers=args.num_workers,
        seed=args.seed,
        cache_dir=args.cache_dir,
        target_mode=target_mode,
        surface_ablation=surface_ablation,
    )
    check_loader_matches_checkpoint(loader_meta, meta)

    device = resolve_device(args.device)
    model = LCZInformerModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        seq_len=saved_args["seq_len"],
        factor=saved_args["factor"],
        d_model=saved_args["d_model"],
        n_heads=saved_args["n_heads"],
        e_layers=saved_args["e_layers"],
        d_layers=saved_args["d_layers"],
        d_ff=saved_args["d_ff"],
        dropout=saved_args["dropout"],
        attn=saved_args["attn"],
        embed=saved_args["embed"],
        freq=saved_args["freq"],
        activation=saved_args["activation"],
        variant=saved_args.get("variant", "late_fusion"),
        lcz_layers=saved_args.get("lcz_layers", 1),
        physics_decoder=saved_args.get("physics_decoder", "independent"),
        n_cities=len(meta["city_names"]),
        distil=saved_args["distil"],
        mix=saved_args["mix"],
        device=device,
    ).to(device)
    state_dict = checkpoint["model_state_dict"]
    if any(key.startswith("query_heads.") for key in state_dict):
        state_dict = {
            (key.replace("query_heads.", "query_output.", 1) if key.startswith("query_heads.") else key): value
            for key, value in state_dict.items()
        }
    model.load_state_dict(state_dict)
    model.eval()

    target_names = meta["target_names"]

    frames = []
    with torch.no_grad():
        for batch in test_loader:
            forcing, surface, lcz_frac, lcz_mask, targets, city_idx, start_mcdate, start_mcsec, *rest = batch
            targets_abs = forcing_prev = None
            if len(batch) >= 10:
                targets_abs, forcing_prev = rest[-2].to(device), rest[-1].to(device)
            forcing = forcing.to(device)
            pred_scaled = forward_lcz_model(
                model, forcing, surface.to(device), lcz_frac.to(device), lcz_mask.to(device),
                city_idx=city_idx.to(device),
            )
            pred_phys = compose_absolute_pred_phys(
                pred_scaled, forcing, meta, forcing_prev_scaled=forcing_prev,
            ).cpu().numpy()
            true_phys = compose_absolute_true_phys(
                targets.to(device), forcing, meta, targets_abs_scaled=targets_abs,
            ).cpu().numpy()
            frames.append(
                batch_prediction_frame(
                    pred_phys, true_phys, lcz_mask.numpy(), lcz_frac.numpy(), city_idx.numpy(),
                    start_mcdate.numpy(), start_mcsec.numpy(), meta["city_names"], target_names,
                )
            )

    raw_df = pd.concat(frames, ignore_index=True)
    dataset_root = Path(args.datapath)
    with_ts = add_absolute_timestamps(raw_df, dataset_root)
    dedup_df = dedupe_predictions(with_ts)

    save_pred = Path(args.save_predictions)
    save_pred.parent.mkdir(parents=True, exist_ok=True)
    dedup_df.to_parquet(save_pred, index=False)

    metrics = summarize_prediction_frame(
        dedup_df,
        target_names,
        list(meta.get("test_cities", meta.get("city_names", []))),
    )
    metrics_path = Path(args.save_metrics or save_pred.with_name("best_test_metrics.json"))
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Wrote deduplicated predictions to {save_pred} ({len(dedup_df):,} rows)")
    print(f"Wrote metrics to {metrics_path}")
    for target, stats in metrics["per_lcz"].items():
        print(f"per_lcz {target}: RMSE={stats['rmse']:.6f} MAE={stats['mae']:.6f} R2={stats['r2']:.6f}")


if __name__ == "__main__":
    main()
