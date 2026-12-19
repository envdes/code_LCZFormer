#!/usr/bin/env python3
"""Shared LCZ baseline inference (MLP / Transformer)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataloader_lcz import get_data
from src.eval_utils import batch_prediction_frame, check_loader_matches_checkpoint, collect_metrics
from src.lcz_pipeline import compose_absolute_pred_phys, compose_absolute_true_phys
from utils.tools import set_seed

MODEL_BUILDERS = {
    "mlp": ("baseline.MLP_CSB.mlp_csb", "MLPModel", {}),
    "transformer": (
        "baseline.Transformer.Transformer",
        "TransformerClimateModel",
        {
            "model_dim": 128,
            "num_heads": 4,
            "num_encoder_layers": 6,
            "feedforward_dim": 512,
            "dropout_rate": 0.1,
        },
    ),
    "lstnet": ("baseline.LSTnet.src.LSTNet", "LCZLSTNetModel", {}),
}


def parse_args():
    parser = argparse.ArgumentParser(description="LCZ baseline inference")
    parser.add_argument("--model-type", type=str, required=True, choices=list(MODEL_BUILDERS))
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--save-predictions", type=str, required=True)
    parser.add_argument("--save-metrics", type=str, default=None)
    parser.add_argument("--holdout-city", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=41)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_model(model_type: str, meta: dict, train_args: dict) -> torch.nn.Module:
    module_name, class_name, defaults = MODEL_BUILDERS[model_type]
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    kwargs = {
        "forcing_dim": len(meta["forcing_feature_names"]),
        "surface_dim": len(meta["surface_feature_names"]),
        "output_dim": len(meta["target_names"]),
    }
    if model_type == "transformer":
        kwargs.update(
            {
                "model_dim": train_args.get("model_dim", defaults["model_dim"]),
                "num_heads": train_args.get("num_heads", defaults["num_heads"]),
                "num_encoder_layers": train_args.get("num_encoder_layers", defaults["num_encoder_layers"]),
                "feedforward_dim": train_args.get("feedforward_dim", defaults["feedforward_dim"]),
                "dropout_rate": train_args.get("dropout_rate", defaults["dropout_rate"]),
            }
        )
    elif model_type == "lstnet":
        kwargs.update(
            {
                "window": train_args.get("seq_len", 8),
                "hid_cnn": train_args.get("hid_cnn", 128),
                "hid_rnn": train_args.get("hid_rnn", 128),
                "cnn_kernel": train_args.get("cnn_kernel", 3),
                "dropout": train_args.get("dropout", 0.1),
            }
        )
    return cls(**kwargs)


def main():
    args = parse_args()
    set_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    train_args = ckpt.get("args", {})

    holdout_city = args.holdout_city if args.holdout_city is not None else train_args.get("holdout_city")
    _, _, test_loader, loader_meta = get_data(
        args.datapath,
        bs=args.batch_size,
        seq_len=args.seq_len or meta.get("seq_len", 8),
        holdout_city=holdout_city,
        selected_cities=train_args.get("selected_cities"),
        num_workers=args.num_workers,
        seed=args.seed,
        target_mode=meta.get("target_mode", "absolute"),
    )
    check_loader_matches_checkpoint(loader_meta, meta)

    device = resolve_device(args.device)
    model = build_model(args.model_type, meta, train_args).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    target_names = meta["target_names"]
    frames = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            forcing, surface, lcz_frac, lcz_mask, targets, city_idx, start_mcdate, start_mcsec = batch[:8]
            forcing = forcing.to(device)
            pred_scaled = model(forcing, surface.to(device), lcz_frac.to(device), lcz_mask.to(device))
            pred_phys = compose_absolute_pred_phys(pred_scaled, forcing, meta).cpu().numpy()
            true_phys = compose_absolute_true_phys(targets.to(device), forcing, meta).cpu().numpy()
            frames.append(
                batch_prediction_frame(
                    pred_phys, true_phys, lcz_mask.numpy(), lcz_frac.numpy(), city_idx.numpy(),
                    start_mcdate.numpy(), start_mcsec.numpy(), meta["city_names"], target_names,
                )
            )
            if args.max_test_batches is not None and (batch_idx + 1) >= args.max_test_batches:
                break

    pred_df = pd.concat(frames, ignore_index=True)
    save_pred = Path(args.save_predictions)
    save_pred.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(save_pred, index=False)

    short = {"target_t2m_c": "t2m_c", "target_q2m_kgkg": "q2m_kgkg", "target_td2m_c": "td2m_c"}
    metrics = {
        target: collect_metrics(pred_df[f"true_{short[target]}"].to_numpy(), pred_df[f"pred_{short[target]}"].to_numpy())
        for target in target_names
    }
    metrics_path = Path(args.save_metrics or save_pred.with_suffix(".metrics.json"))
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote predictions to {save_pred}")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
