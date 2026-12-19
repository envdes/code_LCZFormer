"""Shared LCZ dataloader and training utilities for baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from main.compute_city_lcz_rmse_mess import calc_mae, calc_rmse, city_lcz_table, prepare_predictions
from src.dataloader_lcz import get_data as get_lcz_data
from src.eval_utils import batch_prediction_frame
from src.lcz_pipeline import compose_absolute_pred_phys, compose_absolute_true_phys, forward_lcz_model, inverse_targets, run_epoch
from utils.tools import calculate_r2

__all__ = [
    "get_data",
    "run_epoch",
    "inverse_targets",
    "evaluate_predictions",
    "save_evaluation_outputs",
]


def get_data(*args, **kwargs):
    return get_lcz_data(*args, **kwargs)


def evaluate_predictions(model, loader, device, meta):
    target_names = meta["target_names"]
    frames = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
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
            # Normalized urban weights per sample (as used for the urban-weighted metrics).
            lcz_mask_np = lcz_mask.numpy().astype(bool)
            weights = lcz_frac.numpy() * lcz_mask_np
            weights = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-6, None)
            frames.append(
                batch_prediction_frame(
                    pred_phys, true_phys, lcz_mask_np, weights, city_idx.numpy(),
                    start_mcdate.numpy(), start_mcsec.numpy(), meta["city_names"], target_names,
                )
            )

    pred_df = pd.concat(frames, ignore_index=True)
    short = {"target_t2m_c": "t2m_c", "target_q2m_kgkg": "q2m_kgkg", "target_td2m_c": "td2m_c"}
    summary = {"per_lcz": {}, "urban_weighted": {}}
    for target in target_names:
        col = short[target]
        summary["per_lcz"][target] = collect_metrics(pred_df[f"true_{col}"], pred_df[f"pred_{col}"])
    # Urban-weighted series per (city, sample window, step): weights already sum to 1 per sample.
    keys = ["city", "start_mcdate", "start_mcsec", "step_in_seq"]
    weighted = pred_df[keys].copy()
    for target in target_names:
        col = short[target]
        weighted[f"true_{col}"] = pred_df[f"true_{col}"] * pred_df["lcz_weight"]
        weighted[f"pred_{col}"] = pred_df[f"pred_{col}"] * pred_df["lcz_weight"]
    urban = weighted.groupby(keys, sort=False).sum().reset_index()
    for city_name in meta["test_cities"]:
        city_urban = urban[urban["city"] == city_name]
        summary["urban_weighted"][city_name] = {
            target: collect_metrics(city_urban[f"true_{short[target]}"], city_urban[f"pred_{short[target]}"])
            for target in target_names
        }
    return summary, pred_df


def collect_metrics(y_true, y_pred):
    return {
        "rmse": calc_rmse(y_true, y_pred),
        "mae": calc_mae(y_true, y_pred),
        "r2": calculate_r2(y_true, y_pred),
    }


def compute_rmse_mess_table(pred_df: pd.DataFrame, dataset_root: str) -> pd.DataFrame:
    merged = prepare_predictions(pred_df, Path(dataset_root), has_timestamps=False)
    return city_lcz_table(merged)


def save_evaluation_outputs(summary, pred_df, dataset_root, pred_path, metrics_path, rmse_mess_csv, rmse_mess_json):
    pred_path = Path(pred_path)
    metrics_path = Path(metrics_path)
    rmse_mess_csv = Path(rmse_mess_csv)
    rmse_mess_json = Path(rmse_mess_json)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(pred_path, index=False)
    metrics_path.write_text(json.dumps(summary, indent=2))
    rmse_mess_df = compute_rmse_mess_table(pred_df, dataset_root)
    rmse_mess_df.to_csv(rmse_mess_csv, index=False)
    rmse_mess_json.write_text(rmse_mess_df.to_json(orient="records", indent=2))
