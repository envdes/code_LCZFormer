from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eval_utils import add_absolute_timestamps, attach_forcing_baselines, dedupe_predictions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument(
        "--has-timestamps",
        action="store_true",
        help="Set if predictions already contain timestamp_mcdate/timestamp_mcsec.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Parquet split the predictions come from (e.g. test, future_2070to2074_test).",
    )
    return parser.parse_args()


def calc_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def calc_mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def calc_mess(y_true, y_pred, baseline):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    y_range = np.mean(np.abs(y_true - baseline))
    if y_range <= 1e-12:
        return float("nan")
    mess = np.mean(np.abs(y_true - y_pred) / y_range)
    return float(1.0 - mess)


def dewpoint_from_specific_humidity(temp_c, qair, psurf_pa):
    temp_c = np.asarray(temp_c, dtype=float)
    qair = np.asarray(qair, dtype=float)
    psurf_pa = np.asarray(psurf_pa, dtype=float)
    vapor_pressure_pa = (qair * psurf_pa) / np.clip(0.622 + 0.378 * qair, 1e-12, None)
    vapor_pressure_hpa = np.clip(vapor_pressure_pa / 100.0, 1e-6, None)
    gamma = np.log(vapor_pressure_hpa / 6.112)
    return (243.04 * gamma / (17.625 - gamma)).astype(np.float64)


def prepare_predictions(
    predictions: Path | pd.DataFrame,
    dataset_root: Path,
    has_timestamps: bool,
    split: str = "test",
) -> pd.DataFrame:
    pred_df = predictions if isinstance(predictions, pd.DataFrame) else pd.read_parquet(predictions)
    if not has_timestamps or "timestamp_mcdate" not in pred_df.columns:
        pred_df = add_absolute_timestamps(pred_df, dataset_root, split=split)
    if "step_in_seq" in pred_df.columns:
        pred_df = dedupe_predictions(pred_df)
    pred_df = attach_forcing_baselines(pred_df, dataset_root, split=split)
    pred_df["baseline_td2m_c"] = dewpoint_from_specific_humidity(
        pred_df["Tair"].to_numpy(),
        pred_df["Qair"].to_numpy(),
        pred_df["PSurf"].to_numpy(),
    )
    return pred_df


def city_lcz_table(merged: pd.DataFrame) -> pd.DataFrame:
    """RMSE / MAE / MESS per (city, LCZ) from prepared predictions."""
    rows = []
    for (city, lcz), group in merged.groupby(["city", "lcz_class"], sort=True):
        q_true_gkg = group["true_q2m_kgkg"].to_numpy() * 1000.0
        q_pred_gkg = group["pred_q2m_kgkg"].to_numpy() * 1000.0
        q_base_gkg = group["Qair"].to_numpy() * 1000.0

        rows.append(
            {
                "city": city,
                "lcz_class": int(lcz),
                "samples": int(len(group)),
                "mean_lcz_weight": float(group["lcz_weight"].mean()),
                "t_rmse_k": calc_rmse(group["true_t2m_c"], group["pred_t2m_c"]),
                "t_mae_k": calc_mae(group["true_t2m_c"], group["pred_t2m_c"]),
                "t_mess": calc_mess(group["true_t2m_c"], group["pred_t2m_c"], group["Tair"]),
                "q_rmse_gkg": calc_rmse(q_true_gkg, q_pred_gkg),
                "q_mae_gkg": calc_mae(q_true_gkg, q_pred_gkg),
                "q_mess": calc_mess(q_true_gkg, q_pred_gkg, q_base_gkg),
                "td_rmse_k": calc_rmse(group["true_td2m_c"], group["pred_td2m_c"]),
                "td_mae_k": calc_mae(group["true_td2m_c"], group["pred_td2m_c"]),
                "td_mess": calc_mess(group["true_td2m_c"], group["pred_td2m_c"], group["baseline_td2m_c"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["city", "lcz_class"]).reset_index(drop=True)


def main():
    args = parse_args()
    pred_path = Path(args.predictions)
    dataset_root = Path(args.dataset_root)

    merged = prepare_predictions(pred_path, dataset_root, args.has_timestamps, split=args.split)
    summary = city_lcz_table(merged)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv, index=False)
    Path(args.output_json).write_text(summary.to_json(orient="records", indent=2))
    print(f"Wrote {args.output_csv}")
    print(f"Wrote {args.output_json}")
    print(summary.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
