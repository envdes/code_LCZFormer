"""Shared helpers for LCZ sequence inference evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.tools import calculate_mae, calculate_r2, calculate_rmse


def load_city_timeline(dataset_root: Path, city: str, split: str = "test") -> pd.DataFrame:
    """Sorted unique (timestamp_mcdate, timestamp_mcsec) of LCZ 1-10 rows, as the dataloader sees them."""
    parquet_path = dataset_root / city / "parquet" / f"{split}.parquet"
    ts = pd.read_parquet(parquet_path, columns=["timestamp_mcdate", "timestamp_mcsec", "lcz_class"])
    ts = ts[ts["lcz_class"].between(1, 10)]
    return (
        ts[["timestamp_mcdate", "timestamp_mcsec"]]
        .drop_duplicates()
        .sort_values(["timestamp_mcdate", "timestamp_mcsec"])
        .reset_index(drop=True)
        .astype(np.int64)
    )


def add_absolute_timestamps(
    pred_df: pd.DataFrame,
    dataset_root: Path,
    *,
    split: str = "test",
) -> pd.DataFrame:
    """Map (start_mcdate, start_mcsec, step_in_seq) to absolute hourly timestamps.

    ``split`` is the parquet file stem (e.g. ``test`` or ``future_2070to2074_test``).
    """
    out_parts: list[pd.DataFrame] = []
    for city, group in pred_df.groupby("city", sort=False):
        ts = load_city_timeline(Path(dataset_root), city, split)
        dates = ts["timestamp_mcdate"].to_numpy()
        secs = ts["timestamp_mcsec"].to_numpy()
        index = pd.MultiIndex.from_arrays([dates, secs])
        start_idx = index.get_indexer(
            pd.MultiIndex.from_arrays(
                [group["start_mcdate"].to_numpy(dtype=np.int64), group["start_mcsec"].to_numpy(dtype=np.int64)]
            )
        )
        if np.any(start_idx < 0):
            raise KeyError(f"Prediction start timestamps not found in {split}.parquet for city={city}")
        abs_idx = start_idx + group["step_in_seq"].to_numpy(dtype=np.int64)
        if np.any(abs_idx >= len(dates)):
            raise ValueError(f"Timestamp index overflow for city={city}")
        g = group.copy()
        g["timestamp_mcdate"] = dates[abs_idx]
        g["timestamp_mcsec"] = secs[abs_idx]
        out_parts.append(g)
    return pd.concat(out_parts, ignore_index=True)


def batch_prediction_frame(
    pred_phys: np.ndarray,
    true_phys: np.ndarray,
    lcz_mask: np.ndarray,
    lcz_weight: np.ndarray,
    city_idx: np.ndarray,
    start_mcdate: np.ndarray,
    start_mcsec: np.ndarray,
    city_names: list[str],
    target_names: list[str],
) -> pd.DataFrame:
    """Vectorized long-format rows for one batch ([B, T, L, C] arrays), valid LCZ slots only.

    Row order matches the former nested loops (batch, step, lcz).
    """
    batch_size, seq_len, n_lcz, _ = pred_phys.shape
    b_idx, t_idx, l_idx = np.nonzero(np.broadcast_to(lcz_mask.astype(bool)[:, None, :], (batch_size, seq_len, n_lcz)))
    idx_t = target_names.index("target_t2m_c")
    idx_q = target_names.index("target_q2m_kgkg")
    idx_td = target_names.index("target_td2m_c")
    pred = pred_phys[b_idx, t_idx, l_idx]
    true = true_phys[b_idx, t_idx, l_idx]
    city_arr = np.asarray(city_names, dtype=object)[np.asarray(city_idx, dtype=np.int64)[b_idx]]
    return pd.DataFrame(
        {
            "city": city_arr,
            "start_mcdate": np.asarray(start_mcdate, dtype=np.int64)[b_idx],
            "start_mcsec": np.asarray(start_mcsec, dtype=np.int64)[b_idx],
            "step_in_seq": t_idx.astype(np.int64),
            "lcz_class": (l_idx + 1).astype(np.int64),
            "lcz_weight": np.asarray(lcz_weight, dtype=np.float64)[b_idx, l_idx],
            "pred_t2m_c": pred[:, idx_t].astype(np.float64),
            "pred_q2m_kgkg": pred[:, idx_q].astype(np.float64),
            "pred_td2m_c": pred[:, idx_td].astype(np.float64),
            "true_t2m_c": true[:, idx_t].astype(np.float64),
            "true_q2m_kgkg": true[:, idx_q].astype(np.float64),
            "true_td2m_c": true[:, idx_td].astype(np.float64),
        }
    )


def dedupe_predictions(pred_df: pd.DataFrame, *, strategy: str = "mean") -> pd.DataFrame:
    """Collapse sliding-window duplicates to one row per (city, timestamp, lcz_class)."""
    if strategy != "mean":
        raise ValueError(f"Unsupported dedupe strategy: {strategy}")

    key_cols = ["city", "timestamp_mcdate", "timestamp_mcsec", "lcz_class"]
    value_cols = [
        "pred_t2m_c",
        "pred_q2m_kgkg",
        "pred_td2m_c",
        "true_t2m_c",
        "true_q2m_kgkg",
        "true_td2m_c",
        "lcz_weight",
    ]
    agg = {col: "mean" for col in value_cols if col.startswith("pred") or col == "lcz_weight"}
    agg.update({col: "first" for col in value_cols if col.startswith("true")})
    return pred_df.groupby(key_cols, as_index=False).agg(agg)


def check_loader_matches_checkpoint(loader_meta: dict, ckpt_meta: dict, *, rtol: float = 1e-5) -> None:
    """Fail fast if data was normalized differently from training.

    get_data() re-fits scalers on the training cities; if inference selects different cities
    (holdout / selected cities) the inputs no longer match what the model was trained on.
    """
    for key in ("forcing_feature_names", "surface_feature_names", "target_names", "city_names"):
        if key in ckpt_meta and list(loader_meta.get(key, [])) != list(ckpt_meta[key]):
            raise ValueError(
                f"Data/checkpoint mismatch in {key}: loader={loader_meta.get(key)} checkpoint={ckpt_meta[key]}. "
                "Use the same --holdout-city / --selected-cities / feature sets as in training."
            )
    for key in ("forcing_scaler", "surface_scaler", "target_scaler", "target_abs_scaler"):
        if key not in ckpt_meta:
            continue
        for stat, ref in ckpt_meta[key].items():
            if not np.allclose(loader_meta[key][stat], ref, rtol=rtol, atol=1e-8):
                raise ValueError(
                    f"Data/checkpoint mismatch in {key}.{stat}: the dataset at --datapath was normalized "
                    "differently from training (different cities or changed parquet files)."
                )


def collect_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": calculate_rmse(y_true, y_pred),
        "mae": calculate_mae(y_true, y_pred),
        "r2": calculate_r2(y_true, y_pred),
    }


def summarize_prediction_frame(
    pred_df: pd.DataFrame,
    target_names: list[str],
    city_names: list[str],
) -> dict:
    """Compute per-LCZ and urban-weighted metrics from a deduplicated prediction frame."""
    name_map = {
        "target_t2m_c": ("true_t2m_c", "pred_t2m_c"),
        "target_q2m_kgkg": ("true_q2m_kgkg", "pred_q2m_kgkg"),
        "target_td2m_c": ("true_td2m_c", "pred_td2m_c"),
    }

    summary: dict = {"per_lcz": {}, "urban_weighted": {}}
    for target in target_names:
        true_col, pred_col = name_map[target]
        summary["per_lcz"][target] = collect_metrics(
            pred_df[true_col].to_numpy(),
            pred_df[pred_col].to_numpy(),
        )

    keys = ["city", "timestamp_mcdate", "timestamp_mcsec"]
    work = pred_df[pred_df["city"].isin(city_names)]
    if not work.empty:
        weights = work["lcz_weight"].to_numpy(dtype=np.float64)
        weight_sum = work.groupby(keys, sort=False)["lcz_weight"].transform("sum").to_numpy(dtype=np.float64)
        norm_w = weights / np.maximum(weight_sum, 1e-6)
        weighted = {"city": work["city"].to_numpy(), "timestamp_mcdate": work["timestamp_mcdate"].to_numpy(),
                    "timestamp_mcsec": work["timestamp_mcsec"].to_numpy()}
        for target in target_names:
            true_col, pred_col = name_map[target]
            weighted[true_col] = work[true_col].to_numpy(dtype=np.float64) * norm_w
            weighted[pred_col] = work[pred_col].to_numpy(dtype=np.float64) * norm_w
        urban = pd.DataFrame(weighted).groupby(keys, sort=False).sum().reset_index()
        for city in city_names:
            city_urban = urban[urban["city"] == city]
            if city_urban.empty:
                continue
            summary["urban_weighted"][city] = {}
            for target in target_names:
                true_col, pred_col = name_map[target]
                summary["urban_weighted"][city][target] = collect_metrics(
                    city_urban[true_col].to_numpy(), city_urban[pred_col].to_numpy()
                )
    return summary


def attach_forcing_baselines(
    pred_df: pd.DataFrame,
    dataset_root: Path,
    *,
    split: str = "test",
) -> pd.DataFrame:
    """Join Tair/Qair/PSurf from parquet for MESS baselines."""
    baseline_cols = ["timestamp_mcdate", "timestamp_mcsec", "lcz_class", "Tair", "Qair", "PSurf"]
    parts = []
    for city, group in pred_df.groupby("city", sort=False):
        truth = pd.read_parquet(
            dataset_root / city / "parquet" / f"{split}.parquet",
            columns=baseline_cols,
        )
        truth = truth[truth["lcz_class"] > 0]
        merged = group.merge(
            truth,
            on=["timestamp_mcdate", "timestamp_mcsec", "lcz_class"],
            how="left",
            validate="many_to_one",
        )
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)
