"""LCZ parquet dataloader for lcz_transformer_paper_1h schema."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

N_LCZ = 10
CACHE_FORMAT_VERSION = 2
DEFAULT_SURFACE_DROP = {
    "EM_PERROAD",
    "EM_IMPROAD",
    "EM_WALL",
    "ALB_PERROAD_DIR",
    "ALB_IMPROAD_DIR",
    "WTROAD_PERV",
}
PAPER_FORCING_FEATURES = {
    "FSDSVD",
    "FSDSVI",
    "FSDSVD_dif",
    "FSDSVI_dif",
    "Rainf",
    "Snowf",
    "Wind_E",
    "Wind_N",
    "Tair",
    "Qair",
    "PSurf",
    "LWdown",
    "Zbot",
    "lat",
    "lon",
    "cosz",
}
CONDITION_FORCING_FEATURES = [
    "cond_doy_sin",
    "cond_doy_cos",
    "cond_hour_sin",
    "cond_hour_cos",
    "cond_daylight",
    "cond_swdown",
    "cond_wind_speed",
    "cond_qair",
    "cond_dewpoint_depression",
]
ROLLING_FORCING_FEATURES = [
    "roll_tair_24",
    "roll_tair_72",
    "roll_swdown_24",
    "roll_wind_24",
    "roll_qair_24",
]
PAPER_SURFACE_FEATURES = {
    "CANYON_HWR",
    "WTLUNIT_ROOF",
    "WTROAD_PERV",
    "EM_ROOF",
    "EM_WALL",
    "ALB_ROOF_DIR",
    "ALB_WALL_DIR",
    "TK_ROOF",
    "TK_WALL",
    "TK_IMPROAD",
    "CV_ROOF",
    "CV_WALL",
    "CV_IMPROAD",
}
CORE_SURFACE_FEATURES = {
    "CANYON_HWR",
    "HT_ROOF",
    "WALL_TO_PLAN_AREA_RATIO",
    "WTLUNIT_ROOF",
    "TK_ROOF",
    "TK_WALL",
    "TK_IMPROAD",
    "CV_ROOF",
    "CV_WALL",
    "CV_IMPROAD",
    "THICK_ROOF",
    "THICK_WALL",
    "T_BUILDING_MIN",
    "WIND_HGT_CANYON",
    "PCT_URBAN",
}
META_COLS = {
    "city",
    "case_name",
    "timestamp_mcdate",
    "timestamp_mcsec",
    "year",
    "split",
    "landunit_index",
    "landunit_type",
    "lcz_class",
    "lat",
    "lon",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _year_range(split_spec: list[int]) -> tuple[int, int]:
    if len(split_spec) == 2 and all(isinstance(x, int) for x in split_spec):
        return int(split_spec[0]), int(split_spec[1])
    raise ValueError(f"Unsupported split spec: {split_spec}")


def _resolve_cities(
    datapath: Path,
    holdout_city: str | None,
    selected_cities: list[str] | None,
    test_split: str = "test",
) -> tuple[list[str], list[str], str]:
    root_meta = _load_json(datapath / "metadata.json")
    all_cities = list(root_meta["cities"])

    if selected_cities is not None:
        all_cities = [c for c in all_cities if c in selected_cities]

    if holdout_city is None:
        train_cities = list(all_cities)
        test_cities = list(all_cities)
    elif holdout_city not in root_meta.get("leave_one_city_out", {}):
        train_cities = [c for c in all_cities if c != holdout_city]
        test_cities = [holdout_city]
    else:
        loco = root_meta["leave_one_city_out"][holdout_city]
        train_cities = [c for c in loco["train_cities"] if c in all_cities]
        test_cities = [loco["test_city"]]

    if test_split != "test":
        available = [
            city
            for city in test_cities
            if (datapath / city / "parquet" / f"{test_split}.parquet").exists()
        ]
        if not available:
            raise FileNotFoundError(
                f"No parquet files found for split={test_split!r} under {datapath}"
            )
        missing = sorted(set(test_cities) - set(available))
        if missing:
            print(f"[dataloader] skip cities without {test_split}: {missing}", flush=True)
        test_cities = available

    return train_cities, test_cities, test_split


def _feature_groups(city_meta: dict) -> tuple[list[str], list[str], list[str]]:
    groups = city_meta["feature_groups"]
    return (
        list(groups["dynamic_forcing"]),
        list(groups["surface_params"]),
        list(groups["targets"]),
    )


def _select_forcing_feature_set(forcing_names: list[str], feature_set: str) -> list[str]:
    if feature_set == "all":
        return forcing_names
    if feature_set == "paper":
        selected = [name for name in forcing_names if name in PAPER_FORCING_FEATURES]
        missing = sorted(PAPER_FORCING_FEATURES - set(selected))
        if missing:
            raise KeyError(f"Paper forcing features missing from metadata: {missing}")
        return selected
    if feature_set == "condition":
        return forcing_names + CONDITION_FORCING_FEATURES
    if feature_set == "condition_roll":
        return forcing_names + CONDITION_FORCING_FEATURES + ROLLING_FORCING_FEATURES
    raise ValueError(
        f"Unsupported forcing_feature_set={feature_set!r}; use all, paper, condition, or condition_roll."
    )


def _select_surface_feature_set(surface_names: list[str], feature_set: str) -> list[str]:
    if feature_set == "all":
        return surface_names
    if feature_set == "core":
        selected = [name for name in surface_names if name in CORE_SURFACE_FEATURES]
        missing = sorted(CORE_SURFACE_FEATURES - set(selected))
        if missing:
            raise KeyError(f"Core surface features missing from metadata: {missing}")
        return selected
    if feature_set == "paper":
        selected = [name for name in surface_names if name in PAPER_SURFACE_FEATURES]
        missing = sorted(PAPER_SURFACE_FEATURES - set(selected))
        if missing:
            raise KeyError(f"Paper surface features missing from metadata: {missing}")
        return selected
    raise ValueError(f"Unsupported surface_feature_set={feature_set!r}; use all, core, or paper.")


def _fit_scaler(values: np.ndarray) -> dict[str, list[float]]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std_safe = np.where(std <= 1e-8, 1.0, std)
    z = (values - mean) / std_safe
    zmin = z.min(axis=0)
    zmax = z.max(axis=0)
    span = np.where((zmax - zmin) <= 1e-8, 1.0, zmax - zmin)
    return {
        "mean": mean.astype(np.float64).tolist(),
        "std_safe": std_safe.astype(np.float64).tolist(),
        "zmin": zmin.astype(np.float64).tolist(),
        "zmax": zmax.astype(np.float64).tolist(),
        "span_safe": span.astype(np.float64).tolist(),
    }


def _transform(values: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std_safe = np.asarray(scaler["std_safe"], dtype=np.float32)
    zmin = np.asarray(scaler["zmin"], dtype=np.float32)
    span = np.asarray(scaler["span_safe"], dtype=np.float32)
    z = (values - mean) / std_safe
    return (2.0 * (z - zmin) / span - 1.0).astype(np.float32)


def _ensure_feature_columns(df: pd.DataFrame, names: list[str], ref_df: pd.DataFrame) -> pd.DataFrame:
    missing = [n for n in names if n not in df.columns]
    if not missing:
        return df
    raise KeyError(
        "Missing required feature columns in split parquet: "
        f"{missing}. Rebuild the split with the latest LCZ85+USURF schema; "
        "do not fill future/test features from training data."
    )


def _dewpoint_c_np(temp_c: np.ndarray, qair: np.ndarray, psurf_pa: np.ndarray) -> np.ndarray:
    vapor_pa = (qair * psurf_pa) / np.clip(0.622 + 0.378 * qair, 1e-12, None)
    vapor_hpa = np.clip(vapor_pa / 100.0, 1e-6, None)
    gamma = np.log(vapor_hpa / 6.112)
    return 243.04 * gamma / (17.625 - gamma)


def _add_condition_forcing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add label-free dynamic condition features for residual adapters."""
    out = df.copy()
    dates = out["timestamp_mcdate"].to_numpy(dtype=np.int64)
    years = dates // 10000
    months = (dates // 100) % 100
    days = dates % 100
    dt = pd.to_datetime(
        {
            "year": years,
            "month": months,
            "day": days,
        },
        errors="raise",
    )
    doy = dt.dt.dayofyear.to_numpy(dtype=np.float64)
    hour = out["timestamp_mcsec"].to_numpy(dtype=np.float64) / 3600.0
    out["cond_doy_sin"] = np.sin(2.0 * np.pi * doy / 365.0)
    out["cond_doy_cos"] = np.cos(2.0 * np.pi * doy / 365.0)
    out["cond_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["cond_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    if "cosz" in out:
        out["cond_daylight"] = (out["cosz"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64)
    else:
        out["cond_daylight"] = ((hour >= 6.0) & (hour <= 18.0)).astype(np.float64)
    if "SWdown" in out:
        swdown = out["SWdown"].to_numpy(dtype=np.float64)
    else:
        sw_cols = [c for c in ("FSDSVD", "FSDSVI", "FSDSVD_dif", "FSDSVI_dif") if c in out]
        swdown = out[sw_cols].sum(axis=1).to_numpy(dtype=np.float64) if sw_cols else np.zeros(len(out))
    out["cond_swdown"] = swdown
    if "Wind" in out:
        wind = out["Wind"].to_numpy(dtype=np.float64)
    elif "Wind_E" in out and "Wind_N" in out:
        wind = np.hypot(out["Wind_E"].to_numpy(dtype=np.float64), out["Wind_N"].to_numpy(dtype=np.float64))
    else:
        wind = np.zeros(len(out))
    out["cond_wind_speed"] = wind
    qair = out["Qair"].to_numpy(dtype=np.float64)
    tair = out["Tair"].to_numpy(dtype=np.float64)
    psurf = out["PSurf"].to_numpy(dtype=np.float64)
    out["cond_qair"] = qair
    out["cond_dewpoint_depression"] = tair - _dewpoint_c_np(tair, qair, psurf)
    return out


def _add_rolling_forcing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add label-free rolling means of key forcing drivers per city timeline."""
    parts: list[pd.DataFrame] = []
    # Optional drivers: SWdown/Wind may be absent (e.g. paper feature set); select only what exists.
    optional_cols = [c for c in ("SWdown", "FSDSVD", "FSDSVI", "FSDSVD_dif", "FSDSVI_dif", "Wind_E", "Wind_N", "Wind") if c in df]
    for city, city_df in df.groupby("city", sort=False):
        ts = (
            city_df[["timestamp_mcdate", "timestamp_mcsec", "Tair", "Qair", *optional_cols]]
            .drop_duplicates(["timestamp_mcdate", "timestamp_mcsec"])
            .sort_values(["timestamp_mcdate", "timestamp_mcsec"])
            .reset_index(drop=True)
        )
        if "Wind" in ts:
            wind = ts["Wind"].astype(np.float64)
        elif "Wind_E" in ts and "Wind_N" in ts:
            wind = pd.Series(
                np.hypot(ts["Wind_E"].to_numpy(dtype=np.float64), ts["Wind_N"].to_numpy(dtype=np.float64)),
                index=ts.index,
            )
        else:
            wind = pd.Series(np.zeros(len(ts)), index=ts.index)
        if "SWdown" in ts:
            swdown = ts["SWdown"].astype(np.float64)
        else:
            sw_cols = [c for c in ("FSDSVD", "FSDSVI", "FSDSVD_dif", "FSDSVI_dif") if c in ts]
            swdown = ts[sw_cols].sum(axis=1).astype(np.float64) if sw_cols else pd.Series(np.zeros(len(ts)), index=ts.index)
        ts["_roll_tair_24"] = ts["Tair"].astype(np.float64).rolling(24, min_periods=1).mean()
        ts["_roll_tair_72"] = ts["Tair"].astype(np.float64).rolling(72, min_periods=1).mean()
        ts["_roll_swdown_24"] = swdown.rolling(24, min_periods=1).mean()
        ts["_roll_wind_24"] = wind.rolling(24, min_periods=1).mean()
        ts["_roll_qair_24"] = ts["Qair"].astype(np.float64).rolling(24, min_periods=1).mean()
        merged = city_df.merge(
            ts[
                [
                    "timestamp_mcdate",
                    "timestamp_mcsec",
                    "_roll_tair_24",
                    "_roll_tair_72",
                    "_roll_swdown_24",
                    "_roll_wind_24",
                    "_roll_qair_24",
                ]
            ],
            on=["timestamp_mcdate", "timestamp_mcsec"],
            how="left",
        )
        merged["roll_tair_24"] = merged["_roll_tair_24"].fillna(merged["Tair"]).astype(np.float64)
        merged["roll_tair_72"] = merged["_roll_tair_72"].fillna(merged["Tair"]).astype(np.float64)
        merged["roll_swdown_24"] = merged["_roll_swdown_24"].fillna(0.0).astype(np.float64)
        merged["roll_wind_24"] = merged["_roll_wind_24"].fillna(0.0).astype(np.float64)
        merged["roll_qair_24"] = merged["_roll_qair_24"].fillna(merged["Qair"]).astype(np.float64)
        parts.append(merged.drop(columns=[c for c in merged.columns if c.startswith("_roll_")]))
    return pd.concat(parts, ignore_index=True)


def _clim_target_names(target_names: list[str]) -> list[str]:
    return [f"__clim_{name}" for name in target_names]


def _store_abs_targets(df: pd.DataFrame, target_names: list[str]) -> pd.DataFrame:
    out = df.copy()
    for name in target_names:
        out[f"__abs_{name}"] = out[name].astype(np.float64)
    return out


def _fit_climatology(train_df: pd.DataFrame, target_names: list[str]) -> pd.DataFrame:
    work = train_df.copy()
    work["_hour"] = (work["timestamp_mcsec"] // 3600).astype(np.int64) % 24
    work["_month"] = ((work["timestamp_mcdate"] // 100) % 100).astype(np.int64)
    idx_t = target_names.index("target_t2m_c")
    idx_q = target_names.index("target_q2m_kgkg")
    idx_td = target_names.index("target_td2m_c")
    work["_clim_t"] = work["target_t2m_c"] - work["Tair"]
    work["_clim_q"] = work["target_q2m_kgkg"] - work["Qair"]
    work["_clim_td"] = work["target_td2m_c"] - _dewpoint_c_np(
        work["Tair"].to_numpy(dtype=np.float64),
        work["Qair"].to_numpy(dtype=np.float64),
        work["PSurf"].to_numpy(dtype=np.float64),
    )
    return (
        work.groupby(["city", "lcz_class", "_hour", "_month"], as_index=False)[["_clim_t", "_clim_q", "_clim_td"]]
        .mean()
        .rename(columns={"_clim_t": "__clim_target_t2m_c", "_clim_q": "__clim_target_q2m_kgkg", "_clim_td": "__clim_target_td2m_c"})
    )


def _apply_climatology(df: pd.DataFrame, clim_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_hour"] = (out["timestamp_mcsec"] // 3600).astype(np.int64) % 24
    out["_month"] = ((out["timestamp_mcdate"] // 100) % 100).astype(np.int64)
    out = out.merge(clim_df, on=["city", "lcz_class", "_hour", "_month"], how="left")
    for col in ("__clim_target_t2m_c", "__clim_target_q2m_kgkg", "__clim_target_td2m_c"):
        out[col] = out[col].fillna(0.0).astype(np.float64)
    return out.drop(columns=["_hour", "_month"])


def _select_features(
    forcing_names: list[str],
    surface_names: list[str],
    train_forcing: np.ndarray,
    train_surface: np.ndarray,
    surface_feature_set: str = "all",
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    keep_forcing = []
    keep_forcing_idx = []
    for i, name in enumerate(forcing_names):
        if train_forcing[:, i].std() > 1e-8:
            keep_forcing.append(name)
            keep_forcing_idx.append(i)

    keep_surface = []
    keep_surface_idx = []
    for i, name in enumerate(surface_names):
        if surface_feature_set == "all" and name in DEFAULT_SURFACE_DROP:
            continue
        if train_surface[:, i].std() > 1e-8:
            keep_surface.append(name)
            keep_surface_idx.append(i)

    return (
        keep_forcing,
        keep_surface,
        train_forcing[:, keep_forcing_idx],
        train_surface[:, keep_surface_idx],
    )


def _pct_urban_fraction(df: pd.DataFrame) -> pd.Series:
    pct = df["PCT_URBAN"].astype(np.float64)
    if pct.max() > 1.5:
        pct = pct / 100.0
    return pct.astype(np.float32)


def _load_split_frames(datapath: Path, cities: list[str], split: str) -> pd.DataFrame:
    root_meta = _load_json(datapath / "metadata.json")
    warmup = root_meta.get("warmup_years")
    parts = []
    for city in cities:
        path = datapath / city / "parquet" / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing parquet split: {path}")
        parts.append(pd.read_parquet(path))
    if not parts:
        raise ValueError("No city parquet files loaded.")
    df = pd.concat(parts, ignore_index=True)
    df = df[df["lcz_class"].between(1, 10)].copy()
    if warmup and isinstance(warmup, list) and len(warmup) == 2:
        df = df[df["year"] > int(warmup[1])].copy()
    df = df.sort_values(["city", "timestamp_mcdate", "timestamp_mcsec", "lcz_class"]).reset_index(drop=True)
    df["pct_urban_frac"] = _pct_urban_fraction(df)
    return df


def _parquet_fingerprint(
    datapath: Path,
    train_cities: list[str],
    test_cities: list[str],
    splits: list[str],
    test_split: str,
) -> str:
    parts: list[str] = []
    for split in sorted(splits):
        cities = train_cities if split in ("train", "val") else test_cities
        for city in sorted(cities):
            path = datapath / city / "parquet" / f"{split}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Missing parquet split: {path}")
            stat = path.stat()
            parts.append(f"{city}/{split}:{stat.st_size}:{int(stat.st_mtime_ns)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _cache_tag(
    fingerprint: str,
    seq_len: int,
    seed: int,
    max_sequences_per_city: int | None,
    holdout_city: str | None,
    selected_cities: list[str] | None,
    target_mode: str = "absolute",
    surface_ablation: str = "none",
    surface_feature_set: str = "all",
    forcing_feature_set: str = "all",
) -> str:
    selected = ",".join(sorted(selected_cities)) if selected_cities else "all"
    holdout = holdout_city or "none"
    max_seq = "all" if max_sequences_per_city is None else str(max_sequences_per_city)
    tag = (
        f"{fingerprint}_sl{seq_len}_sd{seed}_msc{max_seq}_ho{holdout}_sc{selected}"
        f"_tm{target_mode}_sa{surface_ablation}_sf{surface_feature_set}"
    )
    if forcing_feature_set != "all":
        tag += f"_ff{forcing_feature_set}"
    if target_mode == "persistence_residual":
        tag += "_fp1"
    elif target_mode == "forcing_residual":
        tag += "_fr1"
    elif target_mode == "forcing_residual_clim":
        tag += "_frc1"
    # Cache layout version: v2 stores per-timestep arrays + window start indices.
    return tag + f"_cv{CACHE_FORMAT_VERSION}"


def _apply_surface_ablation(
    df: pd.DataFrame,
    surface_names: list[str],
    mode: str,
    seed: int,
) -> pd.DataFrame:
    """Negative controls for LCZ surface validity."""
    if mode == "none":
        return df
    if mode not in ("shuffle_lcz", "urban_mean"):
        raise ValueError(f"Unsupported surface_ablation={mode!r}; use none, shuffle_lcz, or urban_mean.")

    out = df.copy()
    group_keys = ["city", "timestamp_mcdate", "timestamp_mcsec"]
    if mode == "shuffle_lcz":
        rng = np.random.default_rng(seed)
        for _, group in out.groupby(group_keys, sort=False):
            idx = group.index.to_numpy()
            if len(idx) <= 1:
                continue
            shuffled = group.loc[idx, surface_names].to_numpy()[rng.permutation(len(idx))]
            out.loc[idx, surface_names] = shuffled
        return out

    for _, group in out.groupby(group_keys, sort=False):
        idx = group.index.to_numpy()
        weights = group["pct_urban_frac"].to_numpy(dtype=np.float64)
        weights = weights / np.clip(weights.sum(), 1e-12, None)
        mean_surface = (group[surface_names].to_numpy(dtype=np.float64) * weights[:, None]).sum(axis=0)
        out.loc[idx, surface_names] = mean_surface
    return out


def _cache_bundle_dir(cache_dir: Path, tag: str) -> Path:
    return cache_dir / tag


def _save_sequence_cache(bundle_dir: Path, split: str, arrays: dict[str, np.ndarray]) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    out_path = bundle_dir / f"{split}.npz"
    tmp_path = bundle_dir / f"{split}.tmp.npz"
    np.savez_compressed(tmp_path, **arrays)
    tmp_path.replace(out_path)


def _load_sequence_cache(bundle_dir: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(bundle_dir / f"{split}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _abs_target_names(target_names: list[str]) -> list[str]:
    return [f"__abs_{name}" for name in target_names]


def _apply_persistence_residual(df: pd.DataFrame, target_names: list[str]) -> pd.DataFrame:
    """Replace target columns with lag-1 residuals; store absolutes in __abs_* columns."""
    out = df.copy()
    for name in target_names:
        abs_col = f"__abs_{name}"
        out[abs_col] = out[name].astype(np.float64)
        lag = out.groupby(["city", "lcz_class"])[name].shift(1)
        out[name] = (out[name] - lag).fillna(0.0).astype(np.float64)
    return out


def _city_df_to_timestep_arrays(
    city_df: pd.DataFrame,
    forcing_names: list[str],
    surface_names: list[str],
    target_names: list[str],
    *,
    abs_target_names: list[str] | None = None,
    clim_target_names: list[str] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    ts = city_df[["timestamp_mcdate", "timestamp_mcsec"]].drop_duplicates().reset_index(drop=True)
    ts["_tid"] = np.arange(len(ts), dtype=np.int64)
    merged = city_df.merge(ts, on=["timestamp_mcdate", "timestamp_mcsec"], how="inner")

    t_len = len(ts)
    n_surface = len(surface_names)
    n_targets = len(target_names)

    forcing = (
        merged.groupby("_tid", sort=True)
        .first()[forcing_names]
        .to_numpy(dtype=np.float32)
        .reshape(t_len, len(forcing_names))
    )
    surface = np.zeros((t_len, N_LCZ, n_surface), dtype=np.float32)
    targets = np.zeros((t_len, N_LCZ, n_targets), dtype=np.float32)
    frac = np.zeros((t_len, N_LCZ), dtype=np.float32)
    mask = np.zeros((t_len, N_LCZ), dtype=bool)

    tids = merged["_tid"].to_numpy(dtype=np.int64)
    lcz_idx = merged["lcz_class"].to_numpy(dtype=np.int64) - 1
    surface[tids, lcz_idx] = merged[surface_names].to_numpy(dtype=np.float32)
    targets[tids, lcz_idx] = merged[target_names].to_numpy(dtype=np.float32)
    frac[tids, lcz_idx] = merged["pct_urban_frac"].to_numpy(dtype=np.float32)
    mask[tids, lcz_idx] = True

    targets_abs = None
    if abs_target_names is not None:
        targets_abs = np.zeros((t_len, N_LCZ, n_targets), dtype=np.float32)
        targets_abs[tids, lcz_idx] = merged[abs_target_names].to_numpy(dtype=np.float32)

    climatology = None
    if clim_target_names is not None:
        climatology = np.zeros((t_len, N_LCZ, n_targets), dtype=np.float32)
        climatology[tids, lcz_idx] = merged[clim_target_names].to_numpy(dtype=np.float32)

    mcdate = ts["timestamp_mcdate"].to_numpy(dtype=np.int64)
    mcsec = ts["timestamp_mcsec"].to_numpy(dtype=np.int64)
    return forcing, surface, targets, frac, mask, mcdate, mcsec, targets_abs, climatology


def _build_sequences(
    df: pd.DataFrame,
    forcing_names: list[str],
    surface_names: list[str],
    target_names: list[str],
    seq_len: int,
    city_to_idx: dict[str, int],
    max_sequences_per_city: int | None,
    rng: np.random.Generator,
    split_name: str = "data",
    *,
    abs_target_names: list[str] | None = None,
    clim_target_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Build compact sequence arrays.

    Per-timestep arrays (``*_steps``) are stored once per city timeline and windows are
    referenced by ``window_start`` (global row into the concatenated timelines). The
    dataset materializes ``[seq_len, ...]`` windows on access, so memory no longer grows
    with ``seq_len``. Window contents are identical to the previous eager layout.
    """
    step_parts: dict[str, list[np.ndarray]] = {
        "forcing_steps": [],
        "surface_steps": [],
        "targets_steps": [],
        "lcz_frac_steps": [],
        "lcz_mask_steps": [],
        "targets_abs_steps": [],
        "climatology_steps": [],
    }
    window_parts: dict[str, list[np.ndarray]] = {
        "window_start": [],
        "city_idx": [],
        "start_mcdate": [],
        "start_mcsec": [],
        "forcing_prev": [],
    }

    n_cities = df["city"].nunique()
    offset = 0
    t0 = time.perf_counter()
    for i, (city, city_df) in enumerate(df.groupby("city", sort=False), start=1):
        forcing, surface, targets, frac, mask, mcdate, mcsec, targets_abs, climatology = _city_df_to_timestep_arrays(
            city_df,
            forcing_names,
            surface_names,
            target_names,
            abs_target_names=abs_target_names,
            clim_target_names=clim_target_names,
        )
        n_steps = forcing.shape[0]
        if n_steps < seq_len:
            continue

        indices = np.arange(n_steps - seq_len + 1, dtype=np.int64)
        if max_sequences_per_city is not None and len(indices) > max_sequences_per_city:
            indices = np.sort(rng.choice(indices, size=max_sequences_per_city, replace=False))

        step_parts["forcing_steps"].append(forcing)
        step_parts["surface_steps"].append(surface)
        step_parts["targets_steps"].append(targets)
        step_parts["lcz_frac_steps"].append(frac)
        step_parts["lcz_mask_steps"].append(mask)
        if targets_abs is not None:
            step_parts["targets_abs_steps"].append(targets_abs)
            if clim_target_names is None:
                window_parts["forcing_prev"].append(forcing[np.maximum(indices - 1, 0)])
        if climatology is not None:
            step_parts["climatology_steps"].append(climatology)

        window_parts["window_start"].append(indices + offset)
        window_parts["city_idx"].append(np.full(len(indices), city_to_idx[city], dtype=np.int64))
        window_parts["start_mcdate"].append(mcdate[indices])
        window_parts["start_mcsec"].append(mcsec[indices])
        offset += n_steps

        elapsed = time.perf_counter() - t0
        print(
            f"[dataloader] {split_name}: city {i}/{n_cities} {city} "
            f"-> {len(indices):,} sequences ({elapsed:.1f}s elapsed)",
            flush=True,
        )

    if not window_parts["window_start"]:
        raise ValueError("No LCZ sequences were built; check datapath and seq_len.")

    out = {key: np.concatenate(parts, axis=0) for key, parts in {**step_parts, **window_parts}.items() if parts}
    out["seq_len"] = np.asarray(seq_len, dtype=np.int64)
    return out


class LCZSequenceDataset(Dataset):
    """Sliding-window dataset over per-timestep arrays.

    ``__getitem__`` accepts an int (one sample) or a 1-D index batch (list/array/tensor);
    with a batch it gathers all windows in one vectorized indexing op, which is much faster
    than per-sample collation. Use :func:`make_loader` to get batched loading.
    """

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.seq_len = int(arrays["seq_len"])
        self.offsets = torch.arange(self.seq_len, dtype=torch.int64)
        self.window_start = torch.from_numpy(arrays["window_start"])
        self.forcing = torch.from_numpy(arrays["forcing_steps"])
        self.surface = torch.from_numpy(arrays["surface_steps"])
        self.targets = torch.from_numpy(arrays["targets_steps"])
        self.lcz_frac = torch.from_numpy(arrays["lcz_frac_steps"])
        self.lcz_mask = torch.from_numpy(arrays["lcz_mask_steps"])
        self.city_idx = torch.from_numpy(arrays["city_idx"])
        self.start_mcdate = torch.from_numpy(arrays["start_mcdate"])
        self.start_mcsec = torch.from_numpy(arrays["start_mcsec"])
        self.has_persistence = "targets_abs_steps" in arrays and "forcing_prev" in arrays
        self.has_climatology = "climatology_steps" in arrays
        if "targets_abs_steps" in arrays:
            self.targets_abs = torch.from_numpy(arrays["targets_abs_steps"])
        if self.has_persistence:
            self.forcing_prev = torch.from_numpy(arrays["forcing_prev"])
        if self.has_climatology:
            self.climatology = torch.from_numpy(arrays["climatology_steps"])

    def __len__(self) -> int:
        return self.window_start.shape[0]

    def __getitem__(self, idx):
        if not isinstance(idx, int):
            idx = torch.as_tensor(idx, dtype=torch.int64)
        start = self.window_start[idx]
        window = start.unsqueeze(-1) + self.offsets  # [seq_len] or [B, seq_len]
        items = (
            self.forcing[window],
            self.surface[start],
            self.lcz_frac[start],
            self.lcz_mask[start],
            self.targets[window],
            self.city_idx[idx],
            self.start_mcdate[idx],
            self.start_mcsec[idx],
        )
        if self.has_persistence:
            items = items + (self.targets_abs[window], self.forcing_prev[idx])
        elif self.has_climatology:
            items = items + (self.targets_abs[window], self.climatology[window])
        return items


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    """Batched loader: each fetch indexes a whole batch at once (same batch order as
    ``DataLoader(dataset, batch_size, shuffle)``, since that also wraps a BatchSampler)."""
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(
        dataset,
        sampler=BatchSampler(sampler, batch_size=batch_size, drop_last=False),
        batch_size=None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def get_data(
    datapath: str | Path,
    bs: int = 64,
    seq_len: int = 8,
    holdout_city: str | None = None,
    selected_cities: list[str] | None = None,
    max_sequences_per_city: int | None = None,
    num_workers: int = 4,
    seed: int = 41,
    cache_dir: str | Path | None = None,
    rebuild_cache: bool = False,
    target_mode: str = "absolute",
    surface_ablation: str = "none",
    surface_feature_set: str = "all",
    forcing_feature_set: str = "all",
    test_split: str = "test",
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    if target_mode not in ("absolute", "t_delta", "persistence_residual", "forcing_residual", "forcing_residual_clim"):
        raise ValueError(
            f"Unsupported target_mode={target_mode!r}; "
            "use absolute, t_delta, persistence_residual, forcing_residual, or forcing_residual_clim."
        )
    if surface_ablation not in ("none", "shuffle_lcz", "urban_mean"):
        raise ValueError(
            f"Unsupported surface_ablation={surface_ablation!r}; "
            "use none, shuffle_lcz, or urban_mean."
        )
    if surface_feature_set not in ("all", "core", "paper"):
        raise ValueError(
            f"Unsupported surface_feature_set={surface_feature_set!r}; "
            "use all, core, or paper."
        )
    if forcing_feature_set not in ("all", "paper", "condition", "condition_roll"):
        raise ValueError(
            f"Unsupported forcing_feature_set={forcing_feature_set!r}; "
            "use all, paper, condition, or condition_roll."
        )
    datapath = Path(datapath)
    train_cities, test_cities, test_split = _resolve_cities(
        datapath, holdout_city, selected_cities, test_split=test_split
    )
    all_cities = sorted(set(train_cities + test_cities))

    fingerprint = _parquet_fingerprint(
        datapath,
        train_cities,
        test_cities,
        sorted({split for split in ("train", "val", test_split)}),
        test_split,
    )
    cache_tag = _cache_tag(
        fingerprint,
        seq_len,
        seed,
        max_sequences_per_city,
        holdout_city,
        selected_cities,
        target_mode,
        surface_ablation,
        surface_feature_set,
        forcing_feature_set,
    )
    if test_split != "test":
        cache_tag = f"{cache_tag}_ts{test_split}"
    city_to_idx = {city: i for i, city in enumerate(all_cities)}
    bundle_dir = _cache_bundle_dir(Path(cache_dir), cache_tag) if cache_dir else None
    manifest_path = bundle_dir / "manifest.json" if bundle_dir else None

    if (
        bundle_dir is not None
        and not rebuild_cache
        and manifest_path is not None
        and manifest_path.exists()
        and all((bundle_dir / f"{split}.npz").exists() for split in ("train", "val", test_split))
    ):
        print(f"[dataloader] loading cached sequences from {bundle_dir}", flush=True)
        t0 = time.perf_counter()
        manifest = _load_json(manifest_path)
        train_arrays = _load_sequence_cache(bundle_dir, "train")
        val_arrays = _load_sequence_cache(bundle_dir, "val")
        test_arrays = _load_sequence_cache(bundle_dir, test_split)
        meta = dict(manifest["meta"])
        print(
            f"[dataloader] cache hit: train={len(train_arrays['window_start']):,} "
            f"val={len(val_arrays['window_start']):,} test={len(test_arrays['window_start']):,} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    else:
        sample_meta = _load_json(datapath / train_cities[0] / "metadata.json")
        forcing_names, surface_names, target_names = _feature_groups(sample_meta)
        forcing_names = _select_forcing_feature_set(forcing_names, forcing_feature_set)
        surface_names = _select_surface_feature_set(surface_names, surface_feature_set)

        train_df = _load_split_frames(datapath, train_cities, "train")
        val_df = _load_split_frames(datapath, train_cities, "val")
        test_df = _load_split_frames(datapath, test_cities, test_split)
        if forcing_feature_set in ("condition", "condition_roll"):
            train_df = _add_condition_forcing_features(train_df)
            val_df = _add_condition_forcing_features(val_df)
            test_df = _add_condition_forcing_features(test_df)
        if forcing_feature_set == "condition_roll":
            train_df = _add_rolling_forcing_features(train_df)
            val_df = _add_rolling_forcing_features(val_df)
            test_df = _add_rolling_forcing_features(test_df)

        if surface_ablation != "none":
            train_df = _apply_surface_ablation(train_df, surface_names, surface_ablation, seed)
            val_df = _apply_surface_ablation(val_df, surface_names, surface_ablation, seed + 1)
            test_df = _apply_surface_ablation(test_df, surface_names, surface_ablation, seed + 2)

        abs_target_names: list[str] | None = None
        clim_target_names: list[str] | None = None
        if target_mode == "persistence_residual":
            train_df = _apply_persistence_residual(train_df, target_names)
            val_df = _apply_persistence_residual(val_df, target_names)
            test_df = _apply_persistence_residual(test_df, target_names)
            abs_target_names = _abs_target_names(target_names)
        elif target_mode == "forcing_residual_clim":
            clim_df = _fit_climatology(train_df, target_names)
            train_df = _store_abs_targets(train_df, target_names)
            val_df = _store_abs_targets(val_df, target_names)
            test_df = _store_abs_targets(test_df, target_names)
            train_df = _apply_climatology(train_df, clim_df)
            val_df = _apply_climatology(val_df, clim_df)
            test_df = _apply_climatology(test_df, clim_df)
            abs_target_names = _abs_target_names(target_names)
            clim_target_names = _clim_target_names(target_names)

        train_forcing_raw = train_df[forcing_names].to_numpy(dtype=np.float64)
        train_surface_raw = train_df[surface_names].to_numpy(dtype=np.float64)
        forcing_names, surface_names, train_forcing_raw, train_surface_raw = _select_features(
            forcing_names, surface_names, train_forcing_raw, train_surface_raw, surface_feature_set
        )

        forcing_scaler = _fit_scaler(train_forcing_raw)
        surface_scaler = _fit_scaler(train_surface_raw)

        idx_t = target_names.index("target_t2m_c")
        idx_q = target_names.index("target_q2m_kgkg")
        idx_td = target_names.index("target_td2m_c")

        def _raw_targets(df: pd.DataFrame) -> np.ndarray:
            arr = df[target_names].to_numpy(dtype=np.float64).copy()
            if target_mode == "t_delta":
                arr[:, idx_t] -= df.get("__raw_Tair", df["Tair"]).to_numpy(dtype=np.float64)
            elif target_mode == "forcing_residual":
                tair = df.get("__raw_Tair", df["Tair"]).to_numpy(dtype=np.float64)
                qair = df.get("__raw_Qair", df["Qair"]).to_numpy(dtype=np.float64)
                psurf = df.get("__raw_PSurf", df["PSurf"]).to_numpy(dtype=np.float64)
                arr[:, idx_t] -= tair
                arr[:, idx_q] -= qair
                arr[:, idx_td] -= _dewpoint_c_np(tair, qair, psurf)
            elif target_mode == "forcing_residual_clim":
                tair = df.get("__raw_Tair", df["Tair"]).to_numpy(dtype=np.float64)
                qair = df.get("__raw_Qair", df["Qair"]).to_numpy(dtype=np.float64)
                psurf = df.get("__raw_PSurf", df["PSurf"]).to_numpy(dtype=np.float64)
                arr[:, idx_t] -= tair + df["__clim_target_t2m_c"].to_numpy(dtype=np.float64)
                arr[:, idx_q] -= qair + df["__clim_target_q2m_kgkg"].to_numpy(dtype=np.float64)
                arr[:, idx_td] -= _dewpoint_c_np(tair, qair, psurf) + df["__clim_target_td2m_c"].to_numpy(
                    dtype=np.float64
                )
            return arr

        target_scaler = _fit_scaler(_raw_targets(train_df))
        target_abs_scaler = None
        if target_mode in ("persistence_residual", "forcing_residual_clim"):
            assert abs_target_names is not None
            target_abs_scaler = _fit_scaler(train_df[abs_target_names].to_numpy(dtype=np.float64))

        for split_df in (train_df, val_df, test_df):
            for name in ("Tair", "Qair", "PSurf"):
                if name in split_df.columns:
                    split_df[f"__raw_{name}"] = split_df[name].to_numpy(dtype=np.float64)

        train_forcing = _transform(train_df[forcing_names].to_numpy(dtype=np.float64), forcing_scaler)
        val_df = _ensure_feature_columns(val_df, forcing_names, train_df)
        test_df = _ensure_feature_columns(test_df, forcing_names, train_df)
        val_forcing = _transform(val_df[forcing_names].to_numpy(dtype=np.float64), forcing_scaler)
        test_forcing = _transform(test_df[forcing_names].to_numpy(dtype=np.float64), forcing_scaler)
        train_df[forcing_names] = train_forcing
        val_df[forcing_names] = val_forcing
        test_df[forcing_names] = test_forcing

        train_surface = _transform(train_df[surface_names].to_numpy(dtype=np.float64), surface_scaler)
        val_df = _ensure_feature_columns(val_df, surface_names, train_df)
        test_df = _ensure_feature_columns(test_df, surface_names, train_df)
        val_surface = _transform(val_df[surface_names].to_numpy(dtype=np.float64), surface_scaler)
        test_surface = _transform(test_df[surface_names].to_numpy(dtype=np.float64), surface_scaler)
        train_df[surface_names] = train_surface
        val_df[surface_names] = val_surface
        test_df[surface_names] = test_surface

        train_targets = _transform(_raw_targets(train_df), target_scaler)
        val_targets = _transform(_raw_targets(val_df), target_scaler)
        test_targets = _transform(_raw_targets(test_df), target_scaler)
        train_df[target_names] = train_targets
        val_df[target_names] = val_targets
        test_df[target_names] = test_targets

        if target_mode in ("persistence_residual", "forcing_residual_clim"):
            assert abs_target_names is not None and target_abs_scaler is not None
            for split_df in (train_df, val_df, test_df):
                abs_scaled = _transform(split_df[abs_target_names].to_numpy(dtype=np.float64), target_abs_scaler)
                for i, col in enumerate(abs_target_names):
                    split_df[col] = abs_scaled[:, i]

        rng = np.random.default_rng(seed)
        print("[dataloader] building train sequences...", flush=True)
        seq_kwargs = {"abs_target_names": abs_target_names, "clim_target_names": clim_target_names}
        train_arrays = _build_sequences(
            train_df, forcing_names, surface_names, target_names, seq_len, city_to_idx,
            max_sequences_per_city, rng, split_name="train", **seq_kwargs,
        )
        print("[dataloader] building val sequences...", flush=True)
        val_arrays = _build_sequences(
            val_df, forcing_names, surface_names, target_names, seq_len, city_to_idx,
            max_sequences_per_city, rng, split_name="val", **seq_kwargs,
        )
        print(f"[dataloader] building {test_split} sequences...", flush=True)
        test_arrays = _build_sequences(
            test_df, forcing_names, surface_names, target_names, seq_len, city_to_idx,
            max_sequences_per_city, rng, split_name=test_split, **seq_kwargs,
        )

        meta = {
            "forcing_feature_names": forcing_names,
            "surface_feature_names": surface_names,
            "target_names": target_names,
            "forcing_scaler": forcing_scaler,
            "surface_scaler": surface_scaler,
            "target_scaler": target_scaler,
            "city_names": all_cities,
            "n_cities": len(all_cities),
            "city_to_idx": city_to_idx,
            "train_cities": train_cities,
            "test_cities": test_cities,
            "test_split": test_split,
            "seq_len": seq_len,
            "n_lcz": N_LCZ,
            "max_sequences_per_city": max_sequences_per_city,
            "target_mode": target_mode,
            "surface_ablation": surface_ablation,
            "surface_feature_set": surface_feature_set,
            "forcing_feature_set": forcing_feature_set,
            "tair_forcing_index": forcing_names.index("Tair"),
        }
        if target_abs_scaler is not None:
            meta["target_abs_scaler"] = target_abs_scaler

        if bundle_dir is not None:
            print(f"[dataloader] saving sequence cache to {bundle_dir}", flush=True)
            t0 = time.perf_counter()
            _save_sequence_cache(bundle_dir, "train", train_arrays)
            _save_sequence_cache(bundle_dir, "val", val_arrays)
            _save_sequence_cache(bundle_dir, test_split, test_arrays)
            manifest_path.write_text(
                json.dumps(
                    {
                        "cache_tag": cache_tag,
                        "fingerprint": fingerprint,
                        "meta": meta,
                    },
                    indent=2,
                )
            )
            print(f"[dataloader] cache saved ({time.perf_counter() - t0:.1f}s)", flush=True)

    train_loader = make_loader(LCZSequenceDataset(train_arrays), bs, shuffle=True, num_workers=num_workers)
    val_loader = make_loader(LCZSequenceDataset(val_arrays), bs, shuffle=False, num_workers=num_workers)
    test_loader = make_loader(LCZSequenceDataset(test_arrays), bs, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, meta
