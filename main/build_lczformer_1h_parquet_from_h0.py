#!/usr/bin/env python3
"""
Rebuild 1h LCZ parquet rows from Table A3 CLMU outputs.

Updates:
  - surface_params from c240929cesm surfdata
  - targets from merged hourly h0 NetCDF (TSA, QBOT, RH2M)
  - dynamic forcing from DATM (hourly linear interpolation)

Schema matches lcz_transformer_paper_1h (10 LCZ rows + optional urban-mean row omitted here;
loader keeps lcz_class 1-10 only).

CLMU simulations run 2015-2054, but 2015-2019 are cold-start spin-up (warmup) and are
excluded from train/val/test parquet by default (see metadata warmup_years).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

NOLEAP_MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
T_BUILDING_MAX_COL = "T_BUILDING_MAX_C"
DEFAULT_TBUILDMAX_STREAM = Path("data/external/tbuildmax.nc")
# CTSM urbantv stream uses ~373.15 K as ocean / missing fill (shows as ~100 C after conversion).
TBUILDMAX_FILL_K = 373.15
TBUILDMAX_VALID_K = (250.0, 370.0)
TBUILDMAX_CAP_C = 45.0
TBUILDMAX_FLOOR_C = 15.0
DEFAULT_RAW_FORCING_ROOT = Path("data/external/DATM")
# UCformer paper split SW: direct/diffuse x visible/NIR (from CESM a2x3h Faxa_sw* fields).
SW_BAND_COLS = [
    "FSDSVD",      # direct visible  (Faxa_swvdr)
    "FSDSVI",      # direct NIR      (Faxa_swndr)
    "FSDSVD_dif",  # diffuse visible (Faxa_swvdf)
    "FSDSVI_dif",  # diffuse NIR     (Faxa_swndf)
]
RAW_SW_SUFFIXES = {
    "FSDSVD": "Faxa_swvdr",
    "FSDSVI": "Faxa_swndr",
    "FSDSVD_dif": "Faxa_swvdf",
    "FSDSVI_dif": "Faxa_swndf",
}
FORCING_COLS = [
    "SWdown",
    *SW_BAND_COLS,
    "LWdown",
    "Rainf",
    "Snowf",
    "Wind_E",
    "Wind_N",
    "Wind",
    "Tair",
    "Qair",
    "PSurf",
    "Zbot",
    "lat",
    "lon",
    "cosz",
    T_BUILDING_MAX_COL,
]
META_COLS = [
    "city",
    "case_name",
    "timestamp_mcdate",
    "timestamp_mcsec",
    "year",
    "split",
    "landunit_index",
    "landunit_type",
    "lcz_class",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Build 1h LCZ parquet from CLMU h0 + DATM + surf")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--hourly-h0", type=Path, required=True, help="Merged 1h LCZ h0 NetCDF")
    parser.add_argument(
        "--start-year",
        type=int,
        default=2020,
        help="First year written to parquet (default 2020; 2015-2019 CLMU spin-up excluded)",
    )
    parser.add_argument("--end-year", type=int, default=2054)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--tbuildmax-stream",
        type=Path,
        default=DEFAULT_TBUILDMAX_STREAM,
        help="CLMU urbantv stream with tbuildmax_LCZ1..10 (T_BUILDING_MAX not in h0 NC)",
    )
    parser.add_argument("--skip-tbuildmax", action="store_true")
    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="Print LCZ mapping diagnosis and exit (no parquet write)",
    )
    parser.add_argument(
        "--raw-forcing-root",
        type=Path,
        default=DEFAULT_RAW_FORCING_ROOT,
        help="Directory with UCformer raw forcing NC ({City}_forcing_from2015to2054.nc)",
    )
    parser.add_argument(
        "--raw-forcing-path",
        type=Path,
        default=None,
        help="Override raw UCformer forcing NC for split SW bands (default: auto from city name)",
    )
    parser.add_argument(
        "--skip-sw-bands",
        action="store_true",
        help="Do not merge split SW bands from raw UCformer forcing",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def noleap_datetime(year: int, doy: int, sec: int) -> tuple[int, int]:
    day = doy
    for month, ndays in enumerate(NOLEAP_MONTH_DAYS, start=1):
        if day <= ndays:
            hour = sec // 3600
            minute = (sec % 3600) // 60
            second = sec % 60
            mcdate = year * 10000 + month * 100 + day
            mcsec = hour * 3600 + minute * 60 + second
            return mcdate, mcsec
        day -= ndays
    raise ValueError(f"Invalid doy={doy} for year={year}")


def mcdate_mcsec_to_index(mcdate: np.ndarray, mcsec: np.ndarray) -> np.ndarray:
    years = mcdate // 10000
    months = (mcdate // 100) % 100
    days = mcdate % 100
    doy = np.zeros_like(years, dtype=np.int64)
    for m in range(1, 13):
        mask = months == m
        if not mask.any():
            continue
        doy[mask] = days[mask] + sum(NOLEAP_MONTH_DAYS[: m - 1])
    return years.astype(np.int64) * 10_000_000 + doy.astype(np.int64) * 10_000 + mcsec.astype(np.int64)


def dewpoint_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh = np.clip(rh_pct, 1e-3, 100.0)
    gamma = np.log(rh / 100.0 * np.exp((17.625 * temp_c) / (243.04 + temp_c)))
    return (243.04 * gamma) / (17.625 - gamma)


def compute_cosz(lat_deg: float, lon_deg: float, mcdate: int, mcsec: int) -> float:
    year = mcdate // 10000
    month = (mcdate // 100) % 100
    day = mcdate % 100
    hour = mcsec // 3600
    doy = day + sum(NOLEAP_MONTH_DAYS[: month - 1])
    decl = math.radians(23.45) * math.sin(math.radians(360.0 * (284 + doy) / 365.0))
    lat = math.radians(lat_deg)
    ha = math.radians(15.0 * (hour - 12.0))
    cosz = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    return max(0.0, cosz)


def assign_split(year: int, splits: dict, warmup_years: tuple[int, int] | None) -> str | None:
    if warmup_years is not None and warmup_years[0] <= year <= warmup_years[1]:
        return None
    for split_name, spec in splits.items():
        if split_name in {"future_generalization"}:
            continue
        if isinstance(spec, list) and len(spec) == 2:
            if spec[0] <= year <= spec[1]:
                return split_name
    return None


def _warmup_years_from_meta(root_meta: dict) -> tuple[int, int] | None:
    spec = root_meta.get("warmup_years")
    if spec is None:
        return 2015, 2019
    if isinstance(spec, list) and len(spec) == 2:
        return int(spec[0]), int(spec[1])
    return None


def _scalar_value(arr) -> float:
    return float(np.asarray(arr).reshape(-1)[0])


def read_surface_table(surf_path: Path, surface_names: list[str]) -> pd.DataFrame:
    ds = xr.open_dataset(surf_path)
    rows = []
    for lcz_idx in range(10):
        row = {"lcz_class": lcz_idx + 1, "landunit_index": lcz_idx, "landunit_type": lcz_idx + 7}
        for name in surface_names:
            if name not in ds:
                raise KeyError(f"{name} missing in {surf_path}")
            arr = ds[name].isel(numurbl=lcz_idx, lsmlat=0, lsmlon=0).values
            row[name] = _scalar_value(arr)
        rows.append(row)
    ds.close()
    return pd.DataFrame(rows)


def resolve_raw_forcing_path(
    city: str,
    raw_forcing_root: Path = DEFAULT_RAW_FORCING_ROOT,
    override: Path | None = None,
) -> Path | None:
    if override is not None:
        return override if override.exists() else None
    candidate = raw_forcing_root / f"{city}_forcing_from2015to2054.nc"
    return candidate if candidate.exists() else None


def _find_raw_sw_variable(ds: xr.Dataset, suffix: str) -> str:
    matches = [name for name in ds.variables if name.endswith(suffix)]
    if not matches:
        raise KeyError(f"No variable ending with {suffix!r} in raw forcing dataset")
    if len(matches) > 1:
        matches.sort(key=len)
    return matches[0]


_FORCING_TIME_UNITS_RE = re.compile(
    r"(?:days|seconds)\s+since\s+(\d{4})-(\d{2})-(\d{2})(?:\s+\d{2}:\d{2}:\d{2})?",
    re.IGNORECASE,
)


def noleap_day_number_since_2015(year: int, month: int, day: int) -> int:
    """Days elapsed since 2015-01-01 on a no-leap calendar (2015-01-01 -> 0)."""
    days = 0
    for y in range(2015, year):
        days += 365
    for m in range(1, month):
        days += NOLEAP_MONTH_DAYS[m - 1]
    days += day - 1
    return days


def forcing_time_to_seconds(time_values: np.ndarray, units: str) -> np.ndarray:
    """Convert NetCDF time values to seconds since 2015-01-01 00:00:00 (NOLEAP)."""
    units_l = units.lower()
    match = _FORCING_TIME_UNITS_RE.search(units)
    if match is None:
        raise ValueError(f"Unsupported forcing time units: {units!r}")
    ref_y, ref_m, ref_d = (int(match.group(i)) for i in range(1, 4))
    ref_sec = noleap_day_number_since_2015(ref_y, ref_m, ref_d) * 86400.0
    values = time_values.astype(np.float64)
    if "days since" in units_l:
        return ref_sec + values * 86400.0
    if "seconds since" in units_l:
        return ref_sec + values
    raise ValueError(f"Unsupported forcing time units: {units!r}")


def seconds_since_2015_to_mcdate_mcsec(secs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert DATM time (seconds since 2015-01-01 00:00:00, NOLEAP) to mcdate/mcsec."""
    mcdate_list = []
    mcsec_list = []
    for sec_total in secs.astype(np.int64):
        remaining_days, sec_in_day = divmod(int(sec_total), 86400)
        year = 2015
        while True:
            year_days = 365
            if remaining_days >= year_days:
                remaining_days -= year_days
                year += 1
                continue
            month = 1
            day = remaining_days + 1
            for ndays in NOLEAP_MONTH_DAYS:
                if day <= ndays:
                    break
                day -= ndays
                month += 1
            mcdate_list.append(year * 10000 + month * 100 + day)
            mcsec_list.append(sec_in_day)
            break
    return np.asarray(mcdate_list, dtype=np.int64), np.asarray(mcsec_list, dtype=np.int64)


def build_sw_band_frame(raw_forcing_path: Path) -> pd.DataFrame:
    """Read UCformer raw 3-hourly split SW bands (time-only series)."""
    ds = xr.open_dataset(raw_forcing_path, decode_times=False)
    time_units = str(ds["time"].attrs.get("units", "seconds since 2015-01-01 00:00:00"))
    secs = forcing_time_to_seconds(ds["time"].values, time_units)
    mcdate, mcsec = seconds_since_2015_to_mcdate_mcsec(secs)
    idx = mcdate_mcsec_to_index(mcdate, mcsec)
    rows = {
        "_idx": idx,
        "timestamp_mcdate": mcdate,
        "timestamp_mcsec": mcsec,
        "year": (mcdate // 10000).astype(int),
    }
    fill = 1.0e30
    for out_col, suffix in RAW_SW_SUFFIXES.items():
        var_name = _find_raw_sw_variable(ds, suffix)
        values = ds[var_name].values.astype(np.float64)
        values = np.where(values >= fill * 0.9, np.nan, values)
        rows[out_col] = values
    ds.close()

    df = pd.DataFrame(rows).sort_values("_idx").drop_duplicates("_idx", keep="first")
    for col in SW_BAND_COLS:
        df[col] = df[col].interpolate(limit_direction="both").fillna(0.0)
    return df.drop(columns=["_idx"])


def merge_sw_bands(forcing_df: pd.DataFrame, sw_df: pd.DataFrame) -> pd.DataFrame:
    merged = forcing_df.merge(
        sw_df,
        on=["timestamp_mcdate", "timestamp_mcsec", "year"],
        how="left",
        suffixes=("", "_sw"),
    )
    for col in SW_BAND_COLS:
        if col not in merged.columns:
            raise KeyError(f"Missing split SW column {col} after merge")
        merged[col] = merged[col].astype(np.float64)
    if "SWdown" in merged.columns:
        band_sum = merged[SW_BAND_COLS].sum(axis=1)
        valid = band_sum > 0
        if valid.any():
            ratio = (merged.loc[valid, "SWdown"] / band_sum.loc[valid]).median()
            print(f"[sw-bands] median SWdown / sum(bands) = {ratio:.4f} (n={valid.sum()})")
    return merged


def build_forcing_frame(forcing_path: Path, lat: float, lon: float) -> pd.DataFrame:
    ds = xr.open_dataset(forcing_path, decode_times=False)
    time_units = str(ds["time"].attrs.get("units", "seconds since 2015-01-01 00:00:00"))
    secs = forcing_time_to_seconds(ds["time"].values, time_units)
    mcdate, mcsec = seconds_since_2015_to_mcdate_mcsec(secs)
    idx = mcdate_mcsec_to_index(mcdate, mcsec)
    rows = {
        "_idx": idx,
        "timestamp_mcdate": mcdate,
        "timestamp_mcsec": mcsec,
        "year": (mcdate // 10000).astype(int),
    }
    mapping = {
        "SWdown": "SWdown",
        "LWdown": "LWdown",
        "Rainf": "Rainf",
        "Snowf": "Snowf",
        "Wind_E": "Wind_E",
        "Wind_N": "Wind_N",
        "Wind": "Wind",
        "Tair": "Tair",
        "Qair": "Qair",
        "PSurf": "PSurf",
        "Zbot": "Zbot",
    }
    for out_col, src_col in mapping.items():
        arr = ds[src_col]
        while arr.ndim > 1:
            arr = arr.isel(**{d: 0 for d in arr.dims if d != "time"})
        values = arr.values.astype(np.float64)
        if out_col == "Tair":
            values = values - 273.15
        rows[out_col] = values
    ds.close()

    df = pd.DataFrame(rows).sort_values("_idx").drop_duplicates("_idx", keep="first")
    df["lat"] = lat
    df["lon"] = lon
    df["cosz"] = [
        compute_cosz(lat, lon, int(d), int(s)) for d, s in zip(df["timestamp_mcdate"], df["timestamp_mcsec"])
    ]
    return df.drop(columns=["_idx"])


def interpolate_forcing_to_timesteps(forcing_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """Linearly interpolate 3-hourly DATM forcing onto target h0 timestamps."""
    forcing_idx = mcdate_mcsec_to_index(
        forcing_df["timestamp_mcdate"].to_numpy(),
        forcing_df["timestamp_mcsec"].to_numpy(),
    ).astype(np.float64)
    keys = target_df[["timestamp_mcdate", "timestamp_mcsec", "year"]].drop_duplicates().copy()
    keys["_idx"] = mcdate_mcsec_to_index(
        keys["timestamp_mcdate"].to_numpy(),
        keys["timestamp_mcsec"].to_numpy(),
    ).astype(np.float64)
    interp_cols = [c for c in FORCING_COLS if c in forcing_df.columns]
    for col in interp_cols:
        keys[col] = np.interp(keys["_idx"], forcing_idx, forcing_df[col].to_numpy())
    return keys.drop(columns=["_idx"])


def interpolate_forcing_to_hourly(forcing_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for 1-hour target timestamps."""
    return interpolate_forcing_to_timesteps(forcing_df, target_df)


def resolve_urban_landunits(ds: xr.Dataset) -> list[dict[str, int]]:
    """Map h0 landunit indices to LCZ classes using land1d_ityplunit (CLM types 7-16)."""
    if "land1d_ityplunit" in ds:
        types = ds["land1d_ityplunit"].values.astype(int)
    elif "landunit_type" in ds:
        types = np.asarray(ds["landunit_type"].values).astype(int)
    else:
        n_lu = int(ds.sizes.get("landunit", ds["TSA"].sizes.get("landunit", 0)))
        return [
            {"landunit_index": i, "landunit_type": i + 7, "lcz_class": i + 1}
            for i in range(n_lu)
        ]

    rows: list[dict[str, int]] = []
    for i, ltype in enumerate(types):
        ltype = int(ltype)
        if 7 <= ltype <= 16:
            rows.append(
                {
                    "landunit_index": i,
                    "landunit_type": ltype,
                    "lcz_class": ltype - 6,
                }
            )
    if not rows:
        raise ValueError("No urban landunits (land1d_ityplunit 7-16) found in h0")
    return rows


def diagnose_lcz_mapping(
    *,
    city: str,
    hourly_h0: Path,
    surf_path: Path,
) -> dict:
    """Compare surfdata PCT_URBAN, h0 landunits, and implied parquet LCZ coverage."""
    ds = xr.open_dataset(hourly_h0)
    lu_rows = resolve_urban_landunits(ds)
    ds.close()

    surf = xr.open_dataset(surf_path)
    pct_surf = {
        i + 1: float(surf["PCT_URBAN"].isel(numurbl=i, lsmlat=0, lsmlon=0).values)
        for i in range(10)
    }
    surf.close()

    sim_lcz = sorted(row["lcz_class"] for row in lu_rows)
    missing = [lcz for lcz in range(1, 11) if pct_surf[lcz] > 0 and lcz not in sim_lcz]
    pct_sim = sum(pct_surf[lcz] for lcz in sim_lcz)
    pct_missing = sum(pct_surf[lcz] for lcz in missing)

    report = {
        "city": city,
        "surf_pct_sum": round(sum(pct_surf.values()), 4),
        "simulated_lcz_classes": sim_lcz,
        "landunit_map": lu_rows,
        "pct_urban_simulated_sum": round(pct_sim, 4),
        "pct_urban_missing_sum": round(pct_missing, 4),
        "missing_active_lcz": missing,
        "pct_urban_by_lcz_surfdata": {str(k): round(v, 4) for k, v in pct_surf.items()},
    }
    return report


def _nearest_grid_ij(ds: xr.Dataset, lat: float, lon: float) -> tuple[int, int]:
    lats = ds["LATIXY"].values
    lons = ds["LONGXY"].values
    if lats.ndim == 2:
        dist = (lats - lat) ** 2 + (lons - lon) ** 2
        j, i = (int(x) for x in np.unravel_index(dist.argmin(), dist.shape))
        return j, i
    j = int(np.argmin(np.abs(lats - lat)))
    i = int(np.argmin(np.abs(lons - lon)))
    return j, i


def _is_valid_tbuildmax_k(val_k: float) -> bool:
    return (
        np.isfinite(val_k)
        and TBUILDMAX_VALID_K[0] < float(val_k) < TBUILDMAX_VALID_K[1]
        and abs(float(val_k) - TBUILDMAX_FILL_K) > 0.5
    )


def _best_grid_ij_for_tbuildmax(ds: xr.Dataset, lat: float, lon: float) -> tuple[int, int, dict]:
    """Pick nearest stream cell with non-fill tbuildmax; else closest valid cell on the grid."""
    lats = ds["LATIXY"].values
    lons = ds["LONGXY"].values
    dist = (lats - lat) ** 2 + (lons - lon) ** 2
    j_near, i_near = (int(x) for x in np.unravel_index(dist.argmin(), dist.shape))

    probe_name = "tbuildmax_LCZ2" if "tbuildmax_LCZ2" in ds else "tbuildmax_LCZ1"
    probe = ds[probe_name].isel(time=0).values.astype(np.float64)
    near_k = float(probe[j_near, i_near]) if probe.ndim == 2 else float(probe[j_near])

    info = {
        "nearest_ij": [j_near, i_near],
        "nearest_lat": float(lats[j_near, i_near] if lats.ndim == 2 else lats[j_near]),
        "nearest_lon": float(lons[j_near, i_near] if lons.ndim == 2 else lons[i_near]),
        "nearest_probe_k": near_k,
        "used_fallback": False,
    }

    if _is_valid_tbuildmax_k(near_k):
        info["selected_ij"] = [j_near, i_near]
        return j_near, i_near, info

    valid = np.isfinite(probe) & (probe > TBUILDMAX_VALID_K[0]) & (probe < TBUILDMAX_VALID_K[1])
    valid &= np.abs(probe - TBUILDMAX_FILL_K) > 0.5
    if not valid.any():
        info["selected_ij"] = [j_near, i_near]
        info["used_fallback"] = True
        info["warning"] = "no_valid_tbuildmax_cell_found"
        return j_near, i_near, info

    dist_valid = np.where(valid, dist, np.inf)
    j_sel, i_sel = (int(x) for x in np.unravel_index(dist_valid.argmin(), dist_valid.shape))
    info["used_fallback"] = True
    info["selected_ij"] = [j_sel, i_sel]
    info["selected_lat"] = float(lats[j_sel, i_sel] if lats.ndim == 2 else lats[j_sel])
    info["selected_lon"] = float(lons[j_sel, i_sel] if lons.ndim == 2 else lons[i_sel])
    info["selected_probe_k"] = float(probe[j_sel, i_sel] if probe.ndim == 2 else probe[j_sel])
    info["fallback_dist_deg"] = float(np.sqrt(dist[j_sel, i_sel]))
    return j_sel, i_sel, info


def _sanitize_tbuildmax_c(val_c: float, fallback_c: float | None = None) -> float:
    if not np.isfinite(val_c) or val_c > 80.0 or val_c < -50.0:
        val_c = fallback_c if fallback_c is not None else np.nan
    if not np.isfinite(val_c):
        val_c = 35.0
    return float(np.clip(val_c, TBUILDMAX_FLOOR_C, TBUILDMAX_CAP_C))


def build_tbuilding_max_lookup(
    stream_path: Path,
    lat: float,
    lon: float,
) -> tuple[dict[tuple[int, int], float], dict]:
    """
    Annual T_BUILDING_MAX from CLMU urbantv stream (not written to h0 history).
    Returns ({(year, lcz_class): value in degC}, grid_selection_info).
    """
    ds = xr.open_dataset(stream_path)
    j, i, grid_info = _best_grid_ij_for_tbuildmax(ds, lat=lat, lon=lon)
    years = np.array([int(t.year) for t in ds["time"].values])

    raw_values_c: list[float] = []
    lookup: dict[tuple[int, int], float] = {}
    for lcz in range(1, 11):
        var = f"tbuildmax_LCZ{lcz}"
        if var not in ds:
            continue
        point = ds[var].isel(lat=j, lon=i)
        series = point.values.astype(np.float64).reshape(-1)
        for yr, val_k in zip(years, series):
            val_c = float(val_k) - 273.15
            if _is_valid_tbuildmax_k(float(val_k)):
                raw_values_c.append(val_c)
            lookup[(int(yr), lcz)] = val_c
    ds.close()

    fallback_c = float(np.median(raw_values_c)) if raw_values_c else 35.0
    grid_info["fallback_median_c"] = fallback_c
    grid_info["sanitized"] = {
        "fill_k": TBUILDMAX_FILL_K,
        "cap_c": TBUILDMAX_CAP_C,
        "floor_c": TBUILDMAX_FLOOR_C,
    }

    sanitized = {
        key: _sanitize_tbuildmax_c(val_c, fallback_c=fallback_c)
        for key, val_c in lookup.items()
    }
    return sanitized, grid_info


def attach_tbuilding_max(df: pd.DataFrame, lookup: dict[tuple[int, int], float]) -> pd.DataFrame:
    years = df["year"].astype(int).to_numpy()
    lcz = df["lcz_class"].astype(int).to_numpy()
    fallback = float(np.median(list(lookup.values()))) if lookup else 35.0
    values = np.array(
        [
            _sanitize_tbuildmax_c(lookup.get((int(y), int(c)), np.nan), fallback_c=fallback)
            for y, c in zip(years, lcz)
        ],
        dtype=np.float64,
    )
    out = df.copy()
    out[T_BUILDING_MAX_COL] = values
    return out


def cftime_to_mcdate_mcsec(time_values) -> tuple[np.ndarray, np.ndarray]:
    mcdate_list = []
    mcsec_list = []
    for t in time_values:
        mcdate_list.append(int(t.year) * 10000 + int(t.month) * 100 + int(t.day))
        mcsec_list.append(int(t.hour) * 3600 + int(t.minute) * 60 + int(t.second))
    return np.asarray(mcdate_list, dtype=np.int64), np.asarray(mcsec_list, dtype=np.int64)


def build_target_frame(hourly_h0: Path) -> pd.DataFrame:
    ds = xr.open_dataset(hourly_h0)
    if "mcdate" in ds and "mcsec" in ds:
        mcdate = ds["mcdate"].values.astype(np.int64)
        mcsec = ds["mcsec"].values.astype(np.int64)
    else:
        mcdate, mcsec = cftime_to_mcdate_mcsec(ds["time"].values)

    idx = mcdate_mcsec_to_index(mcdate, mcsec)
    tsa = ds["TSA"].values.astype(np.float64) - 273.15
    qbot = ds["QBOT"].values.astype(np.float64)
    rh2m = ds["RH2M"].values.astype(np.float64)
    lu_rows = resolve_urban_landunits(ds)
    ds.close()

    if tsa.ndim == 3:
        tsa = tsa[:, 0, :]
        qbot = qbot[:, 0, :]
        rh2m = rh2m[:, 0, :]

    records = []
    for t_i, key in enumerate(idx):
        year = int(mcdate[t_i] // 10000)
        for row in lu_rows:
            li = row["landunit_index"]
            temp_c = tsa[t_i, li]
            records.append(
                {
                    "_idx": key,
                    "timestamp_mcdate": int(mcdate[t_i]),
                    "timestamp_mcsec": int(mcsec[t_i]),
                    "year": year,
                    "lcz_class": row["lcz_class"],
                    "landunit_index": row["landunit_index"],
                    "landunit_type": row["landunit_type"],
                    "target_t2m_c": float(temp_c),
                    "target_q2m_kgkg": float(qbot[t_i, li]),
                    "target_td2m_c": float(
                        dewpoint_c(np.array([temp_c]), np.array([rh2m[t_i, li]]))[0]
                    ),
                }
            )
    return pd.DataFrame(records)


def read_forcing_lat(forcing_path: Path) -> float:
    ds = xr.open_dataset(forcing_path, decode_times=False)
    lat = float(ds["latitude"].values.reshape(-1)[0]) if "latitude" in ds else 0.0
    ds.close()
    return lat


def read_forcing_lon(forcing_path: Path) -> float:
    ds = xr.open_dataset(forcing_path, decode_times=False)
    lon = float(ds["longitude"].values.reshape(-1)[0]) if "longitude" in ds else 0.0
    ds.close()
    return lon


def build_city_parquet(
    *,
    dataset_root: Path,
    city: str,
    hourly_h0: Path,
    start_year: int,
    end_year: int,
    forcing_path: Path | None = None,
    split_mode: str = "standard",
    fixed_split: str | None = None,
    output_files: dict[str, str] | None = None,
    dry_run: bool = False,
    update_city_meta: bool = True,
    city_meta_extra: dict | None = None,
    tbuildmax_stream: Path | None = DEFAULT_TBUILDMAX_STREAM,
    skip_tbuildmax: bool = False,
    raw_forcing_path: Path | None = None,
    raw_forcing_root: Path = DEFAULT_RAW_FORCING_ROOT,
    skip_sw_bands: bool = False,
) -> pd.DataFrame:
    if split_mode not in {"standard", "fixed"}:
        raise ValueError(f"Unsupported split_mode={split_mode!r}")
    if split_mode == "fixed" and not fixed_split:
        raise ValueError("fixed_split is required when split_mode='fixed'")

    city_meta_path = dataset_root / city / "metadata.json"
    city_meta = load_json(city_meta_path)
    root_meta = load_json(dataset_root / "metadata.json")

    groups = city_meta["feature_groups"]
    surface_names = list(groups["surface_params"])
    target_names = list(groups["targets"])

    surf_path = Path(city_meta["surf_path"])
    resolved_forcing = Path(forcing_path or city_meta["forcing_path"])
    lat = float(city_meta.get("lat") or read_forcing_lat(resolved_forcing))
    lon = float(city_meta.get("lon") or read_forcing_lon(resolved_forcing))

    diag = diagnose_lcz_mapping(city=city, hourly_h0=hourly_h0, surf_path=surf_path)
    print(f"[diag] {city}: simulated LCZ={diag['simulated_lcz_classes']} "
          f"PCT_sum={diag['pct_urban_simulated_sum']:.1f}% "
          f"missing_active={diag['missing_active_lcz']}")

    surface_df = read_surface_table(surf_path, surface_names)
    target_df = build_target_frame(hourly_h0)
    forcing_raw = build_forcing_frame(resolved_forcing, lat=lat, lon=lon)
    if skip_sw_bands:
        for col in SW_BAND_COLS:
            forcing_raw[col] = np.nan
    else:
        resolved_raw = resolve_raw_forcing_path(
            city, raw_forcing_root=raw_forcing_root, override=raw_forcing_path
        )
        if resolved_raw is None:
            raise FileNotFoundError(
                f"Raw UCformer forcing not found for {city} under {raw_forcing_root}. "
                "Pass --raw-forcing-path or --skip-sw-bands."
            )
        print(f"[sw-bands] {city}: merging split SW from {resolved_raw}")
        sw_raw = build_sw_band_frame(resolved_raw)
        forcing_raw = merge_sw_bands(forcing_raw, sw_raw)
    forcing_df = interpolate_forcing_to_hourly(forcing_raw, target_df)

    merged = target_df.merge(
        forcing_df,
        on=["timestamp_mcdate", "timestamp_mcsec", "year"],
        how="inner",
    )
    merged = merged.merge(surface_df, on="lcz_class", how="left", suffixes=("", "_s"))

    if skip_tbuildmax:
        merged[T_BUILDING_MAX_COL] = np.nan
        tbm_grid = None
    else:
        stream_path = Path(tbuildmax_stream or DEFAULT_TBUILDMAX_STREAM)
        if not stream_path.exists():
            raise FileNotFoundError(
                f"T_BUILDING_MAX stream not found: {stream_path}. "
                "Pass --skip-tbuildmax to omit or set --tbuildmax-stream."
            )
        tbm_lookup, tbm_grid = build_tbuilding_max_lookup(stream_path, lat=lat, lon=lon)
        merged = attach_tbuilding_max(merged, tbm_lookup)
        if tbm_grid.get("used_fallback"):
            print(f"[tbuildmax] {city}: used fallback grid cell {tbm_grid.get('selected_ij')} "
                  f"(nearest probe={tbm_grid.get('nearest_probe_k'):.1f} K)")

    merged["city"] = city
    merged["case_name"] = city_meta["case_name"]
    warmup_years = _warmup_years_from_meta(root_meta)
    if split_mode == "fixed":
        merged["split"] = fixed_split
    else:
        merged["split"] = merged["year"].map(
            lambda y: assign_split(int(y), root_meta["splits"], warmup_years)
        )

    year_mask = (merged["year"] >= start_year) & (merged["year"] <= end_year)
    if split_mode == "standard":
        merged = merged.loc[year_mask & merged["split"].notna()].copy()
    else:
        merged = merged.loc[year_mask].copy()

    out_cols = META_COLS + FORCING_COLS + surface_names + target_names
    for col in out_cols:
        if col not in merged.columns:
            raise KeyError(f"Missing output column {col}")

    parquet_dir = dataset_root / city / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    if output_files is None:
        output_files = {split: f"{split}.parquet" for split in ("train", "val", "test")}

    for split_label, filename in output_files.items():
        part = merged[merged["split"] == split_label].sort_values(
            ["timestamp_mcdate", "timestamp_mcsec", "lcz_class"]
        )
        out_path = parquet_dir / filename
        if dry_run:
            print(f"[dry-run] {city} {split_label}: {len(part)} rows -> {out_path}")
        else:
            part[out_cols].to_parquet(out_path, index=False)
            print(f"[parquet] {city} {split_label}: {len(part)} rows -> {out_path}")

    if update_city_meta and not dry_run:
        if split_mode == "standard":
            city_meta["merged_path"] = str(hourly_h0)
            city_meta["parquet_rebuilt"] = datetime.now(timezone.utc).isoformat()
            city_meta["parquet_source"] = "build_lczformer_1h_parquet_from_h0.py"
            city_meta["dataset_years"] = [start_year, end_year]
            city_meta["warmup_years"] = list(warmup_years) if warmup_years else None
            city_meta["warmup_note"] = (
                "2015-2019 CLMU cold-start spin-up; kept in hourly NC only, excluded from parquet splits"
            )
        forcing_group = list(city_meta.setdefault("feature_groups", {}).setdefault("dynamic_forcing", []))
        if not skip_sw_bands:
            rebuilt: list[str] = []
            for col in forcing_group:
                if col in SW_BAND_COLS:
                    continue
                rebuilt.append(col)
                if col == "SWdown":
                    rebuilt.extend([sw for sw in SW_BAND_COLS if sw not in rebuilt])
            for sw in SW_BAND_COLS:
                if sw not in rebuilt:
                    insert_at = rebuilt.index("SWdown") + 1 if "SWdown" in rebuilt else 0
                    rebuilt.insert(insert_at, sw)
            forcing_group = rebuilt
            city_meta["feature_groups"]["dynamic_forcing"] = forcing_group
        if T_BUILDING_MAX_COL not in forcing_group:
            forcing_group.append(T_BUILDING_MAX_COL)
        if not skip_sw_bands:
            city_meta["raw_forcing_path"] = str(
                resolve_raw_forcing_path(
                    city, raw_forcing_root=raw_forcing_root, override=raw_forcing_path
                )
            )
            city_meta["sw_band_note"] = (
                "Split SW bands (FSDSVD/FSDSVI direct + diffuse) from UCformer raw CESM forcing; "
                "3-hourly linear interpolation to 1-hour h0 timestamps."
            )
        city_meta["lcz_mapping_diagnosis"] = diag
        city_meta["tbuilding_max_source"] = (
            None if skip_tbuildmax else str(tbuildmax_stream or DEFAULT_TBUILDMAX_STREAM)
        )
        city_meta["tbuilding_max_note"] = (
            "Annual T_BUILDING_MAX from CLMU urbantv stream (not in h0 history); "
            "interpolated by simulation year and LCZ class. "
            f"Fill/missing ({TBUILDMAX_FILL_K} K) replaced via nearest valid grid cell; "
            f"values clipped to [{TBUILDMAX_FLOOR_C}, {TBUILDMAX_CAP_C}] C."
        )
        if not skip_tbuildmax and tbm_grid is not None:
            city_meta["tbuilding_max_grid"] = tbm_grid
        if city_meta_extra:
            city_meta.update(city_meta_extra)
        city_meta_path.write_text(json.dumps(city_meta, indent=2))

    return merged


def main():
    args = parse_args()
    if args.diagnose_only:
        city_meta = load_json(args.dataset_root / args.city / "metadata.json")
        report = diagnose_lcz_mapping(
            city=args.city,
            hourly_h0=args.hourly_h0,
            surf_path=Path(city_meta["surf_path"]),
        )
        print(json.dumps(report, indent=2))
        return
    build_city_parquet(
        dataset_root=args.dataset_root,
        city=args.city,
        hourly_h0=args.hourly_h0,
        start_year=args.start_year,
        end_year=args.end_year,
        dry_run=args.dry_run,
        tbuildmax_stream=args.tbuildmax_stream,
        skip_tbuildmax=args.skip_tbuildmax,
        raw_forcing_path=args.raw_forcing_path,
        raw_forcing_root=args.raw_forcing_root,
        skip_sw_bands=args.skip_sw_bands,
    )


if __name__ == "__main__":
    main()
