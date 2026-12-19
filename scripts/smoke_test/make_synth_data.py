"""Build a tiny synthetic dataset matching the LCZFormer processed-parquet schema."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
CITIES = ["CityA", "CityB"]
SPLITS = {"train": [2020, 2021], "val": [2045, 2045], "test": [2050, 2050]}
FUTURE = {"future_2070to2074_test": 2070}
DAYS = 12  # days per year kept (continuous hourly timeline)
NOLEAP = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

FORCING = ["SWdown", "FSDSVD", "FSDSVI", "FSDSVD_dif", "FSDSVI_dif", "LWdown", "Rainf", "Snowf",
           "Wind_E", "Wind_N", "Wind", "Tair", "Qair", "PSurf", "Zbot", "lat", "lon", "cosz",
           "T_BUILDING_MAX_C"]
SURFACE = ["CANYON_HWR", "HT_ROOF", "WALL_TO_PLAN_AREA_RATIO", "WTLUNIT_ROOF", "WTROAD_PERV",
           "EM_ROOF", "EM_WALL", "EM_PERROAD", "EM_IMPROAD", "ALB_ROOF_DIR", "ALB_WALL_DIR",
           "ALB_PERROAD_DIR", "ALB_IMPROAD_DIR", "TK_ROOF", "TK_WALL", "TK_IMPROAD", "CV_ROOF",
           "CV_WALL", "CV_IMPROAD", "THICK_ROOF", "THICK_WALL", "T_BUILDING_MIN",
           "WIND_HGT_CANYON", "PCT_URBAN"]
TARGETS = ["target_t2m_c", "target_q2m_kgkg", "target_td2m_c"]


def dewpoint(t, q, p):
    e = q * p / (0.622 + 0.378 * q) / 100.0
    g = np.log(np.clip(e, 1e-6, None) / 6.112)
    return 243.04 * g / (17.625 - g)


def timeline(year):
    rows = []
    d = 0
    for m, nd in enumerate(NOLEAP, 1):
        for day in range(1, nd + 1):
            if d >= DAYS:
                return rows
            for h in range(24):
                rows.append((year * 10000 + m * 100 + day, h * 3600, year))
            d += 1
    return rows


def city_frame(ci, city, years, split, rng):
    ts = [r for y in range(years[0], years[1] + 1) for r in timeline(y)]
    ts = pd.DataFrame(ts, columns=["timestamp_mcdate", "timestamp_mcsec", "year"])
    n = len(ts)
    hour = ts["timestamp_mcsec"].to_numpy() / 3600
    diurnal = np.sin(2 * np.pi * (hour - 9) / 24)
    f = pd.DataFrame(index=ts.index)
    f["Tair"] = 15 + 5 * ci + 6 * diurnal + rng.normal(0, 1, n)
    f["Qair"] = 0.008 + 0.002 * ci + 0.001 * rng.random(n)
    f["PSurf"] = 101000 + 300 * rng.normal(size=n)
    f["cosz"] = np.clip(np.sin(2 * np.pi * (hour - 6) / 24), -1, 1)
    f["SWdown"] = np.clip(800 * f["cosz"], 0, None)
    for k, c in enumerate(["FSDSVD", "FSDSVI", "FSDSVD_dif", "FSDSVI_dif"]):
        f[c] = f["SWdown"] * [0.35, 0.35, 0.15, 0.15][k]
    f["LWdown"] = 330 + 10 * rng.normal(size=n)
    f["Rainf"] = np.clip(rng.normal(0, 1e-5, n), 0, None)
    f["Snowf"] = 0.0
    f["Wind_E"] = rng.normal(2, 1, n)
    f["Wind_N"] = rng.normal(1, 1, n)
    f["Wind"] = np.hypot(f["Wind_E"], f["Wind_N"])
    f["Zbot"] = 30.0
    f["lat"] = 30.0 + 10 * ci
    f["lon"] = 100.0 + 20 * ci
    f["T_BUILDING_MAX_C"] = 35.0 + ci
    base = pd.concat([ts, f], axis=1)
    parts = []
    lczs = [1, 2, 3, 4, 5, 6, 8, 9] if ci == 0 else [2, 3, 5, 6, 7, 8, 9, 10]
    for lcz in lczs:
        p = base.copy()
        srng = np.random.default_rng(lcz)
        for s in SURFACE:
            p[s] = float(srng.uniform(0.5, 2.0))
        p["PCT_URBAN"] = float(5 + 3 * lcz)
        p["lcz_class"] = lcz
        p["target_t2m_c"] = p["Tair"] + 0.3 * lcz * (1 + 0.2 * diurnal) + 0.1 * rng.normal(size=n)
        p["target_q2m_kgkg"] = p["Qair"] * (1 - 0.01 * lcz)
        p["target_td2m_c"] = dewpoint(p["target_t2m_c"], p["target_q2m_kgkg"], p["PSurf"])
        parts.append(p)
    df = pd.concat(parts, ignore_index=True)
    df["city"] = city
    df["case_name"] = f"case_{city}"
    df["split"] = split
    df["landunit_index"] = df["lcz_class"]
    df["landunit_type"] = 7
    cols = ["city", "case_name", "timestamp_mcdate", "timestamp_mcsec", "year", "split",
            "landunit_index", "landunit_type", "lcz_class"] + FORCING + SURFACE + TARGETS
    return df.sort_values(["timestamp_mcdate", "timestamp_mcsec", "lcz_class"])[cols]


root.mkdir(parents=True, exist_ok=True)
(root / "metadata.json").write_text(json.dumps({
    "cities": CITIES, "splits": SPLITS, "warmup_years": [2015, 2019],
}, indent=2))
for ci, city in enumerate(CITIES):
    rng = np.random.default_rng(100 + ci)
    pq = root / city / "parquet"
    pq.mkdir(parents=True, exist_ok=True)
    (root / city / "metadata.json").write_text(json.dumps({
        "case_name": f"case_{city}",
        "feature_groups": {"dynamic_forcing": FORCING, "surface_params": SURFACE, "targets": TARGETS},
    }, indent=2))
    for split, years in SPLITS.items():
        city_frame(ci, city, years, split, rng).to_parquet(pq / f"{split}.parquet", index=False)
    for split, y in FUTURE.items():
        city_frame(ci, city, [y, y], split, rng).to_parquet(pq / f"{split}.parquet", index=False)
print("ok", root)
