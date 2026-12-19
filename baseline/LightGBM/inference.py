"""Inference from saved per-city LightGBM boosters (no retraining)."""
import argparse
from pathlib import Path
import pandas as pd
import lightgbm as lgb
from train_and_eval import ALL_FEATURES, TARGETS, load_city_split, load_cities

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datapath", required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--save-predictions", type=Path, required=True)
    a = p.parse_args()
    frames = []
    for city in load_cities(a.datapath):
        df = load_city_split(a.datapath, city, "test")
        out = df[["city", "timestamp_mcdate", "timestamp_mcsec", "lcz_class", "PCT_URBAN"]].copy()
        out = out.rename(columns={"PCT_URBAN": "lcz_weight"})
        for target in TARGETS:
            name = target.removeprefix("target_")
            model = lgb.Booster(model_file=str(a.model_dir / "weights" / f"lgbm_{city}_{target}.txt"))
            out["pred_" + name] = model.predict(df[ALL_FEATURES].values)
            out["true_" + name] = df[target].values
        frames.append(out)
    a.save_predictions.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(a.save_predictions, index=False)

if __name__ == "__main__":
    main()
