"""
LightGBM baseline for UCformer LCZ comparison.
Trains per-city LightGBM regressors (one per target per city),
evaluates per-LCZ class, and saves metrics in the same JSON format
as the neural-network baselines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from main.compute_city_lcz_rmse_mess import dewpoint_from_specific_humidity  # noqa: E402
from src.eval_utils import summarize_prediction_frame  # noqa: E402

DEFAULT_DATA_ROOT = "data/processed"
DEFAULT_MODEL_DIR = str(
    Path(__file__).resolve().parents[2] / "checkpoints" / "lightgbm_lcz_baseline"
)



def load_cities(data_root):
    """City list from the processed dataset's root metadata.json."""
    return list(json.loads((Path(data_root) / "metadata.json").read_text())["cities"])

TARGETS = ['target_t2m_c', 'target_q2m_kgkg', 'target_td2m_c']

FORCING_FEATURES = [
    'SWdown', 'LWdown', 'Rainf', 'Snowf', 'Wind_E', 'Wind_N', 'Wind',
    'Tair', 'Qair', 'PSurf', 'Zbot', 'lat', 'lon', 'cosz',
]
SURFACE_FEATURES = [
    'EM_ROOF', 'EM_IMPROAD', 'TK_ROOF', 'TK_WALL',
    'CV_ROOF', 'CV_WALL', 'THICK_ROOF', 'THICK_WALL',
    'T_BUILDING_MIN', 'PCT_URBAN',
]
EXTRA_FEATURES = ['lcz_class']

ALL_FEATURES = FORCING_FEATURES + SURFACE_FEATURES + EXTRA_FEATURES

LGB_PARAMS = dict(
    objective='regression',
    metric='rmse',
    learning_rate=0.05,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    n_estimators=1000,
    verbose=-1,
    n_jobs=-1,
    seed=42,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    return parser.parse_args()


def load_city_split(data_root, city, split):
    path = Path(data_root) / city / "parquet" / f"{split}.parquet"
    df = pd.read_parquet(path)
    # Same LCZ subset (1-10) as the neural models' dataloader.
    return df[df["lcz_class"].between(1, 10)].copy()


def cal_mess(y_true, y_pred, baseline):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    baseline = np.asarray(baseline)
    y_range = np.mean(np.abs(y_true - baseline))
    if y_range < 1e-12:
        return np.nan
    return 1.0 - np.mean(np.abs(y_true - y_pred) / y_range)


def main():
    args = parse_args()
    data_root = args.datapath
    ckpt_dir = Path(args.model_dir)
    weights_dir = ckpt_dir / "weights"
    eval_dir = ckpt_dir / "eval"
    weights_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    all_city_lcz_rows = []
    all_preds = []

    per_lcz_true = {t: [] for t in TARGETS}
    per_lcz_pred = {t: [] for t in TARGETS}

    cities = load_cities(data_root)
    for city in cities:
        print(f'\n{"="*60}')
        print(f'  City: {city}')
        print(f'{"="*60}')

        train_df = load_city_split(data_root, city, "train")
        val_df = load_city_split(data_root, city, "val")
        test_df = load_city_split(data_root, city, "test")

        X_train = train_df[ALL_FEATURES].values
        X_val = val_df[ALL_FEATURES].values
        X_test = test_df[ALL_FEATURES].values

        test_lcz = test_df['lcz_class'].values
        test_lcz_unique = sorted(test_df['lcz_class'].unique())

        city_preds = {}
        for target in TARGETS:
            print(f'\n  Training {target} ...')
            y_train = train_df[target].values
            y_val = val_df[target].values

            model = lgb.LGBMRegressor(**LGB_PARAMS)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=True),
                    lgb.log_evaluation(period=100),
                ],
            )
            model_path = weights_dir / f"lgbm_{city}_{target}.txt"
            model.booster_.save_model(model_path)

            y_pred = model.predict(X_test)
            city_preds[target] = y_pred

            rmse = np.sqrt(mean_squared_error(test_df[target].values, y_pred))
            mae = mean_absolute_error(test_df[target].values, y_pred)
            r2 = r2_score(test_df[target].values, y_pred)
            print(f'    Overall: RMSE={rmse:.6f}  MAE={mae:.6f}  R2={r2:.6f}')

            per_lcz_true[target].append(test_df[target].values)
            per_lcz_pred[target].append(y_pred)

        # Per-LCZ evaluation for this city
        for lcz_cls in test_lcz_unique:
            mask = test_lcz == lcz_cls
            n = mask.sum()
            lcz_weight_vals = test_df.loc[test_df['lcz_class'] == lcz_cls, 'PCT_URBAN']
            mean_lcz_weight = float(lcz_weight_vals.mean()) if len(lcz_weight_vals) > 0 else 0.0

            row = {
                'city': city,
                'lcz_class': int(lcz_cls),
                'samples': int(n),
                'mean_lcz_weight': mean_lcz_weight,
            }

            for target, short in zip(TARGETS, ['t', 'q', 'td']):
                yt = test_df[target].values[mask]
                yp = city_preds[target][mask]
                rmse = np.sqrt(mean_squared_error(yt, yp))
                mae_ = mean_absolute_error(yt, yp)

                if short == 't':
                    row['t_rmse_k'] = float(rmse)
                    row['t_mae_k'] = float(mae_)
                    baseline_col = 'Tair'
                    row['t_mess'] = float(cal_mess(yt, yp, test_df[baseline_col].values[mask]))
                elif short == 'q':
                    row['q_rmse_gkg'] = float(rmse * 1000)
                    row['q_mae_gkg'] = float(mae_ * 1000)
                    baseline_col = 'Qair'
                    row['q_mess'] = float(cal_mess(yt, yp, test_df[baseline_col].values[mask]))
                else:
                    row['td_rmse_k'] = float(rmse)
                    row['td_mae_k'] = float(mae_)
                    # Forcing dew point baseline, consistent with main/compute_city_lcz_rmse_mess.py.
                    td_baseline = dewpoint_from_specific_humidity(
                        test_df['Tair'].values[mask], test_df['Qair'].values[mask], test_df['PSurf'].values[mask]
                    )
                    row['td_mess'] = float(cal_mess(yt, yp, td_baseline))

            all_city_lcz_rows.append(row)
            print(f'    LCZ {lcz_cls:2d}: T_RMSE={row["t_rmse_k"]:.4f}  '
                  f'q_RMSE={row["q_rmse_gkg"]:.4f}  Td_RMSE={row["td_rmse_k"]:.4f}')

        # Save predictions for this city
        pred_df = test_df[['city', 'timestamp_mcdate', 'timestamp_mcsec',
                           'lcz_class', 'PCT_URBAN']].copy()
        pred_df = pred_df.rename(columns={'PCT_URBAN': 'lcz_weight'})
        for target in TARGETS:
            pred_df[f'pred_{target.replace("target_", "")}'] = city_preds[target]
            pred_df[f'true_{target.replace("target_", "")}'] = test_df[target].values
        all_preds.append(pred_df)

    # ================================================================
    # Aggregate per_lcz (overall) metrics
    # ================================================================
    all_true = {t: np.concatenate(per_lcz_true[t]) for t in TARGETS}
    all_pred = {t: np.concatenate(per_lcz_pred[t]) for t in TARGETS}

    per_lcz_metrics = {}
    for target in TARGETS:
        rmse = np.sqrt(mean_squared_error(all_true[target], all_pred[target]))
        mae_ = mean_absolute_error(all_true[target], all_pred[target])
        r2_ = r2_score(all_true[target], all_pred[target])
        per_lcz_metrics[target] = {'rmse': float(rmse), 'mae': float(mae_), 'r2': float(r2_)}

    # ================================================================
    # Urban-weighted (PCT_URBAN-weighted per timestep) per-city metrics
    # ================================================================
    pred_all = pd.concat(all_preds, ignore_index=True)
    urban_weighted = summarize_prediction_frame(pred_all, TARGETS, cities)["urban_weighted"]

    # ================================================================
    # Save outputs
    # ================================================================
    metrics_out = {"per_lcz": per_lcz_metrics, "urban_weighted": urban_weighted}
    metrics_path = eval_dir / "best_test_metrics.json"
    metrics_path.write_text(json.dumps(metrics_out, indent=2))
    print(f"\nMetrics saved to {metrics_path}")

    rmse_mess_path = eval_dir / "best_test_rmse_mess_by_city_lcz.json"
    rmse_mess_path.write_text(json.dumps(all_city_lcz_rows, indent=2))
    print(f"City-LCZ RMSE/MESS saved to {rmse_mess_path}")

    rmse_mess_csv = eval_dir / "best_test_rmse_mess_by_city_lcz.csv"
    pd.DataFrame(all_city_lcz_rows).to_csv(rmse_mess_csv, index=False)
    print(f"City-LCZ RMSE/MESS CSV saved to {rmse_mess_csv}")

    pred_path = eval_dir / "test_predictions.parquet"
    pred_all.to_parquet(pred_path, index=False)
    print(f"Predictions saved to {pred_path}")

    elapsed = time.time() - t0
    print(f'\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f}min)')


if __name__ == '__main__':
    main()
