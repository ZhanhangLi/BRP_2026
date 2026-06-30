"""
train_xgb_multitarget_0619.py

Parameterized XGBoost trainer for any of the Tier-1 condition-rating targets.
Same architecture and hyperparameters as xgb_baseline_0503.py; only the
target column and the pickle/output paths change.

Targets supported:
    super_cond     (Item 59  -- Superstructure condition)
    sub_cond       (Item 60  -- Substructure condition)
    culvert_cond   (Item 62  -- Culvert condition)

Usage:
    python train_xgb_multitarget_0619.py --target super_cond
    python train_xgb_multitarget_0619.py --target sub_cond
    python train_xgb_multitarget_0619.py --target culvert_cond
    python train_xgb_multitarget_0619.py --target all     # runs all three

Output per target:
    outputs/xgb_models_<target>_0619/                     # JSON model files
        xgb_global_<target>_0619.json
        xgb_43A_<stratum>_<target>_0619.json   ...
    outputs/xgb_metadata_<target>_0619.json
    outputs/xgb_baseline_<target>_summary_0619.csv
    outputs/xgb_baseline_<target>_detail_0619.csv

Leakage note: condition ratings (the four condition columns) are NOT in the
XGBoost feature set, so we don't need extra filtering. The model trains on
21 structural / traffic / design features only, same as the deck pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

INPUT_PICKLE = {
    "super_cond":   OUT_DIR / "nbi_super_long_0619.pkl",
    "sub_cond":     OUT_DIR / "nbi_sub_long_0619.pkl",
    "culvert_cond": OUT_DIR / "nbi_culvert_long_0619.pkl",
}
TARGET_LABEL = {
    "super_cond":   "Superstructure condition (Item 59)",
    "sub_cond":     "Substructure condition (Item 60)",
    "culvert_cond": "Culvert condition (Item 62)",
}


# ---------------------------------------------------------------------------
# Shared knobs (match xgb_baseline_0503.py)
# ---------------------------------------------------------------------------
MIN_STRATUM_TRAIN = 300
RANDOM_STATE = 42
TEST_FRACTION = 0.20
GROUP_ID = "structure_number"

NUMERIC_FEATURES = [
    "age", "adt", "adtt_pct", "year_built", "years_since_recon",
    "struct_length", "max_span", "spans_main", "spans_approach",
    "deck_width", "roadway_width", "skew", "approach_width",
]
CATEGORICAL_FEATURES = [
    "func_class", "owner", "hwy_system",
    "deck_struct_type", "main_material", "main_design",
    "wearing_surface", "deck_protection",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
STRATUM_ITEMS = {
    "43A":  "main_material",
    "107":  "deck_struct_type",
    "108C": "deck_protection",
}

XGB_PARAMS = dict(
    n_estimators=600, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    tree_method="hist", enable_categorical=True,
    random_state=RANDOM_STATE, n_jobs=-1,
)


def section(t: str) -> None:
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def metrics(y_true, y_pred) -> dict:
    return {
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def fit_xgb(train_df: pd.DataFrame, target: str) -> XGBRegressor:
    X = train_df[ALL_FEATURES]
    y = train_df[target].values
    m = XGBRegressor(**XGB_PARAMS)
    m.fit(X, y)
    return m


def bridge_level_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    bridges = np.sort(df[GROUP_ID].unique())
    train_b, test_b = train_test_split(
        bridges, test_size=TEST_FRACTION, random_state=RANDOM_STATE,
    )
    return (df[df[GROUP_ID].isin(train_b)].copy(),
            df[df[GROUP_ID].isin(test_b)].copy())


# ---------------------------------------------------------------------------
# Per-target train pipeline
# ---------------------------------------------------------------------------
def train_for_target(target: str) -> None:
    pickle = INPUT_PICKLE[target]
    if not pickle.exists():
        sys.exit(f"Missing {pickle}. Run multi_target_dataprep_0619.py first.")

    label = TARGET_LABEL[target]
    section(f"Training XGBoost for {target}  ({label})")

    models_dir = OUT_DIR / f"xgb_models_{target}_0619"
    metadata_path = OUT_DIR / f"xgb_metadata_{target}_0619.json"
    detail_csv = OUT_DIR / f"xgb_baseline_{target}_detail_0619.csv"
    summary_csv = OUT_DIR / f"xgb_baseline_{target}_summary_0619.csv"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_pickle(pickle)
    print(f"  loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")

    train_df, test_df = bridge_level_split(df)
    print(f"  bridge-level split: train={len(train_df):,} rows / "
          f"test={len(test_df):,} rows")

    detail: list[dict] = []
    summary: list[dict] = []

    # ----- Global -----
    t0 = time.time()
    model = fit_xgb(train_df, target)
    train_secs = time.time() - t0
    gmodel_path = models_dir / f"xgb_global_{target}_0619.json"
    model.save_model(str(gmodel_path))
    y_pred = model.predict(test_df[ALL_FEATURES])
    g_m = metrics(test_df[target].values, y_pred)
    print(f"  [global]   n_train={len(train_df):>6d} n_test={len(test_df):>5d} "
          f"MAE={g_m['mae']:.4f} RMSE={g_m['rmse']:.4f} R2={g_m['r2']:.4f}  "
          f"({train_secs:.1f}s)")
    detail.append({
        "approach": "global", "split_item": "", "stratum": "",
        "n_train": len(train_df), "n_test": len(test_df),
        **g_m, "fit_seconds": round(train_secs, 1),
        "model_filename": gmodel_path.name,
    })
    summary.append({
        "approach": "global", "n_train": len(train_df), "n_test": len(test_df),
        **g_m, "fit_seconds": round(train_secs, 1),
        "coverage": 1.0, "n_strata": 1, "split_item": "(none)",
    })

    # ----- Dedicated per stratum item -----
    for item_label, split_col in STRATUM_ITEMS.items():
        print(f"\n  Dedicated XGBoost -- Item {item_label} ({split_col})")
        train_counts = train_df[split_col].value_counts()
        eligible = train_counts[train_counts >= MIN_STRATUM_TRAIN].index.tolist()
        total_test_rows = 0
        wmae = 0.0
        wrmse_sq = 0.0
        sse = 0.0
        n_strata = 0
        for stratum in sorted(eligible, key=lambda s: -int(train_counts[s])):
            sub_tr = train_df[train_df[split_col] == stratum]
            sub_te = test_df[test_df[split_col] == stratum]
            if len(sub_te) == 0:
                continue
            t0 = time.time()
            m = fit_xgb(sub_tr, target)
            secs = time.time() - t0
            stratum_safe = (str(stratum).strip().replace("/", "_").replace(" ", "_")
                            or "BLANK")
            mpath = models_dir / f"xgb_{item_label}_{stratum_safe}_{target}_0619.json"
            m.save_model(str(mpath))
            y_true = sub_te[target].values
            y_p = m.predict(sub_te[ALL_FEATURES])
            mt = metrics(y_true, y_p)
            print(f"    [{stratum!r:>10s}]  n_train={len(sub_tr):>6d}  "
                  f"n_test={len(sub_te):>5d}  MAE={mt['mae']:.4f}  "
                  f"RMSE={mt['rmse']:.4f}  R2={mt['r2']:.4f}  ({secs:.1f}s)")
            detail.append({
                "approach": f"dedicated_{item_label}",
                "split_item": item_label, "stratum": str(stratum),
                "n_train": len(sub_tr), "n_test": len(sub_te), **mt,
                "fit_seconds": round(secs, 1),
                "model_filename": mpath.name,
            })
            total_test_rows += len(sub_te)
            wmae += mt["mae"] * len(sub_te)
            wrmse_sq += mt["rmse"] ** 2 * len(sub_te)
            sse += np.sum((y_true - y_p) ** 2)
            n_strata += 1
        if total_test_rows > 0:
            fleet_mae = wmae / total_test_rows
            fleet_rmse = float(np.sqrt(wrmse_sq / total_test_rows))
            covered_y = test_df[test_df[split_col].isin(eligible)][target].values
            cbase = np.full_like(covered_y, covered_y.mean(), dtype=float)
            sst = float(np.sum((covered_y - cbase) ** 2))
            fleet_r2 = 1.0 - (sse / sst) if sst > 0 else float("nan")
            summary.append({
                "approach": f"ensemble_{item_label}",
                "split_item": item_label,
                "n_train": sum(r["n_train"] for r in detail
                               if r["approach"] == f"dedicated_{item_label}"),
                "n_test": total_test_rows,
                "mae": round(fleet_mae, 4),
                "rmse": round(fleet_rmse, 4),
                "r2": round(fleet_r2, 4),
                "fit_seconds": round(sum(r["fit_seconds"] for r in detail
                                         if r["approach"] == f"dedicated_{item_label}"), 1),
                "coverage": round(total_test_rows / len(test_df), 3),
                "n_strata": n_strata,
            })

    # ----- Save metadata + CSVs -----
    dedicated_md = {}
    for item_label, split_col in STRATUM_ITEMS.items():
        ms = {str(r["stratum"]): r["model_filename"]
              for r in detail if r["approach"] == f"dedicated_{item_label}"}
        dedicated_md[item_label] = {"split_column": split_col, "models": ms}

    metadata = {
        "target": target,
        "target_label": label,
        "feature_order": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "models_dir": models_dir.name,
        "global_model": gmodel_path.name,
        "dedicated": dedicated_md,
        "category_values": {
            col: [str(c) for c in train_df[col].cat.categories]
            for col in CATEGORICAL_FEATURES
        },
    }
    metadata_path.write_text(json.dumps(metadata, separators=(",", ":")))

    pd.DataFrame(detail).to_csv(detail_csv, index=False)
    pd.DataFrame(summary).to_csv(summary_csv, index=False)

    print(f"\n  saved metadata -> {metadata_path}")
    print(f"  saved detail   -> {detail_csv}")
    print(f"  saved summary  -> {summary_csv}")
    print("\n  fleet-level summary:")
    print(pd.DataFrame(summary).to_string(index=False))


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=list(INPUT_PICKLE.keys()) + ["all"],
        required=True,
        help="Target column to train for, or 'all' for every Tier-1 target.",
    )
    args = parser.parse_args()
    targets = list(INPUT_PICKLE.keys()) if args.target == "all" else [args.target]
    for t in targets:
        train_for_target(t)


if __name__ == "__main__":
    main()
