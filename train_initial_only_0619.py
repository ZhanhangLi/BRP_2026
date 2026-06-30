"""
train_initial_only_0619.py

Train the "Initial-only" model -- XGBoost on the 21 base features plus the
new initial_deck_cond static feature. Predicts deck_cond.

Hypothesis under test (Zhanhang's proof-of-concept):
  If we strip the entire historical deck-condition series out of the
  predictor inputs and leave only Bridge DNA + the initial deck rating
  + the deterministic age/recon counters + current-year ADT/ADTT,
  how well can the model still predict next-year deck condition?

If MAE comes in near global XGBoost (~0.63), it means the historical series
*added almost nothing* beyond the initial rating + static features.
If MAE comes in significantly worse than that, it means the historical
series was carrying real signal we shouldn't ignore.

Output files:
    outputs/xgb_initial_only_0619.json                XGBoost model
    outputs/xgb_initial_only_metadata_0619.json       feature spec + categories
    outputs/initial_only_results_0619.csv             test-set metrics

No per-stratum ensemble for this experiment -- one global model, lightweight.
No CI calibration -- per Zhanhang, proof of concept only.

Run after initial_only_dataprep_0619.py:
    python train_initial_only_0619.py
"""

from __future__ import annotations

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
PICKLE = OUT_DIR / "nbi_initial_only_long_0619.pkl"
MODEL_PATH = OUT_DIR / "xgb_initial_only_0619.json"
METADATA_PATH = OUT_DIR / "xgb_initial_only_metadata_0619.json"
RESULTS_PATH = OUT_DIR / "initial_only_results_0619.csv"

GROUP_ID = "structure_number"
TARGET = "deck_cond"
RANDOM_STATE = 42
TEST_FRACTION = 0.20

# Original 21 features (from xgb_baseline_0503.py) + initial_deck_cond.
# The 22nd feature is the key experimental addition.
NUMERIC_FEATURES = [
    "age", "adt", "adtt_pct", "year_built", "years_since_recon",
    "struct_length", "max_span", "spans_main", "spans_approach",
    "deck_width", "roadway_width", "skew", "approach_width",
    "initial_deck_cond",      # <-- new
]
CATEGORICAL_FEATURES = [
    "func_class", "owner", "hwy_system",
    "deck_struct_type", "main_material", "main_design",
    "wearing_surface", "deck_protection",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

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


def main() -> None:
    if not PICKLE.exists():
        sys.exit(f"Missing {PICKLE}. Run initial_only_dataprep_0619.py first.")

    section("Loading data")
    df = pd.read_pickle(PICKLE)
    print(f"Loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")

    if "initial_deck_cond" not in df.columns:
        sys.exit(
            "initial_deck_cond column missing from the pickle. "
            "Run initial_only_dataprep_0619.py first."
        )

    # Same bridge-level 80/20 split as the rest of the pipeline.
    bridges = np.sort(df[GROUP_ID].unique())
    train_b, test_b = train_test_split(
        bridges, test_size=TEST_FRACTION, random_state=RANDOM_STATE,
    )
    train_df = df[df[GROUP_ID].isin(train_b)].copy()
    test_df = df[df[GROUP_ID].isin(test_b)].copy()
    print(f"  train: {len(train_df):,} rows / {len(train_b):,} bridges")
    print(f"  test : {len(test_df):,} rows / {len(test_b):,} bridges")

    section("Training XGBoost (22 features, including initial_deck_cond)")
    t0 = time.time()
    X = train_df[ALL_FEATURES]
    y = train_df[TARGET].values
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X, y)
    print(f"  trained in {time.time() - t0:.1f}s")

    section("Test-set evaluation")
    y_pred = model.predict(test_df[ALL_FEATURES])
    y_true = test_df[TARGET].values
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")

    # Feature importance — particularly interesting for initial_deck_cond
    imp = pd.Series(model.feature_importances_, index=ALL_FEATURES)
    imp = imp.sort_values(ascending=False)
    print("\nFeature importance (top 10):")
    for name, val in imp.head(10).items():
        marker = "  <-- the experimental feature" if name == "initial_deck_cond" else ""
        print(f"  {name:22s}  {val*100:>5.1f}%{marker}")

    # Save model + metadata
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    metadata = {
        "model_file": MODEL_PATH.name,
        "target": TARGET,
        "feature_order": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "category_values": {
            col: [str(c) for c in train_df[col].cat.categories]
            for col in CATEGORICAL_FEATURES
        },
        "description": (
            "Initial-only XGBoost: predicts deck_cond using the 21 base "
            "Bridge DNA + dynamic features PLUS one extra static feature: "
            "the bridge's INITIAL observed deck_cond rating. The historical "
            "deck-condition time series is NOT used. Tests how much of the "
            "current TFT's 'accuracy' is really structural prediction vs "
            "year-over-year persistence."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, separators=(",", ":")))

    pd.DataFrame([{
        "model": "Initial-only XGBoost",
        "n_features": len(ALL_FEATURES),
        "uses_historical_deck_cond": False,
        "n_test": len(test_df),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "initial_deck_cond_importance_pct": round(
            float(model.feature_importances_[ALL_FEATURES.index("initial_deck_cond")] * 100), 2,
        ),
    }]).to_csv(RESULTS_PATH, index=False)

    print(f"\nsaved model    -> {MODEL_PATH}")
    print(f"saved metadata -> {METADATA_PATH}")
    print(f"saved results  -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
