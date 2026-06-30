"""
xgb_baseline_0503.py

Reference XGBoost baselines for the universal-TFT comparison.

Two models, both on the SAME bridge-level 80/20 split (NOT row-level), so
that the eventual TFT-vs-baseline comparison is apples-to-apples:

  (A) Global XGBoost trained on all training-bridge rows.
  (B) Ensemble of dedicated stratum-specific XGBoosts. For each of Items
      43A (main_material), 107 (deck_struct_type), and 108C (deck_protection),
      we train one XGB per category value with at least MIN_STRATUM_TRAIN
      training rows, then evaluate each on its own stratum's test rows.
      Weighted-average MAE by stratum test-size = the per-item "ensemble
      fleet MAE" the dedicated approach achieves on covered strata.

Per project rules: fail loudly on missing inputs / unexpected values,
filenames carry _0503, results saved as CSVs under outputs/.

Run after nbi_parser_0503.py:
    python xgb_baseline_0503.py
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


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
DECK_PICKLE = OUT_DIR / "nbi_deck_filtered_0503.pkl"
RESULTS_DETAIL = OUT_DIR / "xgb_baseline_detail_0503.csv"
RESULTS_SUMMARY = OUT_DIR / "xgb_baseline_summary_0503.csv"
XGB_MODELS_DIR = OUT_DIR / "xgb_models_0503"
XGB_METADATA = OUT_DIR / "xgb_metadata_0503.json"


# ---------------------------------------------------------------------------
# Data prep choices (matches AUDIT_FINDINGS_0503.md decisions)
# ---------------------------------------------------------------------------
MIN_SEQ_LEN = 6
MIN_STRATUM_TRAIN = 300        # matches the existing per-stratum threshold
RANDOM_STATE = 42
TEST_FRACTION = 0.20
DUP_BRIDGE = ("1850166", 2007, 1918)   # (structure_number, file_year, year_built) to drop


# ---------------------------------------------------------------------------
# Feature set (matches PROJECT_SUMMARY_0503.md Section 5.3)
# ---------------------------------------------------------------------------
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
TARGET = "deck_cond"

# Stratification columns for the dedicated ensembles
STRATUM_ITEMS = {
    "43A": "main_material",
    "107": "deck_struct_type",
    "108C": "deck_protection",
}


XGB_PARAMS = dict(
    n_estimators=600,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    enable_categorical=True,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the audit-decided cleaning steps."""
    n0 = len(df)

    # 1. Drop the single duplicate row (older structure 1850166 in 2007).
    sn, fy, yb = DUP_BRIDGE
    dup_mask = (
        (df["structure_number"] == sn) &
        (df["file_year"] == fy) &
        (df["year_built"] == yb)
    )
    n_dup = int(dup_mask.sum())
    if n_dup != 1:
        raise ValueError(
            f"Expected exactly 1 row matching DUP_BRIDGE={DUP_BRIDGE}, found {n_dup}. "
            "Has the parser changed?"
        )
    df = df[~dup_mask].copy()

    # 2. Replace empty-string categorical values with explicit '_MISSING'.
    for col in CATEGORICAL_FEATURES:
        cats = df[col].cat.categories
        if "" in cats:
            new_cats = ["_MISSING" if c == "" else c for c in cats]
            df[col] = df[col].cat.rename_categories(new_cats)

    # 3. Min sequence length filter (drop bridges with too few records).
    seq_lens = df.groupby("structure_number").size()
    keep_bridges = seq_lens[seq_lens >= MIN_SEQ_LEN].index
    n_bridges_before = df["structure_number"].nunique()
    df = df[df["structure_number"].isin(keep_bridges)].copy()
    n_bridges_after = df["structure_number"].nunique()

    print(f"prepare_data:")
    print(f"  rows {n0:,} -> {len(df):,}  (dropped 1 dup + "
          f"{n0 - len(df) - 1:,} below min_seq_len={MIN_SEQ_LEN})")
    print(f"  bridges {n_bridges_before:,} -> {n_bridges_after:,}  "
          f"(dropped {n_bridges_before - n_bridges_after:,})")
    return df


def bridge_level_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """80/20 split on structure_number, not on rows."""
    bridges = np.sort(df["structure_number"].unique())
    train_b, test_b = train_test_split(
        bridges, test_size=TEST_FRACTION, random_state=RANDOM_STATE
    )
    train_df = df[df["structure_number"].isin(train_b)].copy()
    test_df = df[df["structure_number"].isin(test_b)].copy()

    # Sanity: no bridge in both sides.
    overlap = set(train_b) & set(test_b)
    if overlap:
        raise ValueError(f"Train/test bridge overlap! {len(overlap)} bridges leaked.")

    print(f"\nBridge-level split (random_state={RANDOM_STATE}):")
    print(f"  train: {len(train_df):,} rows / {len(train_b):,} bridges")
    print(f"  test : {len(test_df):,} rows / {len(test_b):,} bridges")
    return train_df, test_df, train_b, test_b


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def fit_xgb(train_df: pd.DataFrame) -> XGBRegressor:
    X = train_df[ALL_FEATURES]
    y = train_df[TARGET].values
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Baseline A: global XGBoost
# ---------------------------------------------------------------------------
def run_global(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    section("Baseline A: Global XGBoost")
    t0 = time.time()
    model = fit_xgb(train_df)
    train_secs = time.time() - t0

    # Save model so the demo app can load it without retraining.
    XGB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = XGB_MODELS_DIR / "xgb_global_0503.json"
    model.save_model(str(model_path))
    print(f"  saved -> {model_path}")

    y_pred = model.predict(test_df[ALL_FEATURES])
    m = metrics(test_df[TARGET].values, y_pred)
    print(f"  trained in {train_secs:.1f}s")
    print(f"  test MAE  = {m['mae']:.4f}")
    print(f"  test RMSE = {m['rmse']:.4f}")
    print(f"  test R2   = {m['r2']:.4f}")
    return {
        "approach": "global",
        "split_item": "",
        "stratum": "",
        "n_train": int(len(train_df)),
        "n_test":  int(len(test_df)),
        **m,
        "fit_seconds": round(train_secs, 1),
        "model_filename": model_path.name,
    }


# ---------------------------------------------------------------------------
# Baseline B: per-stratum dedicated ensembles
# ---------------------------------------------------------------------------
def run_dedicated_ensemble(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    item_label: str,
    split_col: str,
) -> tuple[list[dict], dict]:
    """Train one XGB per stratum with >= MIN_STRATUM_TRAIN train rows."""
    section(f"Baseline B: Dedicated ensemble — Item {item_label} ({split_col})")

    detail_rows: list[dict] = []
    train_counts = train_df[split_col].value_counts()
    eligible = train_counts[train_counts >= MIN_STRATUM_TRAIN].index.tolist()
    skipped = train_counts[train_counts < MIN_STRATUM_TRAIN]
    print(f"  eligible strata (>= {MIN_STRATUM_TRAIN} train rows): {len(eligible)}")
    if len(skipped) > 0:
        print(f"  skipping {len(skipped)} strata below threshold "
              f"(total {int(skipped.sum())} train rows): "
              f"{dict(skipped.head(8))}")

    total_test_rows = 0
    weighted_mae_sum = 0.0
    weighted_rmse_sq_sum = 0.0
    sse_sum = 0.0    # for an aggregate R^2

    for stratum in sorted(eligible, key=lambda s: -int(train_counts[s])):
        sub_train = train_df[train_df[split_col] == stratum]
        sub_test = test_df[test_df[split_col] == stratum]
        if len(sub_test) == 0:
            print(f"    [{stratum!r}] no test rows; skipping")
            continue

        t0 = time.time()
        model = fit_xgb(sub_train)
        secs = time.time() - t0

        # Save stratum model so the demo app can dispatch on it.
        stratum_safe = str(stratum).strip().replace("/", "_").replace(" ", "_") or "BLANK"
        stratum_path = XGB_MODELS_DIR / f"xgb_{item_label}_{stratum_safe}_0503.json"
        XGB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(str(stratum_path))

        y_true = sub_test[TARGET].values
        y_pred = model.predict(sub_test[ALL_FEATURES])
        m = metrics(y_true, y_pred)

        print(f"    [{stratum!r:>10s}]  n_train={len(sub_train):>6d}  "
              f"n_test={len(sub_test):>5d}  MAE={m['mae']:.4f}  "
              f"RMSE={m['rmse']:.4f}  R2={m['r2']:.4f}  ({secs:.1f}s)")

        detail_rows.append({
            "approach": f"dedicated_{item_label}",
            "split_item": item_label,
            "stratum": str(stratum),
            "n_train": int(len(sub_train)),
            "n_test":  int(len(sub_test)),
            **m,
            "fit_seconds": round(secs, 1),
            "model_filename": stratum_path.name,
        })

        total_test_rows += len(sub_test)
        weighted_mae_sum     += m["mae"]  * len(sub_test)
        weighted_rmse_sq_sum += m["rmse"]**2 * len(sub_test)
        sse_sum              += np.sum((y_true - y_pred) ** 2)

    if total_test_rows == 0:
        raise RuntimeError(
            f"Item {item_label}: no eligible strata produced predictions. "
            "Threshold too strict, or test set has no overlap."
        )

    fleet_mae = weighted_mae_sum / total_test_rows
    fleet_rmse = float(np.sqrt(weighted_rmse_sq_sum / total_test_rows))
    # Aggregate R^2 across covered test rows
    covered_y = test_df[test_df[split_col].isin(eligible)][TARGET].values
    covered_baseline = np.full_like(covered_y, covered_y.mean(), dtype=float)
    sst = float(np.sum((covered_y - covered_baseline) ** 2))
    fleet_r2 = 1.0 - (sse_sum / sst) if sst > 0 else float("nan")

    coverage = total_test_rows / len(test_df)
    print(f"\n  Ensemble fleet MAE  = {fleet_mae:.4f}  "
          f"(weighted across {len(eligible)} strata, "
          f"{total_test_rows:,} of {len(test_df):,} test rows = "
          f"{coverage*100:.1f}% coverage)")
    print(f"  Ensemble fleet RMSE = {fleet_rmse:.4f}")
    print(f"  Ensemble fleet R2   = {fleet_r2:.4f}")

    summary = {
        "approach":  f"ensemble_{item_label}",
        "split_item": item_label,
        "stratum":   "(weighted)",
        "n_train":   int(sum(r["n_train"] for r in detail_rows)),
        "n_test":    total_test_rows,
        "mae":       round(fleet_mae, 4),
        "rmse":      round(fleet_rmse, 4),
        "r2":        round(fleet_r2, 4),
        "fit_seconds": round(sum(r["fit_seconds"] for r in detail_rows), 1),
        "coverage":  round(coverage, 3),
        "n_strata":  len(detail_rows),
    }
    return detail_rows, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not DECK_PICKLE.exists():
        sys.exit(f"Missing pickle {DECK_PICKLE}. Run nbi_parser_0503.py first.")

    section("Loading + preparing data")
    df = pd.read_pickle(DECK_PICKLE)
    print(f"Loaded {len(df):,} rows / {df['structure_number'].nunique():,} bridges")
    df = prepare_data(df)

    train_df, test_df, _, _ = bridge_level_split(df)

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []

    # Baseline A
    global_summary = run_global(train_df, test_df)
    detail_rows.append(global_summary)
    summary_rows.append({
        **{k: global_summary[k] for k in ["approach", "n_train", "n_test", "mae", "rmse", "r2"]},
        "fit_seconds": global_summary["fit_seconds"],
        "coverage": 1.0,
        "n_strata": 1,
    })

    # Baseline B (one ensemble per item)
    for item_label, split_col in STRATUM_ITEMS.items():
        det, summ = run_dedicated_ensemble(train_df, test_df, item_label, split_col)
        detail_rows.extend(det)
        summary_rows.append(summ)

    # Save
    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)
    detail_df.to_csv(RESULTS_DETAIL, index=False)
    summary_df.to_csv(RESULTS_SUMMARY, index=False)

    # Write a metadata JSON describing which model file corresponds to which
    # stratum, plus the feature ordering and category sets the models expect.
    # The demo app uses this to load + dispatch without re-training.
    dedicated_metadata = {}
    for item_label, split_col in STRATUM_ITEMS.items():
        stratum_to_file = {
            str(r["stratum"]): r["model_filename"]
            for r in detail_rows
            if r["approach"] == f"dedicated_{item_label}"
        }
        dedicated_metadata[item_label] = {
            "split_column": split_col,
            "models": stratum_to_file,
        }
    metadata = {
        "feature_order": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "models_dir": XGB_MODELS_DIR.name,
        "global_model": "xgb_global_0503.json",
        "dedicated": dedicated_metadata,
        "category_values": {
            col: [str(c) for c in train_df[col].cat.categories]
            for col in CATEGORICAL_FEATURES
        },
    }
    XGB_METADATA.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved XGBoost metadata -> {XGB_METADATA}")

    section("Final summary (fleet MAE on the same test set)")
    print(summary_df.to_string(index=False))
    print(f"\nDetail saved to  {RESULTS_DETAIL}")
    print(f"Summary saved to {RESULTS_SUMMARY}")


if __name__ == "__main__":
    main()
