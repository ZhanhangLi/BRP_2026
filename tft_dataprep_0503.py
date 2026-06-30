"""
tft_dataprep_0503.py

Reshape the deck-filtered NBI long DataFrame into the long format
pytorch-forecasting's TimeSeriesDataSet expects.

Decisions (per AUDIT_FINDINGS_0503.md):
  - Drop the single duplicate row (1850166 in 2007).
  - Replace empty-string categorical values with the explicit '_MISSING' code.
  - Drop bridges with fewer than 6 yearly records.
  - Bridge-level 80/20 train/test split (random_state=42, matches XGBoost).
    The 80% training portion is further split 90/10 train/val (random_state=43).
  - For each STATIC field, replace per-bridge values with the most-recent
    non-null observation. This frees us from pytorch-forecasting picking the
    first observation arbitrarily, and represents the bridge's CURRENT
    structural identity (mild leakage of recon-event timing for ~few
    structures, accepted for POC).
  - For each TIME-VARYING numeric field, forward-fill then back-fill within
    each bridge; any remaining NaN gets the global column median.

Per project rules:
  - Fail loudly. NaN counts and stability checks printed to stdout.
  - Output filename ends in _0503.

Run after nbi_parser_0503.py:
    python tft_dataprep_0503.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
DECK_PICKLE = OUT_DIR / "nbi_deck_filtered_0503.pkl"
TFT_PICKLE = OUT_DIR / "nbi_tft_long_0503.pkl"
SPLIT_JSON = OUT_DIR / "nbi_tft_split_0503.json"


# ---------------------------------------------------------------------------
# Knobs (matches xgb_baseline_0503.py for fair comparison)
# ---------------------------------------------------------------------------
MIN_SEQ_LEN = 6
RANDOM_STATE = 42
TEST_FRACTION = 0.20
VAL_FRACTION_OF_TRAIN = 0.10
DUP_BRIDGE = ("1850166", 2007, 1918)  # (structure_number, file_year, year_built) to drop


# ---------------------------------------------------------------------------
# Feature classification for the TFT
# ---------------------------------------------------------------------------
GROUP_ID = "structure_number"
TARGET = "deck_cond"

STATIC_CATEGORICALS = [
    "main_material", "main_design", "deck_struct_type",
    "func_class", "maint_resp", "owner", "hwy_system",
    "scour_critical", "wearing_surface", "membrane", "deck_protection",
]
STATIC_REALS = [
    "year_built", "struct_length", "max_span",
    "spans_main", "spans_approach",
    "roadway_width", "deck_width", "approach_width", "skew",
]
TIME_VARYING_KNOWN_REALS = ["age", "years_since_recon"]
TIME_VARYING_UNKNOWN_REALS = ["adt", "adtt_pct", "deck_cond"]   # target included by spec


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def report_nan(df: pd.DataFrame, label: str) -> None:
    cols = (
        STATIC_REALS + TIME_VARYING_KNOWN_REALS + TIME_VARYING_UNKNOWN_REALS
    )
    print(f"\nNaN counts {label}:")
    for c in cols:
        n = int(df[c].isna().sum())
        if n > 0:
            print(f"  {c:22s}  NaN = {n:>6d} / {len(df):,}")
    cat_with_blanks = []
    for c in STATIC_CATEGORICALS:
        s = df[c].astype(str).str.strip()
        n_blank = int((s == "").sum())
        if n_blank > 0:
            cat_with_blanks.append((c, n_blank))
    if cat_with_blanks:
        print("  (categorical blanks)")
        for c, n in cat_with_blanks:
            print(f"  {c:22s}  blank = {n:>6d}")


# ---------------------------------------------------------------------------
# Cleaning steps
# ---------------------------------------------------------------------------
def drop_duplicate_row(df: pd.DataFrame) -> pd.DataFrame:
    sn, fy, yb = DUP_BRIDGE
    mask = (df["structure_number"] == sn) & (df["file_year"] == fy) & (df["year_built"] == yb)
    n = int(mask.sum())
    if n != 1:
        raise ValueError(
            f"Expected exactly 1 row matching DUP_BRIDGE={DUP_BRIDGE}, found {n}. "
            "Has the parser changed?"
        )
    return df[~mask].copy()


def replace_blank_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Empty string -> '_MISSING' literal (preserves the no-silent-error policy)."""
    for col in STATIC_CATEGORICALS:
        cats = df[col].cat.categories
        if "" in cats:
            new_cats = ["_MISSING" if c == "" else c for c in cats]
            df[col] = df[col].cat.rename_categories(new_cats)
    return df


def filter_min_seq_len(df: pd.DataFrame) -> pd.DataFrame:
    seq = df.groupby(GROUP_ID).size()
    keep = seq[seq >= MIN_SEQ_LEN].index
    n_before = df[GROUP_ID].nunique()
    df = df[df[GROUP_ID].isin(keep)].copy()
    n_after = df[GROUP_ID].nunique()
    print(f"  min_seq_len={MIN_SEQ_LEN}: bridges {n_before:,} -> {n_after:,}  "
          f"(dropped {n_before - n_after:,})")
    return df


def stability_check(df: pd.DataFrame) -> None:
    """How often do supposedly-static fields actually change for a bridge?"""
    section("Stability check on STATIC fields (% bridges with >1 unique value)")
    for col in STATIC_CATEGORICALS + STATIC_REALS:
        nu = df.groupby(GROUP_ID)[col].nunique(dropna=True)
        n_var = int((nu > 1).sum())
        pct = 100 * n_var / len(nu)
        marker = "  <-- treating as time-varying may be more honest" if pct > 5 else ""
        print(f"  {col:22s}  >1 unique: {n_var:>5d} ({pct:5.2f}%){marker}")


def collapse_static_to_most_recent(df: pd.DataFrame) -> pd.DataFrame:
    """For each static field, replace per-bridge value with most-recent non-null."""
    df = df.sort_values([GROUP_ID, "file_year"]).reset_index(drop=True)

    # Static categoricals
    for col in STATIC_CATEGORICALS:
        # Most-recent non-null per bridge (use string view to dodge categorical NaN edge cases)
        s = df[col].astype(str)
        s = s.where(s != "", other=np.nan)
        most_recent = (
            df.assign(_v=s)
              .dropna(subset=["_v"])
              .groupby(GROUP_ID)["_v"]
              .last()
        )
        # Re-broadcast across all rows for that bridge
        new_vals = df[GROUP_ID].map(most_recent)
        # If any bridge had no non-null observation, fill with "_MISSING"
        n_filled = int(new_vals.isna().sum())
        if n_filled > 0:
            print(f"  {col}: {n_filled} bridge-rows had no non-null obs; "
                  "using '_MISSING'")
            new_vals = new_vals.fillna("_MISSING")
        # Cast back to category (with the '_MISSING' code in the categories)
        all_cats = sorted(set(new_vals.unique()) | {"_MISSING"})
        df[col] = pd.Categorical(new_vals, categories=all_cats)

    # Static reals
    for col in STATIC_REALS:
        most_recent = (
            df.dropna(subset=[col])
              .groupby(GROUP_ID)[col]
              .last()
        )
        new_vals = df[GROUP_ID].map(most_recent)
        n_missing = int(new_vals.isna().sum())
        if n_missing > 0:
            median = float(df[col].median())
            print(f"  {col}: {n_missing} bridge-rows had no non-null obs; "
                  f"filling with global median {median:.3f}")
            new_vals = new_vals.fillna(median)
        df[col] = new_vals.astype(float)

    return df


def fill_timevarying_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill within bridge then back-fill; remaining NaN -> global median."""
    cols = TIME_VARYING_KNOWN_REALS + TIME_VARYING_UNKNOWN_REALS
    df = df.sort_values([GROUP_ID, "file_year"]).reset_index(drop=True)
    for col in cols:
        before = int(df[col].isna().sum())
        if before == 0:
            continue
        # Forward + back fill within group
        df[col] = (
            df.groupby(GROUP_ID)[col]
              .transform(lambda s: s.ffill().bfill())
        )
        remaining = int(df[col].isna().sum())
        if remaining > 0:
            median = float(df[col].median())
            df[col] = df[col].fillna(median)
            print(f"  {col}: ffill/bfill cleared {before - remaining} NaN; "
                  f"filled remaining {remaining} with global median {median:.3f}")
        else:
            print(f"  {col}: ffill/bfill cleared all {before} NaN")
    return df


def assert_no_nan_in_features(df: pd.DataFrame) -> None:
    """Final guard: TimeSeriesDataSet errors on NaN. Catch it here with context."""
    must_be_clean = (
        STATIC_REALS
        + TIME_VARYING_KNOWN_REALS
        + TIME_VARYING_UNKNOWN_REALS
    )
    bad = {c: int(df[c].isna().sum()) for c in must_be_clean if df[c].isna().any()}
    if bad:
        raise ValueError(
            f"NaN remains in numeric feature columns after fill: {bad}. "
            "Investigate before passing to TimeSeriesDataSet."
        )
    for col in STATIC_CATEGORICALS:
        if df[col].isna().any():
            raise ValueError(f"NaN in categorical column {col} after cleanup.")
    print("\nAll feature columns are NaN-free.")


def add_time_idx(df: pd.DataFrame) -> pd.DataFrame:
    min_year = int(df["file_year"].min())
    df["time_idx"] = (df["file_year"] - min_year).astype(int)
    print(f"  time_idx range: {df['time_idx'].min()} .. {df['time_idx'].max()}  "
          f"(file_year {min_year} .. {int(df['file_year'].max())})")
    return df


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def make_splits(df: pd.DataFrame) -> tuple[set, set, set]:
    bridges = np.sort(df[GROUP_ID].unique())
    train_b, test_b = train_test_split(
        bridges, test_size=TEST_FRACTION, random_state=RANDOM_STATE,
    )
    train_b2, val_b = train_test_split(
        train_b, test_size=VAL_FRACTION_OF_TRAIN, random_state=RANDOM_STATE + 1,
    )
    train_set, val_set, test_set = set(train_b2), set(val_b), set(test_b)
    overlap_tt = train_set & test_set
    overlap_tv = train_set & val_set
    overlap_vt = val_set & test_set
    if overlap_tt or overlap_tv or overlap_vt:
        raise ValueError(
            f"Split leak! train&test={len(overlap_tt)}, train&val={len(overlap_tv)}, "
            f"val&test={len(overlap_vt)}"
        )
    print(f"\nBridge-level split:")
    print(f"  train: {len(train_set):,} bridges")
    print(f"  val  : {len(val_set):,} bridges  (random_state={RANDOM_STATE+1})")
    print(f"  test : {len(test_set):,} bridges  (random_state={RANDOM_STATE})")
    return train_set, val_set, test_set


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not DECK_PICKLE.exists():
        sys.exit(f"Missing {DECK_PICKLE}. Run nbi_parser_0503.py first.")

    section("Load + initial cleaning")
    df = pd.read_pickle(DECK_PICKLE)
    print(f"Loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")

    df = drop_duplicate_row(df)
    df = replace_blank_categoricals(df)
    df = filter_min_seq_len(df)

    report_nan(df, "after initial cleaning")
    stability_check(df)

    section("Collapse static fields to per-bridge most-recent value")
    df = collapse_static_to_most_recent(df)

    section("Forward/back-fill time-varying numerics within each bridge")
    df = fill_timevarying_nan(df)

    section("Final NaN audit")
    report_nan(df, "after fills")
    assert_no_nan_in_features(df)

    section("Add time_idx")
    df = add_time_idx(df)

    section("Bridge-level train/val/test split")
    train_set, val_set, test_set = make_splits(df)

    def _split(b: str) -> str:
        if b in train_set:
            return "train"
        if b in val_set:
            return "val"
        if b in test_set:
            return "test"
        raise KeyError(f"bridge {b!r} not in any split")

    df["split"] = df[GROUP_ID].map(_split)
    print("\nRows per split:")
    print(df["split"].value_counts().to_string())

    # Save
    df.to_pickle(TFT_PICKLE)
    print(f"\nSaved long-format DataFrame -> {TFT_PICKLE}  "
          f"({len(df):,} rows, {df[GROUP_ID].nunique():,} bridges)")

    SPLIT_JSON.write_text(json.dumps({
        "train": sorted(train_set),
        "val":   sorted(val_set),
        "test":  sorted(test_set),
        "config": {
            "min_seq_len": MIN_SEQ_LEN,
            "test_fraction": TEST_FRACTION,
            "val_fraction_of_train": VAL_FRACTION_OF_TRAIN,
            "random_state": RANDOM_STATE,
        },
    }))
    print(f"Saved split membership      -> {SPLIT_JSON}")


if __name__ == "__main__":
    main()
