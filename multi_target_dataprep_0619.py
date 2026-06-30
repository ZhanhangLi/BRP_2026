"""
multi_target_dataprep_0619.py

Build target-specific prepped pickles for the three Tier-1 expansion targets:

  - Item 59  super_cond     -> outputs/nbi_super_long_0619.pkl
  - Item 60  sub_cond       -> outputs/nbi_sub_long_0619.pkl
  - Item 62  culvert_cond   -> outputs/nbi_culvert_long_0619.pkl

The original deck-condition prep (`nbi_tft_long_0503.pkl` from
tft_dataprep_0503.py) is preserved. Each new pickle has the same column
structure as the deck pickle, with target-specific filtering applied:

  - super:    rows where super_cond is not NaN  (applies to most bridges)
  - sub:      rows where sub_cond is not NaN
  - culvert:  rows where culvert_cond is not NaN  (the culverts we EXCLUDED
              from the deck pipeline -- this brings them back into the
              portal universe)

Common cleaning is the same as tft_dataprep_0503.py:

  - Drop the documented duplicate bridge-year row (1850166, 2007, 1918).
  - Replace empty-string categorical values with "_MISSING".
  - Drop bridges with fewer than MIN_SEQ_LEN yearly records.
  - Bridge-level train/val/test split (random_state=42, 80/10/10).
  - For each static field, replace per-bridge values with the most-recent
    non-null observation.
  - Forward-fill / back-fill time-varying numerics within each bridge.

Per project rules: fail loudly on data anomalies, filenames carry _0619.

Run after the parser (nbi_parser_0503.py):
    python multi_target_dataprep_0619.py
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
PARSED_PICKLE = OUT_DIR / "nbi_long_parsed_0503.pkl"

OUTPUT_BY_TARGET = {
    "super_cond":   OUT_DIR / "nbi_super_long_0619.pkl",
    "sub_cond":     OUT_DIR / "nbi_sub_long_0619.pkl",
    "culvert_cond": OUT_DIR / "nbi_culvert_long_0619.pkl",
}
SPLIT_JSON = OUT_DIR / "nbi_targets_split_0619.json"


# ---------------------------------------------------------------------------
# Knobs (match tft_dataprep_0503.py)
# ---------------------------------------------------------------------------
MIN_SEQ_LEN = 6
RANDOM_STATE = 42
TEST_FRACTION = 0.20
VAL_FRACTION_OF_TRAIN = 0.10
DUP_BRIDGE = ("1850166", 2007, 1918)
GROUP_ID = "structure_number"


# ---------------------------------------------------------------------------
# Feature classification — same as deck prep
# ---------------------------------------------------------------------------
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

# Conditions present in the long DF — used for leakage handling later. NOT
# used here as features. Note we keep all four columns in the pickle so the
# training script can pick its target and exclude the others.
CONDITION_COLUMNS = ["deck_cond", "super_cond", "sub_cond", "culvert_cond"]


# ---------------------------------------------------------------------------
# Targets — define filter rules per target.
# ---------------------------------------------------------------------------
TARGETS = {
    "super_cond": {
        "label": "Superstructure condition (Item 59)",
        "filter": lambda df: df["super_cond"].notna(),
        "applicable_universe": "almost all structures",
    },
    "sub_cond": {
        "label": "Substructure condition (Item 60)",
        "filter": lambda df: df["sub_cond"].notna(),
        "applicable_universe": "almost all structures",
    },
    "culvert_cond": {
        "label": "Culvert condition (Item 62)",
        "filter": lambda df: df["culvert_cond"].notna(),
        "applicable_universe": "culverts only (~3,000 structures)",
    },
}


# ---------------------------------------------------------------------------
# Cleaning pipeline (cloned from tft_dataprep_0503.py with minor refactor)
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def drop_duplicate_row(df: pd.DataFrame) -> pd.DataFrame:
    sn, fy, yb = DUP_BRIDGE
    mask = (df["structure_number"] == sn) & (df["file_year"] == fy) & (df["year_built"] == yb)
    n = int(mask.sum())
    if n == 0:
        return df.copy()
    if n != 1:
        raise ValueError(
            f"Expected 0 or 1 row matching DUP_BRIDGE={DUP_BRIDGE}, found {n}."
        )
    print(f"  dropped duplicate row {DUP_BRIDGE}")
    return df[~mask].copy()


def replace_blank_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    for col in STATIC_CATEGORICALS:
        if col not in df.columns:
            continue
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


def collapse_static_to_most_recent(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values([GROUP_ID, "file_year"]).reset_index(drop=True)
    for col in STATIC_CATEGORICALS:
        s = df[col].astype(str)
        s = s.where(s != "", other=np.nan)
        most_recent = (
            df.assign(_v=s)
              .dropna(subset=["_v"])
              .groupby(GROUP_ID)["_v"]
              .last()
        )
        new_vals = df[GROUP_ID].map(most_recent).fillna("_MISSING")
        all_cats = sorted(set(new_vals.unique()) | {"_MISSING"})
        df[col] = pd.Categorical(new_vals, categories=all_cats)
    for col in STATIC_REALS:
        most_recent = (
            df.dropna(subset=[col]).groupby(GROUP_ID)[col].last()
        )
        new_vals = df[GROUP_ID].map(most_recent)
        if new_vals.isna().any():
            median = float(df[col].median())
            new_vals = new_vals.fillna(median)
        df[col] = new_vals.astype(float)
    return df


def fill_timevarying_nan(df: pd.DataFrame, target: str) -> pd.DataFrame:
    cols = TIME_VARYING_KNOWN_REALS + ["adt", "adtt_pct", target]
    df = df.sort_values([GROUP_ID, "file_year"]).reset_index(drop=True)
    for col in cols:
        if col not in df.columns:
            continue
        before = int(df[col].isna().sum())
        if before == 0:
            continue
        df[col] = df.groupby(GROUP_ID)[col].transform(lambda s: s.ffill().bfill())
        remaining = int(df[col].isna().sum())
        if remaining > 0:
            median = float(df[col].median())
            df[col] = df[col].fillna(median)
            print(f"    {col}: ffill/bfill cleared {before - remaining} NaN; "
                  f"global-median filled {remaining}")
        else:
            print(f"    {col}: ffill/bfill cleared all {before} NaN")
    return df


def add_time_idx(df: pd.DataFrame) -> pd.DataFrame:
    min_year = int(df["file_year"].min())
    df["time_idx"] = (df["file_year"] - min_year).astype(int)
    return df


def make_splits(df: pd.DataFrame) -> tuple[set, set, set]:
    bridges = np.sort(df[GROUP_ID].unique())
    train_b, test_b = train_test_split(
        bridges, test_size=TEST_FRACTION, random_state=RANDOM_STATE,
    )
    train_b2, val_b = train_test_split(
        train_b, test_size=VAL_FRACTION_OF_TRAIN, random_state=RANDOM_STATE + 1,
    )
    return set(train_b2), set(val_b), set(test_b)


def prepare_for_target(parsed_df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Run the full prep pipeline for one target. Returns the long DF."""
    info = TARGETS[target]
    section(f"Preparing target {target}  ({info['label']})")
    print(f"  universe: {info['applicable_universe']}")

    df = parsed_df.copy()
    df = drop_duplicate_row(df)
    df = replace_blank_categoricals(df)

    # Target-specific filter: keep only rows where the target is observed AND
    # age is within plausible range.
    keep_mask = info["filter"](df) & df["age"].between(0, 200)
    n_before = len(df)
    df = df[keep_mask].copy()
    print(f"  filter '{target} not NaN + age in [0,200]': "
          f"{n_before:,} -> {len(df):,} rows")

    df = filter_min_seq_len(df)
    df = collapse_static_to_most_recent(df)
    df = fill_timevarying_nan(df, target)
    df = add_time_idx(df)

    train_set, val_set, test_set = make_splits(df)
    def _split(b: str) -> str:
        if b in train_set:
            return "train"
        if b in val_set:
            return "val"
        if b in test_set:
            return "test"
        raise KeyError(b)
    df["split"] = df[GROUP_ID].map(_split)

    print(f"  final: {len(df):,} rows, {df[GROUP_ID].nunique():,} bridges")
    print(f"         train={sum(df['split']=='train'):,}  "
          f"val={sum(df['split']=='val'):,}  test={sum(df['split']=='test'):,}")

    return df, {"train": sorted(train_set),
                "val":   sorted(val_set),
                "test":  sorted(test_set)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not PARSED_PICKLE.exists():
        sys.exit(f"Missing {PARSED_PICKLE}. Run nbi_parser_0503.py first.")

    section("Loading parsed long DF")
    parsed_df = pd.read_pickle(PARSED_PICKLE)
    print(f"Loaded {len(parsed_df):,} rows / "
          f"{parsed_df[GROUP_ID].nunique():,} bridges")

    split_membership: dict = {}
    for target in TARGETS:
        out_path = OUTPUT_BY_TARGET[target]
        prepped, splits = prepare_for_target(parsed_df, target)
        prepped.to_pickle(out_path)
        print(f"  saved -> {out_path}  ({len(prepped):,} rows)")
        split_membership[target] = splits

    SPLIT_JSON.write_text(json.dumps(split_membership, indent=2))
    section(f"DONE -- {len(TARGETS)} target pickles + split JSON saved to outputs/")


if __name__ == "__main__":
    main()
