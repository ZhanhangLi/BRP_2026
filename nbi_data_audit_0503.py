"""
nbi_data_audit_0503.py

Fleet-wide data audit on the deck-filtered NBI long DataFrame.

Surfaces:
  1. Per-category row and bridge counts for every embedding variable.
  2. Per-bridge sequence-length distribution + duplicate (bridge, year) detection.
  3. NaN fraction per year x feature (catches the ~62k pre-1999 missing-feature
     pattern flagged in smoke testing).
  4. deck_cond rating distribution overall and per year.

Per project rules: fails loudly on the unexpected, no silent NaN handling, and
all output files carry the _0503 date stamp.

Run after nbi_parser_0503.py:
    python nbi_data_audit_0503.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
AUDIT_DIR = OUT_DIR / "audit_0503"
DECK_PICKLE = OUT_DIR / "nbi_deck_filtered_0503.pkl"


# Categorical variables that will become embeddings in the TFT.
CAT_COLS = [
    "maint_resp", "owner", "func_class", "hwy_system",
    "main_material", "main_design",
    "deck_struct_type", "wearing_surface", "membrane",
    "deck_protection", "scour_critical",
]

# All feature columns we want NaN coverage on, by year.
FEATURE_COLS = [
    "year_built", "adt", "approach_width", "skew",
    "spans_main", "spans_approach", "max_span", "struct_length",
    "roadway_width", "deck_width", "year_recon", "adtt_pct",
    "deck_cond",
]


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def audit_categories(df: pd.DataFrame) -> None:
    section("1. Per-category row & bridge counts")
    for col in CAT_COLS:
        vc = df[col].value_counts(dropna=False).rename("row_count")
        bridges = (
            df.groupby(col, observed=True)["structure_number"]
              .nunique()
              .rename("n_bridges")
        )
        out = pd.concat([vc, bridges], axis=1).sort_values("row_count", ascending=False)
        out.to_csv(AUDIT_DIR / f"category_{col}_0503.csv")
        print(f"\n[{col}]  unique={len(out)}")
        print(out.head(15).to_string())
        small = out[out["row_count"] < 100]
        if not small.empty:
            print(f"  {len(small)} value(s) with <100 rows; "
                  f"smallest is {small['row_count'].min()}")


def audit_sequences(df: pd.DataFrame) -> None:
    section("2. Per-bridge sequence-length distribution")
    seq = df.groupby("structure_number").agg(
        n_records=("file_year", "size"),
        n_unique_years=("file_year", "nunique"),
        first_year=("file_year", "min"),
        last_year=("file_year", "max"),
    )
    seq["span"] = seq["last_year"] - seq["first_year"] + 1
    seq["has_duplicate_years"] = seq["n_records"] != seq["n_unique_years"]
    seq["has_year_gap"] = seq["span"] != seq["n_unique_years"]
    seq.reset_index().to_csv(AUDIT_DIR / "sequence_length_0503.csv", index=False)

    print("\nSummary stats on n_records (rows per bridge):")
    print(seq["n_records"].describe().to_string())

    print("\nDistribution of n_records (top buckets):")
    print(seq["n_records"].value_counts().sort_index(ascending=False).head(15).to_string())

    n_dup = int(seq["has_duplicate_years"].sum())
    n_gap = int(seq["has_year_gap"].sum())
    print(f"\nBridges with duplicate (bridge, year) records : {n_dup}")
    print(f"Bridges with year gaps inside their span     : {n_gap}")

    # Dump duplicates so we can see what they look like.
    if n_dup > 0:
        dup_mask = df.duplicated(subset=["structure_number", "file_year"], keep=False)
        dup_df = (
            df[dup_mask]
              .sort_values(["structure_number", "file_year"])
              .copy()
        )
        dup_df.to_csv(AUDIT_DIR / "duplicates_0503.csv", index=False)
        print(f"\n  -> wrote {len(dup_df)} duplicate rows to duplicates_0503.csv")

        # Show 3 example duplicate groups.
        sample = (
            dup_df.groupby(["structure_number", "file_year"])
                  .size()
                  .reset_index(name="n_rows")
                  .head(3)
        )
        print("\nFirst 3 duplicate groups:")
        for _, row in sample.iterrows():
            sn, fy = row["structure_number"], row["file_year"]
            ex = df[(df["structure_number"] == sn) & (df["file_year"] == fy)]
            cols = ["main_material", "main_design", "deck_struct_type",
                    "deck_cond", "adt", "struct_length", "year_built"]
            print(f"\n  structure={sn!r}, year={fy}, {len(ex)} rows:")
            print(ex[cols].to_string(index=False))


def audit_missing_by_year(df: pd.DataFrame) -> None:
    section("3. NaN fraction per year x feature")

    # Build NaN flags then group — keeps memory low and avoids deprecation warnings.
    flags = df[FEATURE_COLS].isna().copy()
    flags["file_year"] = df["file_year"].values
    nan_by_year = flags.groupby("file_year").mean()
    nan_by_year.to_csv(AUDIT_DIR / "nan_fraction_by_year_0503.csv")

    # Show columns where any year has > 10% NaN
    high = nan_by_year.columns[(nan_by_year > 0.10).any()].tolist()
    if not high:
        print("\nNo feature has >10% NaN in any year.")
        return

    print("\nFeatures with >10% NaN in at least one year (NaN % per year, transposed):")
    table = (nan_by_year[high] * 100).round(1).T
    print(table.to_string())

    # Identify the year boundary where high-NaN features become populated.
    first_pop = {}
    for col in high:
        below_10 = nan_by_year.index[nan_by_year[col] < 0.10]
        first_pop[col] = int(below_10.min()) if len(below_10) else None
    print("\nFirst year with <10% NaN for each affected feature:")
    for col, yr in first_pop.items():
        print(f"  {col:20s}  {yr}")


def audit_target(df: pd.DataFrame) -> None:
    section("4. Target (deck_cond) distribution")

    overall = df["deck_cond"].value_counts(dropna=False).sort_index()
    print("\nOverall:")
    print(overall.to_string())

    # By year — quick check for distributional drift
    by_year = (
        df.groupby("file_year")["deck_cond"]
          .agg(["mean", "std", "count"])
          .round(3)
    )
    by_year.to_csv(AUDIT_DIR / "deck_cond_by_year_0503.csv")
    print("\nMean and std of deck_cond by year:")
    print(by_year.to_string())


def main() -> None:
    if not DECK_PICKLE.exists():
        sys.exit(
            f"Missing pickle {DECK_PICKLE}. Run nbi_parser_0503.py first."
        )
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_pickle(DECK_PICKLE)
    print(f"Loaded {DECK_PICKLE.name}: {len(df):,} rows, "
          f"{df['structure_number'].nunique():,} unique bridges")

    audit_categories(df)
    audit_sequences(df)
    audit_missing_by_year(df)
    audit_target(df)

    section(f"Audit artefacts saved to {AUDIT_DIR}")


if __name__ == "__main__":
    main()
