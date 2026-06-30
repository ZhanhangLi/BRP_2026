"""
initial_only_dataprep_0619.py

Build the data for the "Initial-only" model -- a proof-of-concept that tests
whether the bridge's DNA + its single initial condition rating is enough to
predict future deck condition, WITHOUT giving the model any historical deck
condition time series.

Hypothesis (from Zhanhang): the current TFT's MAE of 0.10 is almost entirely
lag-1 persistence. If we strip the entire historical deck-condition series
out of the input and replace it with just the bridge's *initial* observed
rating, the model has to actually use Bridge DNA to predict. Whether it can
still predict well tells us how much of the model's "knowledge" lives in the
static features vs the autocorrelation crutch.

This script:
  - Loads the existing deck pickle nbi_tft_long_0503.pkl
  - For each bridge, computes initial_deck_cond = the earliest observed
    deck_cond value (typically the 1992 rating, or the first non-NaN year)
  - Adds it as a constant-per-bridge column
  - Saves nbi_initial_only_long_0619.pkl with the new column added

Run after tft_dataprep_0503.py has been completed:
    python initial_only_dataprep_0619.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SOURCE_PICKLE = OUT_DIR / "nbi_tft_long_0503.pkl"
OUTPUT_PICKLE = OUT_DIR / "nbi_initial_only_long_0619.pkl"

GROUP_ID = "structure_number"


def section(t: str) -> None:
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def main() -> None:
    if not SOURCE_PICKLE.exists():
        sys.exit(f"Missing {SOURCE_PICKLE}. Run tft_dataprep_0503.py first.")

    section("Loading deck-condition prepped pickle")
    df = pd.read_pickle(SOURCE_PICKLE)
    print(f"Loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")

    section("Computing initial_deck_cond per bridge")
    # Per bridge: the deck_cond observed at the earliest time_idx (with a
    # non-null deck_cond). If a bridge somehow has all-NaN deck_cond it would
    # have been filtered out upstream -- we still guard against it.
    df = df.sort_values([GROUP_ID, "time_idx"]).reset_index(drop=True)
    nan_mask = df["deck_cond"].isna()
    if nan_mask.any():
        # Per the no-silent-error rule, surface this loudly. Shouldn't happen
        # because the deck pickle already filtered NaN targets.
        n_nan = int(nan_mask.sum())
        raise ValueError(
            f"{n_nan} rows in the deck pickle have NaN deck_cond. "
            "Source pickle should not contain these. Investigate."
        )

    first_per_bridge = (
        df.groupby(GROUP_ID, observed=True)["deck_cond"]
          .first()
          .astype(float)
    )
    df["initial_deck_cond"] = df[GROUP_ID].map(first_per_bridge).astype(float)

    print(f"  computed initial_deck_cond for {len(first_per_bridge):,} bridges")
    print(f"  distribution:")
    print(first_per_bridge.value_counts().sort_index().to_string())

    # Save
    df.to_pickle(OUTPUT_PICKLE)
    section(f"DONE -- saved {OUTPUT_PICKLE} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
