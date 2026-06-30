"""
initial_only_backend_0619.py

Lightweight backend for the "Initial-only" model in the bridge predictor.
Mirrors xgb_backend_0503.py's API (load, compute_fitted, predict_future) but
operates on the single model produced by train_initial_only_0619.py.

This model is XGBoost trained on the 21 base features plus initial_deck_cond
as a 22nd feature. No per-stratum dispatch; one global model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
MODEL_PATH = OUT_DIR / "xgb_initial_only_0619.json"
METADATA_PATH = OUT_DIR / "xgb_initial_only_metadata_0619.json"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"{METADATA_PATH} not found. Run train_initial_only_0619.py first."
        )
    return json.loads(METADATA_PATH.read_text())


def load_model(metadata: dict) -> XGBRegressor:
    path = OUT_DIR / metadata["model_file"]
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}.")
    m = XGBRegressor()
    m.load_model(str(path))
    return m


# ---------------------------------------------------------------------------
# Feature alignment
# ---------------------------------------------------------------------------
def _align_categoricals(df: pd.DataFrame, category_values: dict) -> pd.DataFrame:
    """Force each categorical column to use the training-time category list in
    its training-time order."""
    df = df.copy()
    for col, cats in category_values.items():
        if col in df.columns:
            df[col] = pd.Categorical(df[col].astype(str), categories=cats)
    return df


def _ensure_initial_deck_cond(df: pd.DataFrame) -> pd.DataFrame:
    """If the input frame doesn't already have initial_deck_cond, compute it
    per bridge from the deck_cond column. Per-bridge constant."""
    if "initial_deck_cond" in df.columns and df["initial_deck_cond"].notna().all():
        return df
    df = df.copy()
    if "structure_number" not in df.columns:
        raise ValueError("Cannot compute initial_deck_cond without structure_number.")
    sorted_df = df.sort_values(["structure_number", "time_idx"])
    first_per = (
        sorted_df.dropna(subset=["deck_cond"])
                 .groupby("structure_number", observed=True)["deck_cond"]
                 .first()
                 .astype(float)
    )
    df["initial_deck_cond"] = (
        df["structure_number"].map(first_per).astype(float)
    )
    return df


def _features(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    df = _ensure_initial_deck_cond(df)
    df = _align_categoricals(df, metadata["category_values"])
    return df[metadata["feature_order"]]


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def compute_fitted(model: XGBRegressor, bridges_df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """One prediction per row. Returns (structure_number, time_idx, file_year,
    y_true, y_pred)."""
    X = _features(bridges_df, metadata)
    y_pred = model.predict(X)
    return pd.DataFrame({
        "structure_number": bridges_df["structure_number"].astype(str).values,
        "time_idx":         bridges_df["time_idx"].astype(int).values,
        "file_year":        bridges_df["file_year"].astype(int).values,
        "y_true":           bridges_df["deck_cond"].astype(float).values,
        "y_pred":           y_pred.astype(float),
    })


def _extend_future_rows(bridge_df: pd.DataFrame, n_steps: int) -> pd.DataFrame:
    """Build n_steps synthetic future rows. Holds ADT/ADTT% constant,
    increments age/years_since_recon; initial_deck_cond is a static-per-
    bridge so it's carried forward unchanged."""
    bridge_df = bridge_df.sort_values("time_idx").reset_index(drop=True)
    bridge_df = _ensure_initial_deck_cond(bridge_df)
    last = bridge_df.iloc[-1]
    last_year = int(last["file_year"])
    last_time_idx = int(last["time_idx"])
    year_built = float(last["year_built"])
    last_year_recon = last["year_recon"]
    if pd.isna(last_year_recon) or float(last_year_recon) <= 0:
        last_year_recon = None
    else:
        last_year_recon = float(last_year_recon)

    rows = []
    for step in range(1, n_steps + 1):
        new_year = last_year + step
        new_age = new_year - year_built
        new_ysr = (new_year - last_year_recon) if last_year_recon is not None else new_age
        row = last.copy()
        row["file_year"] = new_year
        row["time_idx"] = last_time_idx + step
        row["age"] = new_age
        row["years_since_recon"] = new_ysr
        rows.append(row)
    future = pd.DataFrame(rows).reset_index(drop=True)
    # Restore dtypes
    for col in bridge_df.columns:
        if col not in future.columns:
            continue
        dt = bridge_df[col].dtype
        if isinstance(dt, pd.CategoricalDtype):
            future[col] = pd.Categorical(future[col], categories=dt.categories, ordered=dt.ordered)
        elif col in ("file_year", "time_idx"):
            future[col] = future[col].astype(int)
        else:
            try:
                future[col] = future[col].astype(dt)
            except (TypeError, ValueError):
                pass
    return future


def predict_future(model: XGBRegressor, bridge_df: pd.DataFrame, n_steps: int,
                   metadata: dict) -> pd.DataFrame:
    if n_steps < 1:
        return pd.DataFrame(columns=["file_year", "y_pred"])
    future = _extend_future_rows(bridge_df, n_steps)
    X = _features(future, metadata)
    y_pred = model.predict(X)
    return pd.DataFrame({
        "file_year": future["file_year"].astype(int).values,
        "y_pred":    y_pred.astype(float),
    })
