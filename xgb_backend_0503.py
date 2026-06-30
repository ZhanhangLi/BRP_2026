"""
xgb_backend_0503.py

XGBoost helpers for bridge_predictor_app_0503.py.

Loads the trained models + metadata produced by xgb_baseline_0503.py, and
exposes fitted + future-prediction helpers that mirror the shape of the TFT
helpers in the app.

Two variants supported:
  - Global: one XGBoost trained on all training bridges.
  - Dedicated dispatch: pick the per-stratum XGBoost matching the bridge's
    Item 43A (main_material) value; fall back to global if no model exists
    for that stratum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
XGB_METADATA = OUT_DIR / "xgb_metadata_0503.json"
XGB_MODELS_DIR = OUT_DIR / "xgb_models_0503"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_metadata() -> dict:
    if not XGB_METADATA.exists():
        raise FileNotFoundError(
            f"{XGB_METADATA} not found. Run xgb_baseline_0503.py first so the "
            "global + dedicated XGBoost models are saved under outputs/."
        )
    return json.loads(XGB_METADATA.read_text())


def load_global(metadata: dict) -> XGBRegressor:
    path = XGB_MODELS_DIR / metadata["global_model"]
    if not path.exists():
        raise FileNotFoundError(f"Global XGBoost not found at {path}.")
    m = XGBRegressor()
    m.load_model(str(path))
    return m


def load_dedicated(metadata: dict, item_label: str) -> tuple[dict, str]:
    """Return (stratum_value -> XGBRegressor) and the split-column name."""
    if item_label not in metadata["dedicated"]:
        raise KeyError(
            f"No dedicated ensemble for item {item_label!r} in metadata. "
            f"Available: {list(metadata['dedicated'].keys())}"
        )
    info = metadata["dedicated"][item_label]
    models = {}
    for stratum, fname in info["models"].items():
        p = XGB_MODELS_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Stratum model not found: {p}")
        m = XGBRegressor()
        m.load_model(str(p))
        models[str(stratum)] = m
    return models, info["split_column"]


# ---------------------------------------------------------------------------
# Feature alignment
# ---------------------------------------------------------------------------
def _align_categoricals(df: pd.DataFrame, category_values: dict) -> pd.DataFrame:
    """Force each categorical column to use the training-time category list in
    its training-time order. Values not seen during training become NaN, which
    XGBoost handles via its missing-value branch.
    """
    df = df.copy()
    for col, cats in category_values.items():
        if col in df.columns:
            df[col] = pd.Categorical(df[col].astype(str), categories=cats)
    return df


def _features(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    df = _align_categoricals(df, metadata["category_values"])
    return df[metadata["feature_order"]]


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def compute_fitted(
    model: XGBRegressor, bridges_df: pd.DataFrame, metadata: dict
) -> pd.DataFrame:
    """Per-row predictions for one or more bridges. Returns
    (structure_number, time_idx, file_year, y_true, y_pred).
    The y_true column is read from the metadata's target field (defaults to
    deck_cond), so this function works for any target the model was trained on.
    """
    target_col = metadata.get("target", "deck_cond")
    X = _features(bridges_df, metadata)
    y_pred = model.predict(X)
    return pd.DataFrame({
        "structure_number": bridges_df["structure_number"].astype(str).values,
        "time_idx":         bridges_df["time_idx"].astype(int).values,
        "file_year":        bridges_df["file_year"].astype(int).values,
        "y_true":           bridges_df[target_col].astype(float).values,
        "y_pred":           y_pred.astype(float),
    })


def compute_fitted_dispatched(
    global_model: XGBRegressor,
    stratum_models: dict,
    split_column: str,
    bridges_df: pd.DataFrame,
    metadata: dict,
) -> pd.DataFrame:
    """For each bridge, route rows through the stratum model matching its
    split_column value; fall back to the global model when no stratum model
    exists for that value.
    """
    bridges_df = bridges_df.copy()
    bridges_df["_stratum_val"] = bridges_df[split_column].astype(str)
    pieces = []
    for stratum_val, sub in bridges_df.groupby("_stratum_val", observed=True):
        model = stratum_models.get(str(stratum_val), global_model)
        pieces.append(
            compute_fitted(model, sub.drop(columns=["_stratum_val"]), metadata)
        )
    if not pieces:
        return pd.DataFrame(columns=[
            "structure_number", "time_idx", "file_year", "y_true", "y_pred",
        ])
    return pd.concat(pieces, ignore_index=True)


def _extend_future_rows(
    bridge_df: pd.DataFrame, n_steps: int
) -> pd.DataFrame:
    """Build n_steps synthetic future rows for ONE bridge. ADT and ADTT% are
    held constant at the last observed value (no future covariate forecast).
    Age and years_since_recon are advanced deterministically. All static
    fields are copied from the last observed row.
    """
    bridge_df = bridge_df.sort_values("time_idx").reset_index(drop=True)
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
        # adt, adtt_pct, all categoricals: unchanged (copied from `last`)
        rows.append(row)

    future = pd.DataFrame(rows).reset_index(drop=True)
    # Restore dtypes (pd.DataFrame(rows) often produces all-object columns)
    for col in bridge_df.columns:
        if col not in future.columns:
            continue
        dt = bridge_df[col].dtype
        if isinstance(dt, pd.CategoricalDtype):
            future[col] = pd.Categorical(
                future[col], categories=dt.categories, ordered=dt.ordered,
            )
        elif col in ("file_year", "time_idx"):
            future[col] = future[col].astype(int)
        else:
            try:
                future[col] = future[col].astype(dt)
            except (TypeError, ValueError):
                # If a single column resists casting, raise loudly rather
                # than silently keep object dtype (per no-silent-errors rule).
                raise TypeError(
                    f"Could not cast future-row column {col!r} to dtype {dt}. "
                    "Investigate before predicting."
                )
    return future


def predict_future(
    model: XGBRegressor,
    bridge_df: pd.DataFrame,
    n_steps: int,
    metadata: dict,
) -> pd.DataFrame:
    """Returns (file_year, y_pred) for n_steps future years for ONE bridge."""
    if n_steps < 1:
        return pd.DataFrame(columns=["file_year", "y_pred"])
    future = _extend_future_rows(bridge_df, n_steps)
    X = _features(future, metadata)
    y_pred = model.predict(X)
    return pd.DataFrame({
        "file_year": future["file_year"].astype(int).values,
        "y_pred":    y_pred.astype(float),
    })


def predict_future_dispatched(
    global_model: XGBRegressor,
    stratum_models: dict,
    split_column: str,
    bridge_df: pd.DataFrame,
    n_steps: int,
    metadata: dict,
) -> pd.DataFrame:
    """Dispatch on the bridge's split_column value, then predict_future."""
    if n_steps < 1:
        return pd.DataFrame(columns=["file_year", "y_pred"])
    stratum_val = str(bridge_df[split_column].iloc[-1])
    model = stratum_models.get(stratum_val, global_model)
    return predict_future(model, bridge_df, n_steps, metadata)
