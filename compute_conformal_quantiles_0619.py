"""
compute_conformal_quantiles_0619.py

One-time calibration script that produces per-model, per-horizon, asymmetric
residual quantiles for confidence-interval bands in the predictor panel.

Output: outputs/conformal_quantiles_0619.json
        {
          "TFT":                          {"1": {...quantiles...}, ..., "5": {...}},
          "Global XGBoost":               {"1": {...}, ..., "5": {...}},
          "Dedicated XGBoost (Item 43A)": {
            "default":     {"1": {...}, ..., "5": {...}},
            "by_stratum":  {"3": {"1": {...}, ...}, "5": {...}, ...}
          }
        }

Each quantile dict has six keys: q05, q125, q25, q75, q875, q95 -- the
empirical signed-residual quantiles at those probability levels. The CI bands
are formed by adding these to the model's point prediction:
    50% band -> [y_pred + q25, y_pred + q75]
    75% band -> [y_pred + q125, y_pred + q875]
    90% band -> [y_pred + q05, y_pred + q95]
Asymmetry is preserved because the quantiles come from the *signed* residual
distribution, not from |residual|.

Method (per PORTAL_EXTENSION_PLAN_0619.md §4):
- One cutoff per val bridge: history = first (len - MAX_HORIZON) records.
- Predict h = 1..5 years ahead from that cutoff for each loaded model.
- Compare to known truth, accumulate residuals e = y_true - y_pred per horizon.
- Take np.quantile of those residuals at the six probability levels.
- For Dedicated XGBoost, also compute per-stratum quantiles (with fallback to
  the default global-XGB quantiles for stratum values that have fewer than
  MIN_STRATUM_SAMPLES val bridges).

Per project rules: fail loudly, no silent NaN handling, _MMDD date stamp on
the output file.

Run on Windows (RTX 4070):
    python compute_conformal_quantiles_0619.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Silence the same sklearn cosmetic warning the predictor app silences.
warnings.filterwarnings(
    "ignore",
    message=".*X does not have valid feature names.*",
    category=UserWarning,
    module="sklearn",
)

import xgb_backend_0503 as xb
from pytorch_forecasting import TemporalFusionTransformer

# Re-use the predictor app's TFT data-set builder + autoregressive forecaster.
# Importing the app pulls in tkinter on Windows; that's fine.
from bridge_predictor_app_0503 import (
    build_training_dataset,
    autoregressive_predict,
    find_latest_checkpoint,
    GROUP_ID,
)


# ---------------------------------------------------------------------------
# Paths + constants
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
TFT_PICKLE = OUT_DIR / "nbi_tft_long_0503.pkl"
OUTPUT_JSON = OUT_DIR / "conformal_quantiles_0619.json"

MAX_HORIZON = 5
QUANTILE_LEVELS = [0.05, 0.125, 0.25, 0.75, 0.875, 0.95]
QUANTILE_KEYS = ["q05", "q125", "q25", "q75", "q875", "q95"]
MIN_STRATUM_SAMPLES = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def quantile_dict(residuals: list[float]) -> dict:
    """Empirical quantiles at QUANTILE_LEVELS, rounded to 4 decimals."""
    arr = np.asarray(residuals, dtype=float)
    qs = np.quantile(arr, QUANTILE_LEVELS)
    return {k: round(float(v), 4) for k, v in zip(QUANTILE_KEYS, qs)}


def per_horizon_quantiles(residuals_by_h: dict, label: str) -> dict:
    """Build {str(h): quantile_dict} for h = 1..MAX_HORIZON, skipping any
    horizon whose residual sample is too small."""
    out = {}
    for h in range(1, MAX_HORIZON + 1):
        residuals = residuals_by_h.get(h, [])
        if len(residuals) < MIN_STRATUM_SAMPLES:
            print(f"  [{label}] h={h}: only {len(residuals)} samples "
                  f"(<{MIN_STRATUM_SAMPLES}); skipping")
            continue
        out[str(h)] = quantile_dict(residuals)
        d = out[str(h)]
        print(f"  [{label}] h={h}: n={len(residuals):4d}  "
              f"q05={d['q05']:+.3f}  q25={d['q25']:+.3f}  "
              f"q75={d['q75']:+.3f}  q95={d['q95']:+.3f}")
    return out


# ---------------------------------------------------------------------------
# XGBoost calibration (Global + Dedicated 43A)
# ---------------------------------------------------------------------------
def _build_future_row(history: pd.DataFrame, h: int) -> pd.DataFrame:
    """Take the last row of `history`, advance year/age by h, hold other
    fields constant. Used as the synthetic prediction input row for XGBoost.
    """
    if h < 1:
        raise ValueError("h must be >= 1")
    last = history.iloc[-1:].copy()
    last["file_year"] = int(last["file_year"].iloc[0]) + h
    last["time_idx"] = int(last["time_idx"].iloc[0]) + h
    last["age"] = float(last["age"].iloc[0]) + h
    last["years_since_recon"] = float(last["years_since_recon"].iloc[0]) + h
    return last


def calibrate_xgboost(
    label: str,
    model_picker,           # callable: (bridge_first_row) -> model
    metadata: dict,
    val_bridges: list,
    full_df: pd.DataFrame,
    track_stratum: bool = False,
) -> tuple[dict, dict]:
    """Run XGBoost forecasts at h = 1..MAX_HORIZON for every val bridge.

    Returns (per_horizon_residuals, per_stratum_residuals).
    per_stratum_residuals is keyed by main_material code; empty if
    track_stratum is False.
    """
    print(f"\n[{label}] calibrating on {len(val_bridges):,} val bridges...")
    t0 = time.time()
    residuals_by_h: dict = {h: [] for h in range(1, MAX_HORIZON + 1)}
    residuals_by_stratum_h: dict = {}   # mat_code -> {h: [...]}

    by_bridge = dict(tuple(full_df.groupby(GROUP_ID, observed=True)))
    n_skip = 0
    for bid in val_bridges:
        bdf = by_bridge.get(bid)
        if bdf is None or len(bdf) < MAX_HORIZON + 2:
            n_skip += 1
            continue
        bdf = bdf.sort_values("time_idx").reset_index(drop=True)
        cutoff = len(bdf) - MAX_HORIZON
        history = bdf.iloc[:cutoff]
        truth_rows = bdf.iloc[cutoff : cutoff + MAX_HORIZON]
        if len(truth_rows) < MAX_HORIZON:
            n_skip += 1
            continue

        model = model_picker(history.iloc[-1])
        mat = str(history["main_material"].iloc[-1])
        if track_stratum:
            residuals_by_stratum_h.setdefault(mat, {h: [] for h in range(1, MAX_HORIZON + 1)})

        for h in range(1, MAX_HORIZON + 1):
            future_row = _build_future_row(history, h)
            X = xb._features(future_row, metadata)
            y_pred = float(model.predict(X)[0])
            y_true = float(truth_rows.iloc[h - 1]["deck_cond"])
            e = y_true - y_pred
            residuals_by_h[h].append(e)
            if track_stratum:
                residuals_by_stratum_h[mat][h].append(e)

    secs = time.time() - t0
    print(f"  {len(val_bridges) - n_skip:,} bridges used  ({n_skip} skipped "
          f"for short history)  --  {secs:.1f}s")
    return residuals_by_h, residuals_by_stratum_h


# ---------------------------------------------------------------------------
# TFT calibration (autoregressive)
# ---------------------------------------------------------------------------
def calibrate_tft(
    tft_model: TemporalFusionTransformer,
    training_ds,
    val_bridges: list,
    full_df: pd.DataFrame,
    min_year: int,
) -> dict:
    """Run TFT autoregressive forecasts at h = 1..MAX_HORIZON for every val
    bridge. This is the slow path -- each bridge requires MAX_HORIZON
    sequential model.predict() calls."""
    print(f"\n[TFT] calibrating on {len(val_bridges):,} val bridges  "
          f"(autoregressive -- this is the slow loop)")
    t0 = time.time()
    residuals_by_h: dict = {h: [] for h in range(1, MAX_HORIZON + 1)}

    by_bridge = dict(tuple(full_df.groupby(GROUP_ID, observed=True)))
    n_skip = 0
    for n_done, bid in enumerate(val_bridges, start=1):
        bdf = by_bridge.get(bid)
        if bdf is None or len(bdf) < MAX_HORIZON + 6:
            n_skip += 1
            continue
        bdf = bdf.sort_values("time_idx").reset_index(drop=True)
        cutoff = len(bdf) - MAX_HORIZON
        history = bdf.iloc[:cutoff].copy()
        truth_rows = bdf.iloc[cutoff : cutoff + MAX_HORIZON]
        if len(truth_rows) < MAX_HORIZON:
            n_skip += 1
            continue

        try:
            pred_df = autoregressive_predict(
                training_ds, tft_model, history, MAX_HORIZON, min_year,
            )
        except Exception as exc:
            print(f"    bridge {bid}: TFT predict failed ({exc}); skipping")
            n_skip += 1
            continue

        if len(pred_df) < MAX_HORIZON:
            n_skip += 1
            continue
        for h in range(1, MAX_HORIZON + 1):
            y_pred = float(pred_df.iloc[h - 1]["y_pred"])
            y_true = float(truth_rows.iloc[h - 1]["deck_cond"])
            residuals_by_h[h].append(y_true - y_pred)

        if n_done % 25 == 0:
            elapsed = time.time() - t0
            rate = n_done / elapsed if elapsed > 0 else 0
            remaining = (len(val_bridges) - n_done) / max(rate, 1e-9)
            print(f"    {n_done}/{len(val_bridges)} bridges  "
                  f"({rate:.1f}/s, ~{remaining/60:.1f} min remaining)")

    secs = time.time() - t0
    print(f"  total {len(val_bridges) - n_skip:,} bridges used "
          f"({n_skip} skipped)  --  {secs/60:.1f} min")
    return residuals_by_h


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not TFT_PICKLE.exists():
        sys.exit(f"Missing {TFT_PICKLE}; run tft_dataprep_0503.py first.")

    section("Loading data + models")
    df = pd.read_pickle(TFT_PICKLE)
    print(f"Loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    val_bridges = sorted(val_df[GROUP_ID].astype(str).unique())
    print(f"  train bridges: {train_df[GROUP_ID].nunique():,}")
    print(f"  val   bridges: {len(val_bridges):,}")
    min_year = int(df["file_year"].min())

    # XGBoost
    xgb_meta = xb.load_metadata()
    xgb_global = xb.load_global(xgb_meta)
    xgb_43A_models, xgb_43A_split_col = xb.load_dedicated(xgb_meta, "43A")
    print(f"  XGBoost loaded: global + {len(xgb_43A_models)} per-stratum 43A models")

    # TFT
    training_ds = build_training_dataset(train_df)
    ckpt = find_latest_checkpoint()
    print(f"  Loading TFT checkpoint {ckpt}")
    tft_model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt))
    tft_model.eval()
    if torch.cuda.is_available():
        print(f"  CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("  WARNING: CUDA not available; TFT calibration will be slow on CPU")

    # ----- Global XGBoost -----
    section("XGBoost Global -- calibrate")
    def pick_global(_row):
        return xgb_global
    g_residuals, _ = calibrate_xgboost(
        "Global XGBoost", pick_global, xgb_meta, val_bridges, df,
        track_stratum=False,
    )
    section("Quantiles -- Global XGBoost")
    global_xgb_q = per_horizon_quantiles(g_residuals, "Global XGBoost")

    # ----- Dedicated XGBoost (Item 43A) -----
    section("XGBoost Dedicated (Item 43A) -- calibrate")
    def pick_dedicated(row):
        mat = str(row.get("main_material", ""))
        return xgb_43A_models.get(mat, xgb_global)
    d_residuals, d_per_stratum = calibrate_xgboost(
        "Dedicated XGBoost (Item 43A)", pick_dedicated, xgb_meta, val_bridges, df,
        track_stratum=True,
    )
    section("Quantiles -- Dedicated XGBoost (default)")
    dedicated_default_q = per_horizon_quantiles(d_residuals, "Ded.XGB default")
    section("Quantiles -- Dedicated XGBoost (per stratum, where sample >=30)")
    dedicated_by_stratum = {}
    for mat, h_dict in sorted(d_per_stratum.items()):
        per_h = per_horizon_quantiles(h_dict, f"Ded.XGB 43A={mat}")
        if per_h:
            dedicated_by_stratum[mat] = per_h

    # ----- TFT -----
    section("TFT autoregressive -- calibrate")
    tft_residuals = calibrate_tft(tft_model, training_ds, val_bridges, df, min_year)
    section("Quantiles -- TFT")
    tft_q = per_horizon_quantiles(tft_residuals, "TFT")

    # ----- Assemble + save -----
    output = {
        "TFT": tft_q,
        "Global XGBoost": global_xgb_q,
        "Dedicated XGBoost (Item 43A)": {
            "default": dedicated_default_q,
            "by_stratum": dedicated_by_stratum,
        },
        "_meta": {
            "max_horizon": MAX_HORIZON,
            "quantile_levels": QUANTILE_LEVELS,
            "quantile_keys": QUANTILE_KEYS,
            "min_stratum_samples": MIN_STRATUM_SAMPLES,
            "n_val_bridges": len(val_bridges),
            "computed": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": (
                "Empirical signed-residual quantiles on val set. "
                "CI band at level alpha = [y_pred + q(alpha/2), "
                "y_pred + q(1 - alpha/2)]. See "
                "PORTAL_EXTENSION_PLAN_0619.md sec. 4 for the full method."
            ),
        },
    }
    OUTPUT_JSON.write_text(json.dumps(output, indent=2))
    section(f"DONE -- wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
