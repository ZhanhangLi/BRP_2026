"""
tft_train_0503.py

Build TimeSeriesDataSet, train a Temporal Fusion Transformer on the universal
NJ NBI fleet, and evaluate on the held-out test bridges.

Inputs (created by tft_dataprep_0503.py):
  outputs/nbi_tft_long_0503.pkl     long-format DF with split column
  outputs/nbi_tft_split_0503.json   bridge memberships per split

Outputs:
  outputs/tft_checkpoints_0503/tft_best_0503.ckpt   best Lightning checkpoint
  outputs/tft_test_predictions_0503.csv             per-(bridge, time_idx) preds
  outputs/tft_results_0503.csv                      single-row summary metrics

Per project rules:
  - GPU is required. Refuses to train on CPU.
  - Filenames carry _0503 stamp.
  - Errors surface immediately rather than silently degrading.

Run on the Windows machine (RTX 4070):
    python tft_train_0503.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

# Silence one specific cosmetic warning that sklearn emits thousands of times
# during pytorch-forecasting training: StandardScaler is fit on a DataFrame
# (with column names) and called via .transform() on numpy arrays (no names).
# The scaling math is identical; only the metadata mismatch warning fires.
# Targeted filter so other warnings still surface.
warnings.filterwarnings(
    "ignore",
    message=".*X does not have valid feature names.*",
    category=UserWarning,
    module="sklearn",
)

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import lightning.pytorch as pl
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import MAE


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
TFT_PICKLE = OUT_DIR / "nbi_tft_long_0503.pkl"
CHECKPOINT_DIR = OUT_DIR / "tft_checkpoints_0503"
PREDICTIONS_CSV = OUT_DIR / "tft_test_predictions_0503.csv"
RESULTS_CSV = OUT_DIR / "tft_results_0503.csv"


# ---------------------------------------------------------------------------
# Feature classification (must match tft_dataprep_0503.py)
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
TIME_VARYING_UNKNOWN_REALS = ["adt", "adtt_pct", "deck_cond"]


# ---------------------------------------------------------------------------
# Knobs
# ---------------------------------------------------------------------------
MAX_ENCODER_LENGTH = 10
MIN_ENCODER_LENGTH = 5
MAX_PREDICTION_LENGTH = 1
MIN_PREDICTION_LENGTH = 1

HIDDEN_SIZE = 32
ATTENTION_HEAD_SIZE = 4
DROPOUT = 0.1
HIDDEN_CONTINUOUS_SIZE = 8
LEARNING_RATE = 0.03

BATCH_SIZE = 128
MAX_EPOCHS = 30
GRAD_CLIP = 0.1
EARLY_STOP_PATIENCE = 8

# DataLoader workers. 0 is safest on Windows (Lightning + multiprocessing
# sometimes deadlocks). Bump if you're confident it works on your box.
NUM_WORKERS = 0

SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def assert_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() == False. The TFT training script "
            "requires GPU. Reinstall torch with the matching CUDA wheel "
            "or fix your environment before continuing. CPU fallback is "
            "intentionally NOT enabled."
        )
    props = torch.cuda.get_device_properties(0)
    print(f"CUDA: {props.name}, {props.total_memory / 1e9:.1f} GB, "
          f"sm_{props.major}{props.minor}")


# ---------------------------------------------------------------------------
# Build datasets
# ---------------------------------------------------------------------------
def report_categorical_coverage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    """Loud check: which static-categorical values appear in val/test but not train?

    Per the no-silent-error rule we don't want to find these silently mapped to
    an 'unknown' bucket without the user knowing. We log them here and let the
    NaNLabelEncoder(add_nan=True) bucket them at training time.
    """
    print("\nCategorical coverage check (val/test vs train):")
    any_missing = False
    for col in STATIC_CATEGORICALS:
        train_vals = set(train_df[col].astype(str).unique())
        val_unseen = sorted(set(val_df[col].astype(str).unique()) - train_vals)
        test_unseen = sorted(set(test_df[col].astype(str).unique()) - train_vals)
        if val_unseen or test_unseen:
            any_missing = True
            print(f"  {col}: values not in train -> 'unknown' bucket:")
            if val_unseen:
                print(f"    val-only:  {val_unseen}")
            if test_unseen:
                print(f"    test-only: {test_unseen}")
    if not any_missing:
        print("  (all val/test categorical values are present in train)")


def build_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet]:
    report_categorical_coverage(train_df, val_df, test_df)

    # add_nan=True adds an explicit 'unknown' bucket per categorical so that
    # values appearing only in val/test (or future inference data) don't crash
    # the encoder. The pre-check above tells us which values land there.
    cat_encoders = {
        col: NaNLabelEncoder(add_nan=True) for col in STATIC_CATEGORICALS
    }

    print("\nBuilding TimeSeriesDataSet (training spec)...")
    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=TARGET,
        group_ids=[GROUP_ID],
        min_encoder_length=MIN_ENCODER_LENGTH,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=MIN_PREDICTION_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        static_categoricals=STATIC_CATEGORICALS,
        static_reals=STATIC_REALS,
        time_varying_known_reals=["time_idx"] + TIME_VARYING_KNOWN_REALS,
        time_varying_unknown_reals=TIME_VARYING_UNKNOWN_REALS,
        target_normalizer=EncoderNormalizer(),
        categorical_encoders=cat_encoders,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    print("Building val dataset (from training spec)...")
    val = TimeSeriesDataSet.from_dataset(
        training, val_df, predict=False, stop_randomization=True,
    )

    print("Building test dataset (from training spec)...")
    test = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=False, stop_randomization=True,
    )

    print(f"  training samples : {len(training):,}")
    print(f"  validation samples: {len(val):,}")
    print(f"  test samples     : {len(test):,}")
    return training, val, test


def build_model(training: TimeSeriesDataSet) -> TemporalFusionTransformer:
    print("\nBuilding TemporalFusionTransformer.from_dataset...")
    pl.seed_everything(SEED, workers=True)
    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=LEARNING_RATE,
        hidden_size=HIDDEN_SIZE,
        attention_head_size=ATTENTION_HEAD_SIZE,
        dropout=DROPOUT,
        hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,
        output_size=1,           # point estimate
        loss=MAE(),
        log_interval=20,
        reduce_on_plateau_patience=4,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {n_params:,}")
    return model


# ---------------------------------------------------------------------------
# Train + evaluate
# ---------------------------------------------------------------------------
def train(model, train_loader, val_loader) -> tuple[pl.Trainer, ModelCheckpoint]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    early_stop = EarlyStopping(
        monitor="val_loss", min_delta=1e-4,
        patience=EARLY_STOP_PATIENCE, verbose=True, mode="min",
    )
    ckpt = ModelCheckpoint(
        dirpath=str(CHECKPOINT_DIR),
        filename="tft_best_0503",
        monitor="val_loss", mode="min",
        save_top_k=1, verbose=True,
    )
    lr_monitor = LearningRateMonitor()

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu",
        devices=1,
        gradient_clip_val=GRAD_CLIP,
        callbacks=[early_stop, ckpt, lr_monitor],
        log_every_n_steps=20,
        enable_checkpointing=True,
        enable_model_summary=True,
        enable_progress_bar=True,
        deterministic=False,    # full determinism is slow; seed_everything is enough
    )

    print("\nStarting training...")
    t0 = time.time()
    trainer.fit(model, train_loader, val_loader)
    print(f"\nTraining wall time: {(time.time() - t0) / 60:.1f} min")
    print(f"Best checkpoint: {ckpt.best_model_path}")
    return trainer, ckpt


def evaluate(best_tft: TemporalFusionTransformer, test_loader) -> dict:
    section("Test-set evaluation")
    predictions = best_tft.predict(
        test_loader,
        return_index=True,
        return_y=True,
        trainer_kwargs={"accelerator": "gpu", "devices": 1, "enable_progress_bar": True},
    )

    # `predictions.output` shape: (n_samples, max_prediction_length=1)
    y_pred = predictions.output.detach().cpu().numpy().reshape(-1)
    # `predictions.y` is a tuple (target, weight); weight may be None.
    y_true_t = predictions.y[0] if isinstance(predictions.y, (tuple, list)) else predictions.y
    y_true = y_true_t.detach().cpu().numpy().reshape(-1)
    if y_pred.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: y_pred {y_pred.shape} vs y_true {y_true.shape}"
        )

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    print(f"\n  n test samples: {len(y_pred):,}")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")

    # Save per-row predictions
    idx = predictions.index.reset_index(drop=True)
    pred_df = pd.DataFrame({
        GROUP_ID: idx[GROUP_ID].astype(str).values,
        "time_idx": idx["time_idx"].astype(int).values,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    pred_df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"\n  Saved per-row predictions -> {PREDICTIONS_CSV}")

    # Single-row summary
    pd.DataFrame([{
        "model": "tft",
        "n_test": len(y_pred),
        "mae":  round(mae,  4),
        "rmse": round(rmse, 4),
        "r2":   round(r2,   4),
        "hidden_size": HIDDEN_SIZE,
        "attention_head_size": ATTENTION_HEAD_SIZE,
        "max_encoder_length": MAX_ENCODER_LENGTH,
        "max_prediction_length": MAX_PREDICTION_LENGTH,
    }]).to_csv(RESULTS_CSV, index=False)
    print(f"  Saved summary             -> {RESULTS_CSV}")

    return {"mae": mae, "rmse": rmse, "r2": r2, "n": len(y_pred)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not TFT_PICKLE.exists():
        sys.exit(f"Missing {TFT_PICKLE}. Run tft_dataprep_0503.py first.")

    section("CUDA check")
    assert_cuda()

    section("Loading prepped long-format DataFrame")
    df = pd.read_pickle(TFT_PICKLE)
    print(f"Loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")

    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()
    test_df  = df[df["split"] == "test"].copy()
    print(f"  train: {len(train_df):,} rows / {train_df[GROUP_ID].nunique():,} bridges")
    print(f"  val  : {len(val_df):,} rows / {val_df[GROUP_ID].nunique():,} bridges")
    print(f"  test : {len(test_df):,} rows / {test_df[GROUP_ID].nunique():,} bridges")

    section("Building TimeSeriesDataSets")
    training, val, test = build_datasets(train_df, val_df, test_df)

    train_loader = training.to_dataloader(
        train=True, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )
    val_loader = val.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS,
    )
    test_loader = test.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS,
    )

    section("Building model")
    model = build_model(training)

    section("Training")
    trainer, ckpt = train(model, train_loader, val_loader)

    section("Loading best checkpoint")
    best_tft = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
    print(f"Loaded {ckpt.best_model_path}")

    evaluate(best_tft, test_loader)

    section("Done.")


if __name__ == "__main__":
    main()
