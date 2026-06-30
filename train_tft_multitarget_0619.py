"""
train_tft_multitarget_0619.py

Parameterized TFT trainer for any of the Tier-1 condition-rating targets.
Same architecture and hyperparameters as tft_train_0503.py; only the target
column, the input pickle, and the checkpoint dir change per run.

Targets supported:
    super_cond     (Item 59  -- Superstructure condition)
    sub_cond       (Item 60  -- Substructure condition)
    culvert_cond   (Item 62  -- Culvert condition)

Usage:
    python train_tft_multitarget_0619.py --target super_cond
    python train_tft_multitarget_0619.py --target sub_cond
    python train_tft_multitarget_0619.py --target culvert_cond

Outputs per target:
    outputs/tft_checkpoints_<target>_0619/      Lightning checkpoint(s)
    outputs/tft_test_predictions_<target>_0619.csv
    outputs/tft_results_<target>_0619.csv

Leakage handling: time_varying_unknown_reals is built dynamically so the
target sits there but the OTHER three condition columns are not used as
features at all. The static categoricals + static reals + age + ADT remain
the same as the deck-condition pipeline.

GPU required. Refuses to run on CPU.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

# Silence the cosmetic sklearn warning the predictor app silences.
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
    EarlyStopping, LearningRateMonitor, ModelCheckpoint,
)

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import MAE


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

INPUT_PICKLE = {
    "super_cond":   OUT_DIR / "nbi_super_long_0619.pkl",
    "sub_cond":     OUT_DIR / "nbi_sub_long_0619.pkl",
    "culvert_cond": OUT_DIR / "nbi_culvert_long_0619.pkl",
}
TARGET_LABEL = {
    "super_cond":   "Superstructure condition (Item 59)",
    "sub_cond":     "Substructure condition (Item 60)",
    "culvert_cond": "Culvert condition (Item 62)",
}


# ---------------------------------------------------------------------------
# Feature classification (same shape as tft_train_0503.py)
# ---------------------------------------------------------------------------
GROUP_ID = "structure_number"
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

# Hyperparameters (match tft_train_0503.py)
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
NUM_WORKERS = 0
SEED = 42


def section(t: str) -> None:
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def assert_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() == False. TFT training needs GPU."
        )
    props = torch.cuda.get_device_properties(0)
    print(f"CUDA: {props.name}, {props.total_memory / 1e9:.1f} GB")


def build_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
):
    """Build TimeSeriesDataSet using `target` as the y. The three other
    condition ratings are NOT included in any feature list, so they cannot
    leak."""
    tvur = ["adt", "adtt_pct", target]

    print(f"\nBuilding TimeSeriesDataSet for target={target!r}")
    cat_encoders = {col: NaNLabelEncoder(add_nan=True) for col in STATIC_CATEGORICALS}
    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=target,
        group_ids=[GROUP_ID],
        min_encoder_length=MIN_ENCODER_LENGTH,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=MIN_PREDICTION_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        static_categoricals=STATIC_CATEGORICALS,
        static_reals=STATIC_REALS,
        time_varying_known_reals=["time_idx"] + TIME_VARYING_KNOWN_REALS,
        time_varying_unknown_reals=tvur,
        target_normalizer=EncoderNormalizer(),
        categorical_encoders=cat_encoders,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )
    val = TimeSeriesDataSet.from_dataset(
        training, val_df, predict=False, stop_randomization=True,
    )
    test = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=False, stop_randomization=True,
    )
    print(f"  training samples : {len(training):,}")
    print(f"  validation samples: {len(val):,}")
    print(f"  test samples     : {len(test):,}")
    return training, val, test


def build_model(training: TimeSeriesDataSet) -> TemporalFusionTransformer:
    pl.seed_everything(SEED, workers=True)
    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=LEARNING_RATE,
        hidden_size=HIDDEN_SIZE,
        attention_head_size=ATTENTION_HEAD_SIZE,
        dropout=DROPOUT,
        hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,
        output_size=1,
        loss=MAE(),
        log_interval=20,
        reduce_on_plateau_patience=4,
    )
    print(f"  parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


def train(model, train_loader, val_loader, checkpoint_dir: Path, target: str):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    early_stop = EarlyStopping(
        monitor="val_loss", min_delta=1e-4,
        patience=EARLY_STOP_PATIENCE, verbose=True, mode="min",
    )
    ckpt = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename=f"tft_best_{target}_0619",
        monitor="val_loss", mode="min",
        save_top_k=1, verbose=True,
    )
    lr_monitor = LearningRateMonitor()

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu", devices=1,
        gradient_clip_val=GRAD_CLIP,
        callbacks=[early_stop, ckpt, lr_monitor],
        log_every_n_steps=20,
        enable_checkpointing=True,
        enable_model_summary=True,
        enable_progress_bar=True,
        deterministic=False,
    )
    t0 = time.time()
    trainer.fit(model, train_loader, val_loader)
    print(f"\nTraining wall time: {(time.time() - t0) / 60:.1f} min")
    print(f"Best checkpoint: {ckpt.best_model_path}")
    return ckpt


def evaluate(best_tft, test_loader, target: str,
             predictions_csv: Path, results_csv: Path):
    section("Test-set evaluation")
    preds = best_tft.predict(
        test_loader, return_index=True, return_y=True,
        trainer_kwargs={"accelerator": "gpu", "devices": 1,
                        "enable_progress_bar": True},
    )
    y_pred = preds.output.detach().cpu().numpy().reshape(-1)
    y_true_t = preds.y[0] if isinstance(preds.y, (tuple, list)) else preds.y
    y_true = y_true_t.detach().cpu().numpy().reshape(-1)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    print(f"\n  n test samples: {len(y_pred):,}")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")

    idx = preds.index.reset_index(drop=True)
    pred_df = pd.DataFrame({
        GROUP_ID: idx[GROUP_ID].astype(str).values,
        "time_idx": idx["time_idx"].astype(int).values,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    pred_df.to_csv(predictions_csv, index=False)
    pd.DataFrame([{
        "model": "tft",
        "target": target,
        "n_test": len(y_pred),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "hidden_size": HIDDEN_SIZE,
        "attention_head_size": ATTENTION_HEAD_SIZE,
        "max_encoder_length": MAX_ENCODER_LENGTH,
        "max_prediction_length": MAX_PREDICTION_LENGTH,
    }]).to_csv(results_csv, index=False)
    print(f"\n  saved per-row predictions -> {predictions_csv}")
    print(f"  saved summary             -> {results_csv}")


# ---------------------------------------------------------------------------
def train_for_target(target: str) -> None:
    pickle = INPUT_PICKLE[target]
    if not pickle.exists():
        sys.exit(f"Missing {pickle}. Run multi_target_dataprep_0619.py first.")

    section(f"TFT training for {target}  ({TARGET_LABEL[target]})")
    assert_cuda()

    df = pd.read_pickle(pickle)
    print(f"  loaded {len(df):,} rows / {df[GROUP_ID].nunique():,} bridges")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    print(f"  train: {len(train_df):,} / val: {len(val_df):,} / "
          f"test: {len(test_df):,}")

    training, val, test = build_datasets(train_df, val_df, test_df, target)
    train_loader = training.to_dataloader(
        train=True, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )
    val_loader = val.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS,
    )
    test_loader = test.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS,
    )

    model = build_model(training)

    checkpoint_dir = OUT_DIR / f"tft_checkpoints_{target}_0619"
    ckpt = train(model, train_loader, val_loader, checkpoint_dir, target)

    best_tft = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
    print(f"Loaded {ckpt.best_model_path}")

    evaluate(
        best_tft, test_loader, target,
        OUT_DIR / f"tft_test_predictions_{target}_0619.csv",
        OUT_DIR / f"tft_results_{target}_0619.csv",
    )

    section(f"DONE -- {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=list(INPUT_PICKLE.keys()),
        required=True,
        help="Target column to train for.",
    )
    args = parser.parse_args()
    train_for_target(args.target)


if __name__ == "__main__":
    main()
