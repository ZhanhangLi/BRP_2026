"""
make_loss_plot_0503.py

Plot the TFT's per-epoch train and validation loss from Lightning's CSV logs
(default location: ./lightning_logs/version_*/metrics.csv).

By default reads the most recent version_* directory (the most recent run).

Run:
    python make_loss_plot_0503.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
LOG_ROOT = HERE / "lightning_logs"
OUT_PNG = HERE / "outputs" / "tft_loss_curves_0503.png"


def find_latest_version() -> Path:
    if not LOG_ROOT.is_dir():
        raise FileNotFoundError(
            f"{LOG_ROOT} not found — has training been run?"
        )
    versions = sorted(
        [p for p in LOG_ROOT.glob("version_*") if (p / "metrics.csv").exists()],
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not versions:
        raise FileNotFoundError(
            f"No version_*/metrics.csv under {LOG_ROOT}"
        )
    return versions[-1]


def main() -> None:
    version_dir = find_latest_version()
    metrics_csv = version_dir / "metrics.csv"
    print(f"Reading {metrics_csv}")

    df = pd.read_csv(metrics_csv)
    print(f"  {len(df):,} rows; columns: {list(df.columns)}")

    # train_loss_epoch is logged once per epoch (when the epoch ends).
    # val_loss is logged once per epoch (at validation).
    train = df[df["train_loss_epoch"].notna()][["epoch", "train_loss_epoch"]].copy()
    val = df[df["val_loss"].notna()][["epoch", "val_loss"]].copy()

    if len(train) == 0 and len(val) == 0:
        raise RuntimeError(
            "No per-epoch train_loss_epoch or val_loss rows found. "
            "Was the training cut short?"
        )

    print(f"  per-epoch train rows: {len(train)}")
    print(f"  per-epoch val rows  : {len(val)}")
    print(f"\nFinal train_loss_epoch: {train['train_loss_epoch'].iloc[-1]:.4f}")
    print(f"Best  val_loss        : {val['val_loss'].min():.4f}  "
          f"(epoch {int(val.loc[val['val_loss'].idxmin(), 'epoch'])})")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        train["epoch"], train["train_loss_epoch"],
        marker="o", linewidth=2, label="train (MAE)",
    )
    ax.plot(
        val["epoch"], val["val_loss"],
        marker="s", linewidth=2, label="val (MAE)",
    )
    best_val_epoch = int(val.loc[val["val_loss"].idxmin(), "epoch"])
    best_val_value = float(val["val_loss"].min())
    ax.axvline(best_val_epoch, color="grey", linestyle=":", alpha=0.6,
               label=f"best val (epoch {best_val_epoch}, MAE {best_val_value:.4f})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE loss (deck_cond units)")
    ax.set_title("TFT training: train vs val loss per epoch")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"\nSaved {OUT_PNG}")


if __name__ == "__main__":
    main()
