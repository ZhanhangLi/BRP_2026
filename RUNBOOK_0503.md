# NBI TFT POC — Runbook

_For re-running the pipeline end-to-end on a fresh Windows machine._
_Companion to `SUMMARY_0503.md` (results) and `TFT_PROJECT_PLAN_0503.md` (rationale)._

---

## 0. Prerequisites

### 0.1 Hardware

- **GPU**: NVIDIA with CUDA capability ≥ sm_70 and ≥ 8 GB VRAM. Built and tested on RTX 4070 (12 GB).
- **CPU+RAM**: any modern 8-core / 16 GB box is fine. Parser runs in 1–2 min on CPU.
- **Disk**: ~500 MB for raw NBI text files, ~600 MB for output pickles + checkpoints.

### 0.2 Driver / CUDA

```powershell
nvidia-smi          # confirm driver and CUDA version >= 12.4
nvcc --version      # CUDA toolkit (only matters for source builds; PyTorch ships its own runtime)
```

We tested with: driver 591.74, CUDA 13.1 driver, CUDA toolkit 12.5, RTX 4070.

### 0.3 Windows Long Path support

**Must be enabled** before installing pytorch-forecasting (it has deeply nested module paths). Run PowerShell **as Administrator**:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

Then close and reopen PowerShell. Without this, pytorch-forecasting installs partially and fails at import.

### 0.4 Python

- Python 3.10–3.13 (tested on 3.13.13).
- Microsoft Store Python works *if* long paths are enabled (see 0.3). A regular Python install + venv is more predictable.

### 0.5 Source data

```
BRP\NBI_BE_DATA\NBI\
    NJ92.txt
    NJ93.txt
    ...
    NJ25.txt
    NBI Record Format.pdf
```

If you don't have these, download from FHWA's bulk NBI download page.

---

## 1. One-time install

```powershell
cd C:\Users\wisth\OneDrive\Desktop\LocalClaudeProject\BRP

# PyTorch with CUDA 12.4 (works with driver 591.74; cu126 also fine)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Everything else
pip install pytorch-forecasting pytorch-lightning pandas numpy scikit-learn xgboost matplotlib tabulate

# Verify
python verify_env_0503.py
```

The verify script hard-fails if anything's missing or `torch.cuda.is_available()` is False.

---

## 2. Run order

Each step expects the previous step's output. Run in this order from the project root:

| # | Command | Wall time | Outputs |
|--:|---------|-----------|---------|
| 1 | `python verify_env_0503.py` | <5 s | (just prints; raises on missing deps) |
| 2 | `python nbi_parser_0503.py` | 1–2 min | `outputs/nbi_long_parsed_0503.pkl`, `outputs/nbi_deck_filtered_0503.pkl` |
| 3 | `python nbi_data_audit_0503.py` | <30 s | `outputs/audit_0503/` (CSVs) |
| 4 | `python xgb_baseline_0503.py` | 5–10 min | `outputs/xgb_baseline_summary_0503.csv`, `..._detail_0503.csv` |
| 5 | `python tft_dataprep_0503.py` | <30 s | `outputs/nbi_tft_long_0503.pkl`, `outputs/nbi_tft_split_0503.json` |
| 6 | `python tft_train_0503.py` | 60–90 min | `outputs/tft_checkpoints_0503/*.ckpt`, `outputs/tft_test_predictions_0503.csv`, `outputs/tft_results_0503.csv`, `lightning_logs/version_*/` |
| 7 | `python make_loss_plot_0503.py` | <10 s | `outputs/tft_loss_curves_0503.png` |

**Steps 2–4 are CPU-bound.** Step 6 needs the GPU.

---

## 3. What each step is doing

### Step 2 — `nbi_parser_0503.py`

Walks every `NJ??.txt` file. Each line padded to 445 chars and sliced by absolute column position per the FHWA NBI Record Format spec. Tolerant numeric coercion treats documented missing tokens (`N`, `NN`, `NNN`, `*`, blank) as NaN; anything else raises with a sample of bad values.

Expected output ends with:
```
Final deck-model frame: 192,792 rows, 6,460 unique bridges
Saved deck-modeling subset    -> .../outputs/nbi_deck_filtered_0503.pkl  (192,792 rows)
```

If the row count differs materially, the source NBI files differ from what was tested. Investigate before continuing.

### Step 3 — `nbi_data_audit_0503.py`

Per-category row + bridge counts, sequence-length distribution, duplicate detection, NaN coverage by year. Surfaces anomalies (one duplicate row, ~3% bridges with year gaps) before they affect modeling. See `AUDIT_FINDINGS_0503.md` for the documented decisions.

### Step 4 — `xgb_baseline_0503.py`

Two reference models on the same bridge-level 80/20 split:
1. Global XGBoost on all training-bridge rows.
2. Per-stratum dedicated XGBoosts for Items 43A, 107, 108C; weighted-average MAE across covered strata.

Expected fleet MAEs: 0.628 (global) and 0.628–0.638 (each ensemble). Stratification does not beat global on bridge-level split — this is a real finding, not a bug.

### Step 5 — `tft_dataprep_0503.py`

Converts the deck-filtered DataFrame into pytorch-forecasting's long-format with:
- Drop the one duplicate row.
- Replace empty-string categorical values with `"_MISSING"`.
- Drop bridges with fewer than 6 yearly records.
- Collapse static fields to most-recent value per bridge.
- Forward-fill / back-fill time-varying numerics within each bridge; remaining NaN gets the global column median.
- Bridge-level 80/10/10 train/val/test split (random_state=42 for test, 43 for val).

Expected output ends with:
```
Saved long-format DataFrame -> .../nbi_tft_long_0503.pkl  (192,243 rows, 6,194 bridges)
Saved split membership      -> .../nbi_tft_split_0503.json
```

### Step 6 — `tft_train_0503.py`

Builds `TimeSeriesDataSet` with 11 static categoricals + 9 static reals + 2 time-varying-known reals + 3 time-varying-unknown reals (target + ADT + ADTT %). All categoricals use `NaNLabelEncoder(add_nan=True)` so val/test values not in train fall into an "unknown" bucket (with the values logged at startup).

Trains a `TemporalFusionTransformer` with hidden_size=32, attention_head_size=4, dropout=0.1, MAE loss, learning_rate=0.03, batch_size=128, max_epochs=30, early-stopping on val_loss patience=8.

Expected output ends with the test-set metrics block:
```
  n test samples: 38,295
  MAE  = 0.10xx       (compare to lag-1 baseline 0.0956 — see SUMMARY_0503 §3)
  RMSE = 0.45xx
  R2   = 0.83xx
```

### Step 7 — `make_loss_plot_0503.py`

Reads `lightning_logs/version_*/metrics.csv` (the most recent training run) and produces a train-vs-val MAE-per-epoch plot, marking the best val_loss epoch with a vertical line.

---

## 4. Reading the results

All key numbers are in:

- `outputs/xgb_baseline_summary_0503.csv` — global + ensemble baselines
- `outputs/tft_results_0503.csv` — TFT one-row summary
- `outputs/tft_test_predictions_0503.csv` — per-(bridge, year) predictions
- `outputs/tft_loss_curves_0503.png` — training curves

For the honest interpretation of the TFT MAE, see `SUMMARY_0503.md` section 3 — the headline number is dominated by `deck_cond` autocorrelation, not model skill.

---

## 5. Common errors and fixes

### `ModuleNotFoundError: No module named 'pytorch_forecasting.utils'`
Long Path support not enabled — pytorch-forecasting install was partial. See section 0.3 above.

### `KeyError: '63'` (or similar) during val/test dataset build
Categorical value present in val/test but not in train. The fix is already in `tft_train_0503.py` (uses `NaNLabelEncoder(add_nan=True)` for all static categoricals). If you see this on a fresh data set, confirm `tft_train_0503.py` has the `categorical_encoders=cat_encoders` line in `build_datasets`.

### `RuntimeError: torch.cuda.is_available() == False`
GPU not detected. Reinstall torch with the matching CUDA wheel:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
```
The script intentionally refuses CPU fallback — CPU training would take ~30 hours where GPU takes ~1 hour.

### `UserWarning: X does not have valid feature names, but StandardScaler was fitted with feature names`
Cosmetic only. The training script already filters this; if you see it during evaluation, ignore. The math is correct.

### Out of memory during training
Drop `BATCH_SIZE` from 128 to 64 or 32 in `tft_train_0503.py`. Re-run.

### `IndentationError` or `unterminated string literal` after I edited a file
OneDrive sync sometimes truncates files mid-write or pads with null bytes. Quick check:
```powershell
python -c "open('tft_train_0503.py','r').read()"
```
If it errors, rewrite the file from a clean copy or pull the canonical version from this folder before re-running.

### Re-running without re-training
Train once, evaluate many times: load the checkpoint via
```python
from pytorch_forecasting import TemporalFusionTransformer
m = TemporalFusionTransformer.load_from_checkpoint(
    "outputs/tft_checkpoints_0503/tft_best_0503-v1.ckpt"
)
```
…and pass it to whatever evaluation script you write.

---

## 6. Knobs worth tweaking

In `tft_train_0503.py`, top of file:

| Knob | Default | When to change |
|------|--------:|----------------|
| `MAX_ENCODER_LENGTH` | 10 | Longer history? Set 15–20. Memory grows linearly. |
| `MAX_PREDICTION_LENGTH` | 1 | Multi-year horizon? Set 3 or 5. Persistence weakens. |
| `HIDDEN_SIZE` | 32 | Bigger model? Try 64 or 128. Adds time + memory. |
| `BATCH_SIZE` | 128 | Lower if OOM, raise to 256 if VRAM allows. |
| `MAX_EPOCHS` | 30 | Almost always early-stops well before. |
| `LEARNING_RATE` | 0.03 | If loss diverges, drop to 0.01. |

In `tft_dataprep_0503.py`:

| Knob | Default | Note |
|------|--------:|------|
| `MIN_SEQ_LEN` | 6 | Bridges below this get dropped before TFT prep. Lower if you want to include short-history bridges. |
| `TEST_FRACTION` | 0.20 | 20% test bridges. Match what `xgb_baseline_0503.py` uses for fair comparison. |
| `VAL_FRACTION_OF_TRAIN` | 0.10 | 10% of train bridges become validation. |

---

## 7. Reproducibility

Random seeds:
- `nbi_parser_0503.py` — none used.
- `tft_dataprep_0503.py` — `RANDOM_STATE=42` for test split, `43` for val split.
- `xgb_baseline_0503.py` — `RANDOM_STATE=42` (matches dataprep).
- `tft_train_0503.py` — `pl.seed_everything(42)` plus PyTorch's own seeds; full determinism is **not** enforced (`deterministic=False` in the Trainer) because it's slow and not needed for POC.

Two consecutive TFT runs may differ at the 3rd decimal place of MAE due to non-deterministic CUDA kernels. Set `deterministic=True` in the Trainer if exact reproducibility matters.
