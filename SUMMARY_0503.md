# NBI Bridge-Deck Degradation — TFT POC Summary

_Owner: Zhanhang. Date: 2026-05-03. Status: POC complete; honest interpretation below._

---

## 1. What was built

A universal Temporal Fusion Transformer for NJ bridge deck condition prediction
trained once across the entire fleet (no manual stratification), built on top
of the existing XGBoost benchmark documented in `PROJECT_SUMMARY_0503.md`.

Pipeline, end to end:

| Step | Script | What it does |
|------|--------|--------------|
| Env check | `verify_env_0503.py` | Hard-asserts torch/CUDA/pytorch-forecasting are healthy |
| Parse + clean | `nbi_parser_0503.py` | Reads NJ92.txt … NJ25.txt, cleans, applies deck-model filter → 192,792 rows / 6,460 bridges |
| Audit | `nbi_data_audit_0503.py` | Per-category counts, sequence length, duplicates, NaN coverage |
| Reference baselines | `xgb_baseline_0503.py` | Global XGBoost + per-stratum dedicated ensembles, all on bridge-level split |
| TFT data prep | `tft_dataprep_0503.py` | Long-format DataFrame, "_MISSING" categorical handling, most-recent static collapse, 80/10/10 split |
| TFT train + eval | `tft_train_0503.py` | Train universal TFT on RTX 4070, evaluate on test set |
| Loss curves | `make_loss_plot_0503.py` | Train/val MAE per epoch from Lightning's CSV log |

---

## 2. Headline numbers (test set, bridge-level split, 38,370 rows / 1,239 bridges)

| Model | MAE | RMSE | R² | Notes |
|-------|----:|-----:|---:|-------|
| Global XGBoost (no past `deck_cond`) | 0.628 | 0.852 | 0.494 | Reference baseline |
| Dedicated XGBoost ensemble — Item 43A | 0.638 | 0.863 | 0.481 | Stratification did NOT beat global |
| Dedicated XGBoost ensemble — Item 107 | 0.636 | 0.861 | 0.480 | Stratification did NOT beat global |
| Dedicated XGBoost ensemble — Item 108C | 0.628 | 0.857 | 0.488 | Tied global |
| **Universal TFT (with past `deck_cond` in encoder)** | **0.101** | **0.453** | **0.837** | See section 3 — these numbers are misleading |
| Naive "predict last year" baseline | 0.096 | — | — | Trivial rule on the same test rows |

Training wall-clock: 64 minutes on RTX 4070 (18 epochs, early-stopped by val_loss patience=8). Best val MAE at epoch 9.

---

## 3. The honest finding — TFT is essentially a lag-1 predictor

The MAE 0.10 looks excellent, but it isn't model skill. It's `deck_cond`'s extreme year-over-year persistence.

Empirical evidence from the test set:

| Metric | Value |
|---|---|
| Fraction of rows where `deck_cond` did NOT change year-over-year | **93.3%** |
| Fraction with |change| ≤ 1 | 98.6% |
| Mean |change| | 0.096 |
| **Naive "predict last year" MAE** | **0.0956** |
| **TFT MAE** | **0.1009** |
| Δ (TFT − naive) | **+0.0052** (TFT is slightly worse than the trivial rule) |

Said plainly: the TFT learned the persistence rule and added a small amount of error from its extra complexity. The static categorical "Bridge DNA" embeddings, the attention mechanism, the dynamic features — none of them are doing meaningful work beyond what `deck_cond[t-1]` already encodes.

This also means the apparent "TFT 6× better than XGBoost" comparison is invalid:
- XGBoost was solving "predict `deck_cond` from features alone" (no past target) → MAE 0.628
- TFT was solving "predict `deck_cond[t+1]` given the past 10 years of `deck_cond` plus features" → MAE 0.10

These are different tasks. TFT's task is much easier because the target is highly autocorrelated.

---

## 4. What this means

**The architecture isn't broken** — TFT trained and converged cleanly, val and train losses tracked together with no overfitting (see `outputs/tft_loss_curves_0503.png`). What we haven't shown is whether the architecture provides any value beyond the trivial baseline.

**The framing for DOT needs to change.** "MAE 0.10" cannot be sold as model skill once you describe the task. The honest pitch would be one of:

1. **One-step forecasting with persistence as the main signal.** Useful operationally (DOT does want to know "what will this bridge be next year"), but a one-line rule beats the model. There's no architectural value-add to claim.
2. **Some other framing where persistence isn't dominant.** That requires reformulating the prediction task — see section 5.

**The Bridge DNA / interpretability story is untested.** We didn't extract VSN feature importance or embedding heatmaps (Task #8). They're worth running on the current model anyway — even if persistence dominates the prediction, the embeddings may still cluster materials sensibly, which is its own DOT-friendly artefact. Deferred until the prediction task is reframed.

**Stratification-vs-universal is a mostly-resolved question.** The XGBoost ensembles tied or lost to global XGBoost on bridge-level evaluation. That alone is a defensible finding for DOT: "we audited the stratification claim; under fair (bridge-level) evaluation, separate per-stratum models do not outperform a single global model on new bridges."

---

## 5. Three reformulations to test next (deferred — your call)

These are options, not commitments. Each tests a different hypothesis about whether the TFT architecture has value.

| Option | What it tests | Effort |
|---|---|---|
| **A. Ablation: TFT without past `deck_cond`** | Does Bridge DNA + dynamic features alone beat global XGBoost? Should land between XGBoost (0.63) and the lag-1 baseline (0.10). | One config change + retrain (~60 min) |
| **B. Predict the change Δ`deck_cond`** | Forces the model to learn the 6.7% of rows where the rating actually changes. Strips out the persistence signal. | Target redefinition + retrain |
| **C. Predict longer horizon (5 yrs out)** | Persistence weakens with horizon; model has to learn aging dynamics. Closer to DOT capital-planning use case. | Config change + retrain |

Recommendation when you come back to this: **run A first.** It directly answers "is the embedding architecture providing value, or is it lag-1 in disguise?"

---

## 6. Files of record

Code (all under `BRP/`):

- `verify_env_0503.py`
- `nbi_parser_0503.py`
- `nbi_data_audit_0503.py`
- `xgb_baseline_0503.py`
- `tft_dataprep_0503.py`
- `tft_train_0503.py`
- `make_loss_plot_0503.py`

Documentation (all under `BRP/`):

- `PROJECT_SUMMARY_0503.md` — original project context (XGBoost phase, written before TFT phase started)
- `TFT_PROJECT_PLAN_0503.md` — the TFT phase plan
- `AUDIT_FINDINGS_0503.md` — data-audit decisions
- `SUMMARY_0503.md` — this file
- `RUNBOOK_0503.md` — step-by-step instructions for re-running

Outputs (under `BRP/outputs/`):

- `nbi_long_parsed_0503.pkl` — full parsed long DF (283,532 rows)
- `nbi_deck_filtered_0503.pkl` — deck-modeling subset (192,792 rows)
- `nbi_tft_long_0503.pkl` — TFT-ready long format (192,243 rows)
- `nbi_tft_split_0503.json` — train/val/test bridge memberships
- `audit_0503/` — per-category counts, sequence lengths, NaN coverage
- `xgb_baseline_summary_0503.csv` and `xgb_baseline_detail_0503.csv`
- `tft_checkpoints_0503/tft_best_0503*.ckpt` — trained TFT weights
- `tft_test_predictions_0503.csv` — per-(bridge, year) predictions
- `tft_results_0503.csv` — single-row TFT summary metrics
- `tft_loss_curves_0503.png` — train/val loss per epoch

Lightning logs: `BRP/lightning_logs/version_*/metrics.csv` (raw per-step metrics).

---

## 7. What's still pending

- **Task #8** — Variable Selection Network feature importance + main_material embedding heatmap. Worth running on the current checkpoint regardless of next direction.
- **Task #9** — Final results write-up for DOT. Deferred until a reformulation produces a non-trivial number.

These were left as `pending` rather than rushed through — completing them on the current checkpoint would only add evidence for "the model leaned on lag-1," not new insight.
