# TFT Phase — Project Plan

_Owner: Zhanhang. Drafted: 2026-05-03. Scope revised: 2026-05-03 (universal-model)._

This plan converts the next-phase proposal in `PROJECT_SUMMARY_0503.md` (Section 11)
into concrete, executable steps, informed by the Gemini conversation about
Transformer interpretability for DOT presentation.

---

## 1. Goal

Build a **proof-of-concept Temporal Fusion Transformer trained once across
the entire NJ NBI fleet** (all 6,460 bridges, no stratum filter). The aim is
to demonstrate three things, in priority order:

1. **Availability** — the pipeline runs end-to-end on the full fleet without
   manual stratification, and produces a single trained model that DOT could
   in principle deploy.
2. **Acceptable accuracy** — TFT performance is in the same ballpark as the
   existing global XGBoost (≈ 0.43 MAE). Matching or beating the dedicated
   stratum ensemble (≈ 0.34 MAE) is a *stretch goal*, not a gate.
3. **Interpretability** — Variable Selection Network outputs and learned
   categorical embeddings demonstrate that the model identifies "bridge DNA"
   on its own. This is the artefact that justifies the DOT pitch.

**This is explicitly not a competition with the dedicated XGBoost ensemble.**
The dedicated-XGBoost approach already works well on per-stratum performance.
The POC's job is to show DOT a credible, interpretable alternative to
maintaining N stratum-specific models — the operational simplification is the
selling point, not raw accuracy.

---

## 2. Decisions locked in

| Decision      | Choice                                | Reason |
| ------------- | ------------------------------------- | ------ |
| Framing       | **Proof-of-concept**, not a benchmark race | Priorities are availability, acceptable accuracy, and interpretability — in that order. Performance need not exceed the dedicated XGBoost ensemble. |
| Scope         | **All bridges, one model**            | The whole point of TFT is to retire the per-stratum model factory. Training on the full fleet is the only way to test that hypothesis. |
| Output        | **Point estimate** of next-year `deck_cond` | Validates the architecture before adding probabilistic complexity. Quantile output is a follow-up if the POC survives. |
| Library       | `pytorch-forecasting`                 | Ships TFT with Variable Selection Networks, static/dynamic separation, and interpretability hooks out of the box. |
| Data pipeline | Rebuild parser + cleaner here         | Existing script not in this workspace. Summary documents the parsing logic in detail; rebuild from spec to keep a clean foundation. |
| Reference baselines | Global XGBoost + dedicated ensemble | Run both for context, not as a hurdle to clear. The numbers anchor the discussion of TFT's accuracy/interpretability tradeoff. |

---

## 3. Execution environment

The pipeline runs across two machines with different roles:

| Machine | Role | Notes |
| ------- | ---- | ----- |
| Claude's Linux sandbox (Ubuntu 22, no GPU) | Parser dev, smoke tests, syntax checks on small data slices | Has read/write access to `BRP\` via mount. Used to iterate fast without polluting the Windows env. |
| User's Windows machine | Full XGBoost baseline runs and **all TFT training** | RTX 4070, 12 GB VRAM. Driver 591.74 (supports CUDA 13.1). CUDA toolkit 12.5 installed via nvcc. PyTorch CUDA 12.4 wheels are the right target. |

**Install commands for the Windows machine** (run once, in the project's Python env):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install pytorch-forecasting pytorch-lightning
pip install pandas numpy scikit-learn xgboost matplotlib tabulate
```

**Hard rule per the no-silent-error policy:** every training script asserts `torch.cuda.is_available()` and prints the device name before starting. If CUDA is unexpectedly missing on the Windows machine, the script raises immediately rather than falling back to CPU silently — CPU training of TFT on this dataset would take hours where GPU takes minutes, and a silent fallback would waste a day.

---

## 4. Pipeline (mirrors the task list)

1. **Environment** — Install commands above. Verify with a one-line script that prints `torch.cuda.is_available()` and the device name. Sandbox-side: install CPU-only torch for parser smoke tests.
2. **Parse + clean** — Walk `NJ92.txt` … `NJ25.txt`, fixed-width slice, tolerant numeric coercion, compute `age` and `years_since_recon`, cast categoricals. Cache as `nbi_long_parsed_0503.pkl`. Apply `filter_for_deck_model` → 192,792 rows / 6,460 bridges.
3. **Fleet data audit** — No stratum filter. Instead: report row counts per category for every embedding variable (Items 43A, 43B, 107, 108A, 108C, 26, 21, 22, 104), per-bridge sequence-length distribution, and `deck_cond` distribution. This is the data the universal model has to learn over — surface anything that looks anomalous before training.
4. **XGBoost baselines (fleet-level)** — Reproduce the existing global XGBoost benchmark on a bridge-level 80/20 split (MAE expected ≈ 0.43). Then re-train the dedicated stratum-specific XGBoosts (one per category in Items 43A, 107, 108C) and compute the **fleet-weighted MAE of the ensemble** by evaluating each dedicated model on its stratum's test rows and averaging by stratum size. This single number is the bar the universal TFT has to clear.
5. **Long-format reshape** — Build a DataFrame with `time_idx`, `group_id` (= `structure_number`), static categoricals (the embedded "Bridge DNA": Items 43A, 43B, 107, 108A, 108C, 26, 21, 22, 104, plus owner / hwy_system), static reals (year_built, struct_length, max_span, deck_width, etc.), time-varying knowns (`age`, `file_year`), and time-varying unknowns (`adt`, `adtt_pct`, `deck_cond`). Decide field-by-field whether each variable actually changes year-over-year.
6. **TFT model** — `TimeSeriesDataSet` + `TemporalFusionTransformer`. Hidden size 32–64 (larger than the stratum POC because we're learning across the whole fleet). Per-category embedding sizes auto-set by pytorch-forecasting (`embedding_sizes='auto'`). Encoder length 5–10 years, prediction length 1 year. Loss = MAE.
7. **Train + evaluate (fleet-level)** — 80/20 **bridge-level** split (split on `structure_number`, not on rows). Compute fleet-level MAE, RMSE, R² on held-out bridges. Then compute **per-stratum MAE** for the same TFT predictions, broken out by Item 43A, 107, 108C — to detect whether the universal model is silently collapsing on rare strata.
8. **Interpretability** — Use TFT's `interpret_output()` to extract per-prediction VSN weights and overall feature importances. Produce: (a) feature-importance bar chart, (b) embedding-similarity heatmap for at least one categorical (e.g., main_material), (c) one or two example per-bridge attention plots. The embedding similarity is the visualisation that proves to DOT the model "discovered" stratum structure.
9. **Summary** — Write `tft_results_0503.md` with: the fleet-level 3-way comparison (global XGB / ensemble / TFT), the per-stratum TFT-vs-dedicated breakdown, the interpretability artefacts, and an honest verdict — does the universal model match the ensemble across the board, or does it regress on specific strata?

---

## 5. Concerns to revisit, not blockers

These are flagged so we can react fast if they bite during execution.

- **Tail performance on rare strata.** The dedicated XGBoost ensemble extracted big wins on small categories (Item 108C "Cathodic Protection" 70%, Item 43A "Aluminum/Cast Iron" 65%, Item 107 "Open Grating" 65%). A single universal model has every reason to learn the dominant strata well and the rare ones poorly. We report per-stratum MAE for context, but for the POC this is informational — not a gating criterion. The honest pitch to DOT is: "one universal model with known tail weaknesses, vs. N maintained sub-models. Here's the tradeoff."
- **Class imbalance in the embedding signal.** Some categorical values appear in only a handful of bridges. The corresponding embedding rows will be poorly trained. Worth checking embedding norms after training — values that were rare may end up near the random init, which is fine but worth flagging.
- **Short sequences.** NBI is annual, so each bridge has ≤ 34 timesteps. TFT was designed for higher-frequency data. If the temporal block contributes very little, the win will come from the static embeddings ("Bridge DNA"), and we should be honest about that in the report.
- **Embedding causality.** The Variable Selection Network gives importance *weights*, not causal explanations. The DOT presentation needs to be careful with language: "the model leaned 45% on ADT" is true; "ADT caused the predicted drop" requires more.
- **Bridge-level split, not row-level.** The existing XGBoost pipeline splits on rows with `random_state=42`, which means the same bridge can appear in train and test. For TFT we MUST split on `structure_number` to avoid leakage — and to make the comparison fair, we re-run the XGBoost baselines on the *same* bridge-level split, not quote the published row-level numbers.
- **GPU is on Windows, not in the sandbox.** All TFT training runs on the Windows machine (RTX 4070). The sandbox is for parser dev and small-data smoke tests only. Scripts must be Windows-runnable (use `pathlib.Path` for paths, no Linux-only deps).
- **VRAM headroom.** 6,460 bridges × ~25 mean steps × per-step feature dim ≈ small dataset. 12 GB should be plenty even at hidden_size 64. Batch size 64–128 should fit comfortably; if it doesn't, the architecture is mis-configured.

---

## 6. Success criteria (POC framing)

**Updated 2026-05-03 after Task #4 results.** XGBoost baselines on bridge-level split came in at ~0.63 MAE across the board, materially higher than the ~0.43 quoted in `PROJECT_SUMMARY_0503.md`. Reason: the original numbers were on a row-level split where the same bridge appeared in both train and test. Bridge-level (which TFT must use, and which is what DOT actually cares about for new-bridge generalization) is the honest comparison. See `xgb_baseline_summary_0503.csv` for the new numbers.

A second, more important finding: **stratification doesn't help under bridge-level split.** Dedicated ensembles for Items 43A, 107, 108C all came in at MAE 0.628–0.638, statistically tied with the global XGBoost (0.628). The dedicated approach's 8–21% improvement claimed in the project summary was a row-level-split artefact. This actually strengthens the case for a universal TFT — there's no per-stratum benefit to give up.

In priority order:

1. **Availability — the pipeline works.** Parser, reshape, training, and evaluation run end-to-end on the full fleet without manual stratification. Single trained TFT and reproducible script saved.
2. **Acceptable accuracy.** TFT fleet MAE within ~10% of the global XGBoost on bridge-level split (target: ≤ ~0.69, given baseline 0.628). If TFT comes in materially worse than the global XGBoost, the architecture is misconfigured and we debug.
3. **Interpretability artefacts exist and are coherent.**
   - Feature-importance bar chart from VSN is sensible (e.g., recent `deck_cond`, `age`, and ADT dominate).
   - Embedding-similarity heatmap for `main_material` groups physically similar materials together — this is the artefact that proves to DOT the model "discovers" stratum structure on its own.
   - At least one example per-bridge attention plot.

**Stretch goal (not required):** TFT fleet MAE meaningfully beats global XGBoost (≤ ~0.60). Given the ensemble can't, beating it would be a real win for the universal-model story.

**What would constitute failure for the POC:**
- Pipeline doesn't run end-to-end (criterion #1 fails).
- TFT MAE materially worse than global XGBoost (~0.628) — indicates the architecture is broken, not just suboptimal.
- Embeddings and VSN outputs are incoherent or unreadable — the interpretability pitch falls apart.

---

## 7. Out of scope this phase

- Probabilistic / quantile output (follow-up if point-estimate TFT works).
- Bridge Element XML data (the BE folder). Useful future input but adds parsing complexity.
- Cross-state generalization (we have NJ only).
- Word / PowerPoint deliverable for DOT — produced after TFT results are in.
