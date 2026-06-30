# Portal Extension Plan

_Author: Zhanhang. Drafted by Claude. Date: 2026-06-19._

_Status: design proposal, not yet implemented. Sign off on the sections marked
**Decisions needed** before any code is written._

---

## 1. Context

The DOT review of the current "one-click prediction app" had two outcomes:

1. The **panel concept is a keeper.** DOT likes the one-click, integrated
   experience. Direction is to expand it into a *portal* that bundles several
   bridge-analysis functions, not a single-purpose forecaster.
2. The **predictive results themselves** (TFT MAE 0.10 being a lag-1 artefact,
   embeddings only partially meaningful) were not what DOT wanted. We are not
   abandoning the modeling work, but the slide deck focus shifts: the portal
   becomes the deliverable, the predictive layer is one component inside it.

Two concrete extensions are needed:

- **A. Statistical Data Explorer** — DOT wants pivot-style filtering and
  distribution visualization on top of the NJ NBI dataset. Example: "this
  bridge is 38 years old — show me the age distribution across the fleet,
  mark where this bridge falls, and let me filter the comparison set
  dynamically by material, design, owner, etc."
- **B. TFT Explanation v2** — current TFT interpretation popup (nearest
  neighbors + material heatmap) is too thin and aimed at one audience. DOT
  audience has both lay officers and a few ML-experienced staff; the new
  TFT view needs both an accessible overview AND a technical depth track.
  Specifically, DOT named **input structure** and **network architecture
  visualization** as missing.

The plan below proposes the design for both. All decisions in §6 are
resolved as of 2026-06-19; implementation starts at step 1 of §5.

---

## 2. Extension A — Statistical Data Explorer

### 2.1 Where it lives

A new button on the main panel, next to **Predict** and **Model
interpretation**:

```
  [ Predict ]   [ Model interpretation ]   [ Data explorer ]
```

Clicking **Data explorer** opens a Toplevel window much like the model-
interpretation popup, scrollable, with the current bridge ID and metadata
shown in the header so DOT always knows whose distribution they are looking
at.

### 2.2 Layout proposal

```
┌─ Data Explorer — Bridge {ID} ────────────────────────────────────────────┐
│                                                                          │
│  Bridge {ID}  |  age 38  |  Steel/Stringer-Multi-beam  |  built 1985     │
│                                                                          │
│ ─ FILTERS ──────────────────────────────────────────────────────────────  │
│                                                                          │
│  Material:         [ ☑ Steel  ☐ Steel cont.  ☑ Prestressed  ☐ Wood ]    │
│  Design type:      [ ☑ Stringer  ☑ Slab  ☐ Box beam  …            ]    │
│  Owner:            [ ☑ NJ DOT  ☐ County  ☐ Turnpike Authority    ]    │
│  Functional class: [ ☑ Interstate  ☑ Arterial  …                 ]    │
│  Highway system:   ( ) on NHS    ( ) not on NHS    (•) both           │
│  Age range:        [——|———————————]    18 – 65 yrs                    │
│  Year built range: [——————|———————]    1950 – 1995                    │
│                                                                          │
│  Subset:  n = 1,217 bridges  /  6,194 total                             │
│  [ Reset filters ]    [ Apply ]                                          │
│                                                                          │
│ ─ DISTRIBUTIONS ────────────────────────────────────────────────────────  │
│                                                                          │
│  ┌─ Age ─────────────────┐  ┌─ Year built ──────────┐                   │
│  │ [histogram of subset] │  │ [histogram of subset] │                   │
│  │ ↓ current bridge: 38  │  │ ↓ current bridge:1985 │                   │
│  └───────────────────────┘  └───────────────────────┘                   │
│                                                                          │
│  ┌─ Structure length ────┐  ┌─ Max span ────────────┐                   │
│  │ [histogram]           │  │ [histogram]           │                   │
│  └───────────────────────┘  └───────────────────────┘                   │
│                                                                          │
│  ... (more numeric histograms)                                          │
│                                                                          │
│  ┌─ Deck condition (latest) ──────────────────────┐                     │
│  │ [bar chart 0..9, current bar highlighted]      │                     │
│  └────────────────────────────────────────────────┘                     │
│                                                                          │
│  ┌─ Material composition of the subset ───────────┐                     │
│  │ [decoded bar chart, current value highlighted] │                     │
│  └────────────────────────────────────────────────┘                     │
│                                                                          │
│  ... (more categorical breakdowns)                                      │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### 2.3 Distributions to show (default proposal)

**Numeric (histograms with current bridge marked as a vertical line):**

- age
- year_built
- struct_length
- max_span
- deck_width
- roadway_width
- ADT (latest, log-scale x-axis)
- ADTT % (latest)
- years_since_recon
- latest deck_cond (small enough range to render as bar chart instead)

**Categorical (decoded bar charts, current bridge's bar highlighted):**

- main_material  (Item 43A)
- main_design  (Item 43B)
- deck_struct_type  (Item 107)
- owner  (Item 22)
- functional class  (Item 26)
- highway system  (Item 104)

Charts laid out in a 2-column responsive grid. Each chart is ~4x2.5 inches.

### 2.4 Filters

Pivot-style — every filter applies to *all* charts simultaneously.

- **Multi-select dropdowns** (ttk.Checkbutton list inside a popup): material,
  design, owner, functional class
- **Range sliders** (ttk.Scale pairs for min/max): age, year_built,
  struct_length
- **Radio buttons** for binary toggles: NHS / not / both

Filter changes call a single `_refilter_and_redraw()` callback that:
1. Builds a boolean mask from current filter state.
2. Recomputes `subset_df = all_df[mask]`.
3. Updates the "n = … of 6,194" counter.
4. Redraws every chart on the subset.
5. Keeps the current-bridge marker visible regardless (greyed if the bridge
   itself is filtered out, with a clear "current bridge excluded by filter"
   label).

A **Reset filters** button restores the initial state. An **Apply** button is
not strictly needed if we redraw live on every change — but live redraw can
feel laggy with 6,194 bridges × many charts. Default: live redraw with a
~150 ms debounce. The Apply button stays as a fallback.

### 2.5 Implementation outline

- New module: `stats_explorer_0619.py`
- Entry: `open_stats_explorer(parent, full_df, bridge_id, bridge_df)`
- Uses the same scrollable `Toplevel` pattern as the model-interpretation
  popup.
- Filter state held in a single dict on the window; redraw callback closes
  over it.
- Each chart is a matplotlib `Figure` embedded with `FigureCanvasTkAgg`. To
  avoid 12 separate `tight_layout` calls being slow, use `constrained_layout`
  once at figure level.
- Decoding for categoricals reuses `bridge_dna_0503.decode_categorical`.
- New button in `bridge_predictor_app_0503.py`'s `_build_ui` and a new
  `on_data_explorer` method that dispatches to the new module.

### 2.6 Risks / unknowns

- **Performance:** 6,194 bridges is small, so live redraw on filter change
  should be fine. Worst case we add the Apply button gate.
- **Filter combinations:** with 4+ multi-select filters, the subset can
  become empty. Need a clear "no bridges match these filters" state in
  every chart instead of crashing.
- **Per-bridge static value:** "owner" etc. are collapsed-to-most-recent
  in `nbi_tft_long_0503.pkl`. We should use that frame (not the un-collapsed
  long DF) so the per-bridge filter is well-defined.

---

## 3. Extension B — TFT Explanation v2

### 3.1 Where it lives

We keep the existing **Model interpretation** popup but restructure it into a
tabbed view using `ttk.Notebook` when TFT is selected. Four tabs:

1. **Overview** — plain-language explanation, accessible to officers with no
   ML background.
2. **Input structure** — what data goes in, with the *current bridge's*
   actual values shown alongside.
3. **Network architecture** — the TFT block diagram with each layer
   annotated. Technical, for the ML-fluent reviewers.
4. **Embedding interpretation** — the existing nearest-neighbors + material
   heatmap (kept from current implementation).

Switching between tabs gives DOT a continuous depth gradient: anyone can
start at tab 1, technical reviewers can drill into tabs 2–4.

### 3.2 Tab 1 — Overview (non-expert)

Plain text + a simple block diagram:

```
   ┌─────────────┐    ┌─────────────┐    ┌──────────────┐    ┌────────────┐
   │ Bridge DNA  │    │  History of │    │              │    │            │
   │ Material    │ →  │  this bridge│ →  │   TFT model  │ →  │  Forecast  │
   │ Design      │    │  (past 10y) │    │              │    │  Deck rating│
   │ Owner …     │    │             │    │              │    │            │
   └─────────────┘    └─────────────┘    └──────────────┘    └────────────┘
```

Plus 3-5 sentences explaining:

- TFT = "a neural network that takes everything we know about a bridge AND
  what's happened to it recently, and forecasts its next year's deck rating."
- Bridge DNA = the static FHWA fields that don't change year-to-year.
- The model is universal: ONE model handles all 6,194 NJ bridges (vs. needing
  one model per material as in the stratified XGBoost approach).
- Honest caveat: the model leans heavily on year-over-year persistence; the
  embedded categoricals contributed less than we hoped — flagged for the
  next iteration.

### 3.3 Tab 2 — Input structure

Shows the actual data flowing into the model. For the current bridge:

**Static categoricals (11):** a table — column name, FHWA code, decoded
name, embedding dimension.

```
  Column            FHWA code   Decoded                       Embedding dim
  main_material     5            Prestressed Concrete          6
  main_design       01           Slab                          9
  deck_struct_type  1            Concrete Cast-in-Place        6
  …
```

**Static reals (9):** a table — column name, current value, units note.

**Time-varying inputs (3 unknown reals + 2 known reals):**

A small timeline plot for this bridge:

```
   age, ADT, ADTT, deck_cond over 1992–2025 (the encoder window)
   years_since_recon over the same window
   
   ↓ a vertical dashed line marks the boundary between encoder and decoder
```

This makes it concrete: "the model saw these specific 11 categorical codes
plus these specific time series, and produced its forecast."

### 3.4 Tab 3 — Network architecture

Two stacked elements:

**3.4.1 Pre-rendered architecture diagram (PNG)**

We embed a single PNG of the TFT block diagram, sourced from the original
TFT paper (Lim et al., 2019, Figure 2) and saved as
`assets/tft_architecture_0619.png` in the project folder. Display is via
matplotlib `imshow` inside a `FigureCanvasTkAgg`, scaled to fit the popup
width.

Rationale: a programmatic diagram either oversimplifies (gating
connections, GRN internals not depicted) or becomes a cluttered
reproduction of the paper figure. The paper's diagram is the canonical
one technical reviewers already recognize. We pair it with a short
caption noting which paper block maps to which module name in our
loaded model (e.g., "static_variable_selection in the code = the static
covariate encoder VSN at top-left of the figure").

**3.4.2 Layer table**

For each major block: name (TFT terminology), parameter count, brief
purpose. Computed at runtime by walking `tft_model.named_children()` and
counting parameters per top-level block. Example:

```
  Block                          Parameters    Purpose
  input_embeddings               4,872         Categorical → vector
  prescalers                     117           Scale static reals
  static_variable_selection      9,408         Pick relevant statics
  encoder_variable_selection     6,272         Pick relevant inputs/step
  decoder_variable_selection     4,704         Pick relevant outputs/step
  lstm_encoder                   8,448         Sequence encoding
  lstm_decoder                   8,448         Sequence decoding
  multihead_attn                 8,224         Cross-time attention
  static_enrichment              4,160         Mix in static context
  post_attn_gate_norm            2,144         Gated residual
  pos_wise_ff                    8,256         Positional FFN
  output_layer                   33            Final projection
  ─────────────────────────────────────────────
  Total                          ~65,000
```

Reviewers who want more can cross-reference the
[TFT paper](https://arxiv.org/abs/1912.09363) — we'll add a footnote.

### 3.5 Tab 4 — Embedding interpretation (kept)

The existing nearest-neighbors text list + main_material heatmap from the
current popup, moved into a tab.

### 3.6 Implementation outline

- New module: `tft_explainer_0619.py` containing:
  - `_render_overview(parent, training_ds, bridge_df)`
  - `_render_input_structure(parent, training_ds, bridge_df, full_df, min_year)`
  - `_render_architecture(parent, tft_model)`
  - `_render_embeddings(...)` — refactored from current
    `model_interpretation_0503.py`
- `open_tft_interpretation()` in `model_interpretation_0503.py` is replaced
  by a thin wrapper that builds the Notebook and delegates each tab to the
  new module.
- Reuse `bridge_dna_0503.LABEL_MAPS` for the decoded-name column in tab 2.
- Block-diagram drawing in tab 3 uses matplotlib only — no graphviz
  dependency for this path (`graphviz` stays optional, only needed for the
  XGBoost "actual tree #0" view).

### 3.7 "Clustering exception" button (bottom of TFT popup)

A persistent button at the bottom of the TFT interpretation popup,
outside the Notebook (so it's visible regardless of which tab is
active), labelled **"Clustering exception"**.

Clicking it opens a small sub-popup with the honest write-up:

- Why the embeddings only partially clustered (lag-1 deck_cond dominated
  training; the gradient never strongly pushed most categoricals into
  clean clusters).
- Which categoricals *did* cluster meaningfully — `deck_struct_type`
  (concrete decks group together) and `scour_critical` (non-waterway
  groups with dry-land foundations).
- Which categoricals didn't — `main_material` (Steel-continuous treated
  as similar to Concrete-continuous), `maint_resp`, etc.
- What we'd change in the next phase to fix this (per Page 3 of the
  slide deck: assigning specific feature groups to specific attention
  heads, instead of letting attention spread thin across all inputs).

The button lets DOT users opt into the caveat rather than meeting it on
the front page of the popup.

### 3.8 Risks / unknowns

- **Architecture diagram fidelity:** drawing the full TFT block diagram
  programmatically is finicky. A simplified version that captures the
  *flow* (statics + history → attention → forecast) is more useful than a
  cluttered exact reproduction. Plan: simplified flow with named blocks,
  not every gating connection.
- **Layer parameter counts:** parameter counting via `named_children()`
  works fine; we already saw this in `inspect_tft_0503.py`.
- **Time on the implementation:** Tab 3 is the most work. Tab 1 is fastest.
  Tab 2 is medium. Tab 4 is mostly already done.

---

## 4. Extension C — Confidence intervals on the predicted line

Added 2026-06-19 after a follow-up DOT review request.

### 4.1 What's being added

The main prediction chart already shows three series: historical, fitted,
predicted. DOT wants the predicted line to come with three nested
**fan-chart bands** at 50%, 75%, and 90% confidence, growing wider with
forecast horizon. The bands surround the predicted point estimate; the
fitted and historical lines stay unchanged.

### 4.2 Method — conformal prediction with per-horizon, asymmetric residuals

Confirmed approach:

- **Conformal (residual-based).** No retraining. Calibrate on the validation
  set: for each (bridge, horizon) pair, compute the signed residual
  `e = y_true − y_pred`. Take empirical quantiles of `e` directly.
- **Per-horizon.** Quantiles are computed separately at horizon h = 1, 2, 3,
  4, 5. This is the only honest way to handle the TFT case where errors
  compound through the autoregressive feedback loop. XGBoost, where each
  step is independent, gets per-horizon quantiles too for consistency.
- **Asymmetric.** Use empirical quantiles of the *signed* residual
  distribution directly. Three CI levels translate to six quantile cuts:
  - 90% band → `[ŷ + Q(e, 0.05), ŷ + Q(e, 0.95)]`
  - 75% band → `[ŷ + Q(e, 0.125), ŷ + Q(e, 0.875)]`
  - 50% band → `[ŷ + Q(e, 0.25), ŷ + Q(e, 0.75)]`
  No Gaussian assumption; no forced symmetry. Bridges' tendency to drift
  downward more than upward is preserved automatically.
- **Visual: fan chart.** Three nested `fill_between` regions around the
  predicted point line, all in the same red as the predicted line:
  - 90% band: alpha 0.15 (palest, outermost)
  - 75% band: alpha 0.30 (medium)
  - 50% band: alpha 0.50 (deepest, innermost)
  - Predicted line: solid on top

### 4.3 Models in scope

CIs are produced for each model variant currently selectable in the panel:

1. **TFT** — autoregressive, residuals computed by running the loaded TFT
   on each val bridge for h = 1..max_horizon and collecting signed errors.
2. **Global XGBoost** — feature-extrapolation, residuals per horizon by
   bumping age / years_since_recon, holding ADT and ADTT% constant.
3. **Dedicated XGBoost (Item 43A)** — same logic per stratum model. Each
   stratum's residual distribution is computed separately; the lookup at
   predict time picks the right stratum's quantiles. Strata without
   dedicated models (rare materials) fall back to the global quantiles.

### 4.4 Calibration artefact

A new file `outputs/conformal_quantiles_0619.json` is produced once and
reused by the app. Structure:

```json
{
  "TFT": {
    "1": {"q05": -0.18, "q125": -0.11, "q25": -0.06,
          "q75":  0.04, "q875": 0.08, "q95":  0.13},
    "2": {...},
    "3": {...},
    "4": {...},
    "5": {...}
  },
  "Global XGBoost": { "1": {...}, "2": {...}, ... },
  "Dedicated XGBoost (Item 43A)": {
    "default": { "1": {...}, ... },          # global fallback
    "by_stratum": {
      "3": { "1": {...}, ... },
      "5": { "1": {...}, ... },
      ...
    }
  }
}
```

This is computed once (offline) by a new script and loaded by the app at
startup. Adding a new model later means appending a new top-level key
without touching app code.

### 4.5 Calibration script — `compute_conformal_quantiles_0619.py`

- Loads `nbi_tft_long_0503.pkl` and the trained TFT checkpoint + XGBoost
  model files.
- For each val bridge, generates 1..5-step-ahead forecasts and collects the
  signed residuals against the bridge's actual deck_cond at those years
  (where available).
- For each model and each horizon, computes the six required quantiles.
- Writes the JSON above.
- Wall-clock estimate: TFT loop is the bottleneck (~500 val bridges × 5
  steps × ~0.1s/step ≈ 4 minutes on the RTX 4070). XGBoost loops are
  near-instant.

### 4.6 App-side rendering changes

In `bridge_predictor_app_0503.py`:

- `load_backend()` additionally loads `conformal_quantiles_0619.json` into
  `self.ci_quantiles`.
- When the predict callback runs, after computing the point-estimate
  `predicted` DataFrame for the selected model, build a per-horizon
  `band_df` with columns `(file_year, q05, q125, q25, y_pred, q75, q875,
  q95)`.
- `_render_results` adds three `ax.fill_between` calls between the
  predicted line and the quantile bounds:
  ```python
  ax.fill_between(band_df["file_year"],
                  band_df["q05"], band_df["q95"],
                  color="C3", alpha=0.15, label="90% CI")
  ax.fill_between(band_df["file_year"],
                  band_df["q125"], band_df["q875"],
                  color="C3", alpha=0.30, label="75% CI")
  ax.fill_between(band_df["file_year"],
                  band_df["q25"], band_df["q75"],
                  color="C3", alpha=0.50, label="50% CI")
  ax.plot(band_df["file_year"], band_df["y_pred"], "o--",
          color="C3", lw=1.8, label="predicted")
  ```
- Legend collapses sensibly; the existing historical/fitted/predicted
  legend gets three new CI entries.

### 4.7 Edge cases

- **Bridges with too few past observations to compute multi-step
  validation residuals at horizon h:** simply drop those (bridge, h)
  pairs from the calibration. The remaining sample size per horizon is
  still ~hundreds — enough for stable empirical quantiles at the 5–95%
  range.
- **Dedicated XGBoost strata with fewer than ~30 val bridges:** fall back
  to the global-XGBoost quantiles for that stratum to avoid a noisy
  empirical distribution. Threshold and fallback logic live inside the
  calibration script and are documented in the JSON.
- **Clipping to 0..9:** deck condition is integer-bounded 0..9. The fan
  bands may extend slightly outside that range at long horizons — clip
  for display so the chart doesn't show a 95th-percentile prediction of
  10.3.

### 4.8 Risks / unknowns

- Calibration quality depends on having a usable val set per horizon and
  per model. The current 80/10/10 split gives 496 val bridges; per
  horizon that's 400+ usable pairs after dropping short-history bridges.
  Plenty for stable quantiles.
- The fan chart for the TFT may look surprisingly narrow given the
  persistence finding from Task 7 — the model is *consistently close to
  last year's value*, so its residuals are small, so the CI is narrow.
  That's not a bug; it's the honest output of the calibration. Worth
  having a one-line caveat on the chart label for transparency.

---

## 5. Implementation order and effort estimate

Rough order, smallest-risk-first:

| Step | What | Effort |
|------|------|--------|
| 1 | Add the **Data explorer** button + scrollable popup skeleton (no charts yet) | Small |
| 2 | Implement filter widgets + state + debounced refilter callback | Medium |
| 3 | Implement numeric histograms (all 10 charts) | Small |
| 4 | Implement categorical bar charts with decoded labels (6 charts) | Small |
| 5 | Hook the current-bridge marker into every chart, with the "excluded by filter" state | Small |
| 6 | Write `compute_conformal_quantiles_0619.py` — generates per-model, per-horizon, asymmetric quantile JSON | Medium |
| 7 | Run the calibration script once on Windows (TFT loop ~4 min on RTX 4070) → produces `outputs/conformal_quantiles_0619.json` | Small (compute) |
| 8 | App-side: load quantile JSON in `load_backend`; render the three fan-chart bands around the predicted line | Small |
| 9 | Visual tuning + legend collapse + clip-to-[0, 9] for display | Small |
| 10 | Source the TFT-paper architecture PNG and drop it into `assets/tft_architecture_0619.png` | Small |
| 11 | Refactor `open_tft_interpretation` into a Notebook with the existing content as one tab | Small |
| 12 | Tab 1 — Overview (text + simple block diagram) | Small |
| 13 | Tab 2 — Input structure (categorical + real tables, time-series plot) | Medium |
| 14 | Tab 3 — Architecture (PNG embed + layer parameter table) | Small |
| 15 | Add **Clustering exception** bottom button on the TFT popup + its sub-popup | Small |
| 16 | Cross-cutting: smoke test in sandbox where possible, hand off to Windows | Small |

Total: ~one focused session for the data explorer + CI work (steps 1–9),
plus a second pass for the TFT explainer (steps 10–15). The CI calibration
script is one-time; the TFT explainer (steps 10–15) is the more
design-sensitive half; the data explorer is the most mechanical.

---

## 6. Decisions — RESOLVED 2026-06-19

All decisions below are now closed. Implementation can start at step 1 of §5.

**A. Statistical Data Explorer**

1. Numeric distributions to show: **all 10** listed in §2.3 (default).
2. Categorical bar charts: **all 6** listed in §2.3 (default).
3. Filter set: **all** filters in §2.4 retained — material, design, owner,
   functional class, highway system, age range, year-built range
   (default + explicit confirmation).
4. Live redraw on filter change with ~150 ms debounce + Apply button as
   fallback (default).
5. Scope: **deck-model frame** — 192,792 rows / 6,460 bridges (default).
   The 90,740-row gap from the full parsed frame is structural, not
   missing data: those rows are culverts (rated under Item 62, not Item
   58) plus a handful of anomalies. Including them in "age vs deck
   condition" comparisons would mix incomparable structure types.

**B. TFT Explainer v2**

6. Four tabs: Overview / Input structure / Architecture / Embeddings —
   no merges, no splits (default).
7. Architecture diagram in Tab 3: **pre-rendered PNG** from the TFT paper,
   embedded with a short caption noting which paper figure and which of
   our model's modules each block maps to. Simpler and cleaner than a
   programmatic redraw; generic enough that it doesn't pretend to depict
   the exact parameter counts.
8. "Why embeddings only partially clustered" explanation: **yes**, but
   *not* inline at the bottom of the Overview tab. Instead, surfaced as
   a dedicated bottom button on the TFT-interpretation popup, labelled
   **"Clustering exception"**. Clicking it opens a sub-popup with the
   honest write-up of the Task 7 finding (lag-1 persistence dominated
   training, the gradient never strongly pushed most categoricals into
   clean clusters, deck_struct_type and scour_critical are the
   exceptions, etc.). This lets DOT users opt in to the caveat
   technically rather than meeting it head-on.

**C. Cross-cutting**

9. New files use `_0619` suffix (default — today's date per the
   filename rule).
10. Refactor `model_interpretation_0503.py` in place. The TFT path
    becomes a thin wrapper that builds the Notebook and delegates to the
    new `tft_explainer_0619.py` module; the XGBoost path is unchanged.
    No parallel `model_interpretation_0619.py` file.

**Confidence intervals (resolved 2026-06-19):**

11. CI approach: conformal prediction (no retraining). **Confirmed.**
12. Per-horizon residual quantiles (not √h compounding). **Confirmed.**
13. Asymmetric quantiles from signed residuals (not symmetric ±q).
    **Confirmed.**
14. Fan-chart visual (nested alpha bands, not traffic-light colors).
    **Confirmed.**

See §4 above for the full method.

---

## 7. Out of scope for this round

The following are NOT in this plan, but DOT may bring them up — flagging so
we have language ready:

- Probabilistic / uncertainty bounds in the panel (still belongs to the
  future-work roadmap, Page 3 of the slide deck).
- Cross-state generalization beyond NJ.
- Live re-prediction with user-edited categorical or numeric inputs ("what
  if the bridge were instead Steel?"). Possibly interesting later, but adds
  significant complexity and was not asked for.
- Bridge Element (BE) XML data integration — separate body of work.

---

End of plan. All decisions resolved 2026-06-19. Ready to start at step 1.
