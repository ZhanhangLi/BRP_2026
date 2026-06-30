# NBI Bridge-Deck Degradation Modeling — Project Summary

_Owner: Zhanhang. Last updated: 2026-05-03._

This document is a self-contained handoff. If you open this file on another
device with the source data and a Python toolchain, you can rebuild every
result, figure, and report by following the steps below.

---

## 1. Project goal

Build a degradation model for highway bridge decks using the FHWA National
Bridge Inventory (NBI). The deliverables to date are:

1. A benchmark XGBoost regression model that predicts NBI Item 58 (deck
   condition rating, 0–9) from ~20 non-leaking features.
2. Empirical degradation curves (mean deck rating vs. age) split on three
   candidate features: Item 107 (Deck Structure Type), Item 108C (Deck
   Protection), and Item 43A (Main Material / Design).
3. Dedicated XGBoost sub-models per stratum and a fair comparison against the
   benchmark on the same test rows, to demonstrate that splitting helps.
4. A Markdown results report and a Word progress report for DOT.

The next phase is to replace the per-stratum ensemble with a single
Temporal Fusion Transformer (TFT) trained once across the whole fleet.

---

## 2. Source data

Location on the original device:

```
C:\mcp_workspace\NBI_BE_DATA\NBI\
    NJ92.txt
    NJ93.txt
    ...
    NJ25.txt
```

These are FHWA NBI annual submittals for New Jersey, 1992 through 2025
(34 years, fixed-width ASCII). One row = one bridge observed in one year.

### File-format quirks

The record width changed over time but the core layout (columns 1–389) is
stable. The parser pads every line to 445 chars before slicing.

| Years        | Record width |
| ------------ | ------------ |
| 1992 – 2011  | 432          |
| 2012 – 2015  | 433          |
| 2016         | 434          |
| 2017 – 2025  | 445          |

Encoding: `latin-1`. Some fields contain literal `N` (not applicable),
asterisks (`*`), or trailing spaces and must be cleaned before numeric
coercion.

### Reference document

Field positions and definitions follow the FHWA *Recording and Coding Guide
for the Structure Inventory and Appraisal of the Nation's Bridges*
(Report FHWA-PD-96-001). The relevant items used by the pipeline are:

| Item   | Meaning                                | Used as            |
| ------ | -------------------------------------- | ------------------ |
| 21     | Maintenance responsibility             | feature (cat)      |
| 22     | Owner                                  | feature (cat)      |
| 26     | Functional class                       | feature (cat)      |
| 27     | Year built                             | feature → age      |
| 29     | ADT                                    | feature            |
| 32     | Approach roadway width                 | feature            |
| 34     | Skew                                   | feature            |
| 43A    | Kind of material (superstructure)      | **split feature**  |
| 43B    | Type of design (superstructure)        | feature (cat)      |
| 45     | Number of spans in main unit           | feature            |
| 46     | Number of approach spans               | feature            |
| 48     | Length of maximum span                 | feature            |
| 49     | Structure length                       | feature            |
| 51     | Bridge roadway width                   | feature            |
| 52     | Deck width out-to-out                  | feature            |
| **58** | **Deck condition rating**              | **target**         |
| 59/60/62 | Super / sub / culvert ratings        | excluded (leakage) |
| 90     | Inspection date (MMYY)                 | metadata           |
| 104    | Highway system                         | feature (cat)      |
| 106    | Year of reconstruction                 | feature → years_since_recon |
| 107    | Deck structure type                    | **split feature** + feature (cat) |
| 108A   | Wearing surface                        | feature (cat)      |
| 108B   | Membrane                               | parsed, optional   |
| 108C   | Deck protection                        | **split feature** + feature (cat) |
| 109    | Truck percentage of ADT (ADTT %)       | feature            |
| 113    | Scour critical                         | parsed, optional   |

---

## 3. Repository layout

The original working tree on the user's machine:

```
C:\mcp_workspace\
    NBI_BE_DATA\NBI\NJ??.txt        (source data)
    nbi_outputs\                    (cache + results)
        nbi_long_parsed.pkl         (pickle cache of parsed long DF)
        nbi_degradation_report.md   (results MD)
        fig_example1_item107.png
        fig_example2_item108C.png
        fig_example3_item43A.png
        results_example1_item107.csv
        results_example2_item108C.csv
        results_example3_item43A.csv
    nbi_degradation_analysis.py     (the main pipeline)

C:\Users\wisth\Desktop\Temp slides\
    nbi_degradation_analysis.py     (working copy)
    fig_example1_item107.png        (copies of the three figures)
    fig_example2_item108C.png
    fig_example3_item43A.png
    NBI_Degradation_Progress_Report.docx
    PROJECT_SUMMARY.md              (this file)
```

Two paths in `nbi_degradation_analysis.py` are hard-coded:

```python
DATA_DIR = Path(r"C:\mcp_workspace\NBI_BE_DATA\NBI")
OUT_DIR  = Path(r"C:\mcp_workspace\nbi_outputs")
```

When moving to another device, change those two lines first.

---

## 4. Environment

Python 3.10 or newer. Required packages:

```
pip install pandas numpy matplotlib xgboost scikit-learn tabulate
```

Notes on dependencies that bit us:

- We deliberately do **not** use parquet for caching, because `pyarrow` and
  `fastparquet` are not always installable. The cache is a pickle file
  (`nbi_long_parsed.pkl`).
- `tabulate` is only needed for `DataFrame.to_markdown()` in the report
  writer.
- For the Word progress report we used the Node `docx` package (docx-js).
  See section 9.

---

## 5. Pipeline details

The main script is `nbi_degradation_analysis.py`. End-to-end flow:

### 5.1 Parse

`load_all_years(DATA_DIR)` walks every `NJ??.txt` file, extracts the year
from the filename (`NJ92` → 1992, `NJ25` → 2025), pads each line to 445
chars, and slices fields by absolute column position. The result is one
long DataFrame with 283,532 rows and 35 columns (34 NBI fields plus
`file_year`). The parsed frame is cached as a pickle so reruns skip parsing.

### 5.2 Clean and engineer features

`clean_and_engineer(df)`:

- Coerces numeric columns with a tolerant `_to_num` that treats `""`,
  `"N"`, `"NN"`, `"NNN"`, `"NNNN"`, `"*"` as NaN.
- Decodes Item 58 (`deck_cond`) as integer 0–9 or NaN.
- Computes `age = file_year - year_built` (clipped to 1700–2030 for
  validity).
- Computes `years_since_recon = file_year - year_recon`, falling back to
  `age` when there has been no reconstruction.
- Casts categorical columns to pandas `category` dtype (so XGBoost can
  consume them via `enable_categorical=True`).

`filter_for_deck_model(df)` keeps rows where:

- `deck_cond` is not NaN,
- `age` ∈ [0, 200],
- `main_material` ≠ "19" (a bad code),
- `deck_struct_type` ≠ "N" (no separate deck — these are culverts).

After cleaning we have **192,792 rows covering 6,460 unique bridges**.

### 5.3 Feature set (21 inputs, no leakage, no identity, no location)

Numeric (13):

```
age, adt, adtt_pct, year_built, years_since_recon,
struct_length, max_span, spans_main, spans_approach,
deck_width, roadway_width, skew, approach_width
```

Categorical (8):

```
func_class, owner, hwy_system,
deck_struct_type, main_material, main_design,
wearing_surface, deck_protection
```

Excluded on purpose: every other condition rating (Items 59, 60, 62);
`structure_number`; any location field (county, mileposts, lat/lon).

### 5.4 Benchmark model

`XGBRegressor` with:

```python
n_estimators=600, max_depth=7, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
tree_method="hist", enable_categorical=True,
random_state=42, n_jobs=-1
```

Train/test split is 80/20, `random_state=42`. Test-set performance:

| Metric | Value |
| ------ | ----- |
| MAE    | 0.433 |
| RMSE   | 0.592 |
| R²     | 0.752 |

### 5.5 Empirical degradation plots

`plot_degradation(df, split_col, ...)` groups by integer `age` within each
stratum, plots the mean `deck_cond`, and only keeps strata with at least
200 rows total and 20 rows per age bin. Legend labels use `LABEL_MAPS` to
decode raw NBI single-character codes into human-readable names, e.g.
`1 — Concrete CIP (n=161,953)`. Three figures are produced:

- `fig_example1_item107.png` — split on Deck Structure Type.
- `fig_example2_item108C.png` — split on Deck Protection.
- `fig_example3_item43A.png` — split on Main Material / Design.

### 5.6 Dedicated sub-models per stratum

`run_example(df, bench_model, split_col, label, min_n=300)`:

- For every stratum with at least 300 rows, do a fresh 80/20 split.
- Train one dedicated XGBoost on the train split.
- Evaluate both the dedicated model and the benchmark on the *same*
  stratum test rows. This is the apples-to-apples comparison.
- Record n, MAE, RMSE, R² for each, and the percentage MAE improvement.

Per-example weighted MAE (weights = n_test):

| Split feature                     | Bench MAE | Dedicated MAE | Δ MAE  | Strata improved |
| --------------------------------- | --------- | ------------- | ------ | --------------- |
| Item 107  Deck Structure Type     | 0.408     | 0.365         | +10.5% | 9 of 9          |
| Item 108C Deck Protection         | 0.407     | 0.373         | +8.4%  | 7 of 7          |
| Item 43A  Main Material / Design  | 0.412     | 0.326         | +20.8% | 8 of 8          |

Biggest single-category gains:

- Item 108C "Cathodic Protection" — 70% MAE improvement.
- Item 43A "Aluminum / Cast Iron" — 65%.
- Item 107 "Open Grating" — 65%.

### 5.7 Reporting

`write_markdown(...)` emits `nbi_degradation_report.md` with a dataset
summary, a feature table, the benchmark metrics, three per-example tables
that include a human-readable `description` column, and the embedded PNG
figures.

---

## 6. How to reproduce on another device

1. Copy the `NBI_BE_DATA\NBI` folder over (or download a fresh NJ NBI
   from the FHWA bulk download page).
2. Edit `DATA_DIR` and `OUT_DIR` at the top of
   `nbi_degradation_analysis.py`.
3. Install dependencies:
   ```
   pip install pandas numpy matplotlib xgboost scikit-learn tabulate
   ```
4. Run:
   ```
   python nbi_degradation_analysis.py
   ```
5. First run takes a couple of minutes (parses 34 years × ~7k rows each).
   Subsequent runs reuse the pickle cache and finish in well under a
   minute.
6. Outputs land in `OUT_DIR`. Open `nbi_degradation_report.md` and the
   three PNGs.

---

## 7. Output files (current)

| File                                  | What it contains |
| ------------------------------------- | ---------------- |
| `nbi_long_parsed.pkl`                 | Cached parsed long DataFrame (283,532 rows). |
| `nbi_degradation_report.md`           | Full numeric report with embedded figures. |
| `fig_example1_item107.png`            | Mean rating vs. age, split on Item 107. |
| `fig_example2_item108C.png`           | Mean rating vs. age, split on Item 108C. |
| `fig_example3_item43A.png`            | Mean rating vs. age, split on Item 43A. |
| `results_example1_item107.csv`        | Per-stratum MAE/RMSE/R² for Example 1. |
| `results_example2_item108C.csv`       | Per-stratum MAE/RMSE/R² for Example 2. |
| `results_example3_item43A.csv`        | Per-stratum MAE/RMSE/R² for Example 3. |
| `NBI_Degradation_Progress_Report.docx`| 4-page Word progress report for DOT. |

---

## 8. Features worth further splitting

Result of stratified analysis plus engineering judgment.

Primary (strong, validated splits):

- Item 107 — Deck Structure Type.
- Item 108A — Wearing Surface Type.
- Item 108C — Deck Protection.
- Item 43A and 43B — Material and Design (superstructure).

Secondary (worth exploring):

- Item 104 — Highway System of Inventory Route.
- Item 26 — Functional Class. Urban vs. rural, arterial vs. local.
- Item 21 — Maintenance Responsibility. State DOT, county, municipal.

---

## 9. Word progress report (`build_report.js`)

The Word doc was generated with Node and docx-js. Script lives at:

```
/sessions/tender-trusting-bell/build_report.js
```

To regenerate:

```
npm install docx
node build_report.js
```

This reads the three PNGs from the workspace folder (`FIG_DIR` constant
at the top), embeds them via `ImageRun`, and writes
`NBI_Degradation_Progress_Report.docx`. Times New Roman, all-black, US
Letter, 4 pages.

The report contains six sections: Work to date, Stratified model
comparison (with results table), Features worth further splitting,
Biggest challenge, Proposed solution (TFT phases), Next steps.

---

## 10. Biggest open challenge

The dedicated approach works but does not scale. Each category needs its
own model, feature pipeline, and version control. Two-level splits
(e.g., Item 43A × Item 108C) explode the model count quickly. We need a
single model that learns stratum-specific decay patterns on its own.

---

## 11. Proposed next phase — Temporal Fusion Transformer

Plan is a single TFT trained once across all 6,460 bridges. TFT is a
good fit because it natively handles three input types in one
architecture, supports quantile output (uncertainty bounds), and exposes
attention weights for interpretability.

### Phase 1 — Bridge DNA (in progress)

Each static NBI feature gets its own embedding layer: material, design
type, road usage, ownership, scour criticality. Each bridge becomes a
fixed-length vector capturing its structural identity and exposure
environment.

### Phase 2 — Dynamic history

For every observation year, dynamic variables fuse with the static
embedding: ADT, ADTT, maintenance and reconstruction events, past
condition ratings. TFT's variable selection network learns which inputs
matter for which bridge type at which age.

### Phase 3 — Engine

TFT separates three input streams: known historical inputs (past ratings,
past ADT), known future inputs (scheduled inspections, planned
rehabilitation), and static covariates. Output is a quantile prediction.
Trained once across the fleet.

### Concrete next tasks

1. Finish Phase 1 embeddings for all 6,460 bridges.
2. Build the yearly time-series tensor per bridge: `(year, age, ADT,
   ADTT, recon_flag, past_rating)`.
3. Prototype TFT on one primary stratum, e.g. Item 43A "Prestressed
   Concrete", as proof of concept.
4. Compare unified TFT against the global XGBoost and the stratified
   XGBoost ensemble. Target test MAE below 0.33, matching or beating
   Example 3's weighted dedicated number.

Suggested toolchain for Phase 1–3: PyTorch + `pytorch-forecasting` (which
ships a TFT implementation) or `darts`. Either reads a long-format
DataFrame with `time_idx`, `group_id`, static categoricals, and
time-varying knowns/unknowns, which is exactly the shape we already have
after `clean_and_engineer`.

---

## 12. Known limitations and watch-outs

- Single state (New Jersey) — cross-state generalization is untested.
- `years_since_recon` falls back to `age` when there is no
  reconstruction; this could bias models if reconstruction is itself
  correlated with bridge type.
- Item 58 ratings of `N` are treated as missing and dropped. Some bridges
  may legitimately not have a separate deck.
- The dedicated sub-models reuse `random_state=42` per stratum, which
  means two strata that share a bridge in their populations will see it
  in different rows — fine for our comparison, but be careful if you ever
  ensemble them.
- The pickle cache is Python-version-dependent. If you change Python
  versions, delete `nbi_long_parsed.pkl` and let the parser rerun.

---

## 13. Quick contact map for files

| You want to ...                            | Edit / open ... |
| ------------------------------------------ | --------------- |
| Change features or model hyperparameters   | `nbi_degradation_analysis.py`, sections "Feature set" and `XGB_PARAMS`. |
| Add another split feature                  | Add a `LABELS_*` dict, then a `run_example(df, bench, ...)` call in `main()`. |
| Regenerate the Word report                 | Edit `build_report.js`, then `node build_report.js`. |
| Move data to a new machine                 | Update `DATA_DIR` and `OUT_DIR` at top of the Python script; install deps. |
| Move on to TFT                             | Start from the parsed long DataFrame in `nbi_long_parsed.pkl`. |

---

End of summary.
