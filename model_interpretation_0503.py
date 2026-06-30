"""
model_interpretation_0503.py

Popup windows for the "Model interpretation" button in
bridge_predictor_app_0503.py.

Two paths:
  - XGBoost (Global / Dedicated): top-5 feature importance, curated 5-node
    decision summary, SHAP waterfall for this bridge's prediction, plus a
    "Show actual tree #0" button that opens a second window with
    xgboost.plot_tree.
  - TFT: per-categorical text list of nearest neighbors in the learned
    embedding space (all 11 static categoricals) + a heatmap of pairwise
    embedding distances for main_material.

Dependencies (must be installed on the Windows env):
  - shap         (pip install shap)
  - graphviz     (optional, for xgboost.plot_tree rendering)
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import bridge_dna_0503 as dna


# ---------------------------------------------------------------------------
# Feature lists (must match xgb_baseline_0503.py / tft_train_0503.py)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age", "adt", "adtt_pct", "year_built", "years_since_recon",
    "struct_length", "max_span", "spans_main", "spans_approach",
    "deck_width", "roadway_width", "skew", "approach_width",
]
CATEGORICAL_FEATURES = [
    "func_class", "owner", "hwy_system",
    "deck_struct_type", "main_material", "main_design",
    "wearing_surface", "deck_protection",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TFT_STATIC_CATEGORICALS = [
    "main_material", "main_design", "deck_struct_type",
    "func_class", "maint_resp", "owner", "hwy_system",
    "scour_critical", "wearing_surface", "membrane", "deck_protection",
]


# ===========================================================================
# Common: scrollable Toplevel helper
# ===========================================================================
def _make_scrollable_toplevel(parent, title: str, size: str = "1000x780"):
    """Return (toplevel, inner_frame) where inner_frame is scrollable."""
    win = tk.Toplevel(parent)
    win.title(title)
    win.geometry(size)

    outer = ttk.Frame(win)
    outer.pack(fill="both", expand=True, padx=8, pady=8)

    canvas = tk.Canvas(outer, highlightthickness=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    inner = ttk.Frame(canvas)
    win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _on_canvas_resize(event):
        canvas.itemconfig(win_id, width=event.width)
    canvas.bind("<Configure>", _on_canvas_resize)

    def _on_frame_resize(_event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    inner.bind("<Configure>", _on_frame_resize)

    def _wheel(event):
        delta = event.delta
        if delta == 0:
            delta = -120 if event.num == 5 else 120
        canvas.yview_scroll(int(-delta / 120), "units")

    def _bind_wheel(_event):
        canvas.bind_all("<MouseWheel>", _wheel)
        canvas.bind_all("<Button-4>", _wheel)
        canvas.bind_all("<Button-5>", _wheel)

    def _unbind_wheel(_event):
        canvas.unbind_all("<MouseWheel>")
        canvas.unbind_all("<Button-4>")
        canvas.unbind_all("<Button-5>")

    canvas.bind("<Enter>", _bind_wheel)
    canvas.bind("<Leave>", _unbind_wheel)
    return win, inner


def _section_header(parent, text: str):
    ttk.Label(parent, text=text, font=("Helvetica", 12, "bold")).pack(
        anchor="w", padx=4, pady=(12, 4),
    )
    ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=4)


# ===========================================================================
# XGBoost interpretation
# ===========================================================================
def _xgb_top_features(model, n: int = 5):
    """Top-n features by gain importance, as [(name, importance_normalized), ...]."""
    imp = np.asarray(model.feature_importances_, dtype=float)
    total = imp.sum() if imp.sum() > 0 else 1.0
    ranked = sorted(
        zip(ALL_FEATURES, imp / total),
        key=lambda t: -t[1],
    )
    return ranked[:n]


def _xgb_dominant_splits(model, top_features, metadata=None):
    """For each top feature return a dict describing its dominant split.

    Returns {feat: dict} where the inner dict has key "type" of:
      - "numeric"     -> also "threshold" (gain-weighted median split point)
      - "categorical" -> also "left" and "right" lists of raw FHWA codes
                         (left = the category set XGBoost routes to the 'Yes'
                         branch of the highest-gain split for that feature)
      - "none"        -> no usable splits found
    """
    booster = model.get_booster()
    df_trees = booster.trees_to_dataframe()
    df_trees = df_trees[df_trees["Feature"] != "Leaf"]

    cat_values = (metadata or {}).get("category_values", {})

    def _parse_cat_idx_list(row) -> set:
        """Extract the set of category indices routed to the 'Yes' branch of
        a categorical split.

        XGBoost's trees_to_dataframe stores this in different columns across
        versions:
          - <= 1.7: the indices live in the 'Split' column as a comma- or
                   pipe-separated string.
          - >= 2.0: a separate 'Category' column holds them, usually as a
                   Python list/tuple/ndarray; 'Split' is NaN for categoricals.
        We try 'Category' first (where modern XGBoost puts them), then fall
        back to 'Split' for older models.
        """
        out: set = set()

        def _ingest_scalar(v):
            try:
                out.add(int(v))
            except (TypeError, ValueError):
                try:
                    out.add(int(float(v)))
                except (TypeError, ValueError):
                    pass

        def _ingest_string(s):
            cleaned = s.strip().strip("[](){}").replace("|", ",")
            for part in cleaned.split(","):
                part = part.strip()
                if part:
                    _ingest_scalar(part)

        # 1) Category column (modern XGBoost)
        cat_val = row.get("Category") if hasattr(row, "get") else None
        if cat_val is not None and not (isinstance(cat_val, float) and pd.isna(cat_val)):
            if isinstance(cat_val, (list, tuple, np.ndarray)):
                for v in cat_val:
                    _ingest_scalar(v)
            elif isinstance(cat_val, str):
                _ingest_string(cat_val)
            else:
                _ingest_scalar(cat_val)
            if out:
                return out

        # 2) Split column (older XGBoost)
        split_val = row.get("Split") if hasattr(row, "get") else None
        if split_val is not None and not (isinstance(split_val, float) and pd.isna(split_val)):
            if isinstance(split_val, (list, tuple, np.ndarray)):
                for v in split_val:
                    _ingest_scalar(v)
            elif isinstance(split_val, str):
                _ingest_string(split_val)
        return out

    result = {}
    for feat, _imp in top_features:
        sub = df_trees[df_trees["Feature"] == feat]
        if sub.empty:
            result[feat] = {"type": "none"}
            continue

        if feat in cat_values:
            # Categorical feature: pick the highest-gain split row and parse
            # its category-index list.
            top_split_row = sub.loc[sub["Gain"].idxmax()]
            left_idxs = _parse_cat_idx_list(top_split_row)
            labels = cat_values[feat]
            left = [labels[i] for i in sorted(left_idxs)
                    if 0 <= i < len(labels)]
            right = [labels[i] for i in range(len(labels))
                     if i not in left_idxs]
            result[feat] = {
                "type": "categorical",
                "left": left,
                "right": right,
                "n_splits": int(len(sub)),
            }
        else:
            # Numeric feature: gain-weighted median split
            sub_sorted = sub.sort_values("Split")
            cum = sub_sorted["Gain"].cumsum().values
            if cum[-1] <= 0:
                t = float(sub_sorted["Split"].median())
                result[feat] = {"type": "numeric", "threshold": t}
                continue
            half = cum[-1] / 2.0
            i = int(np.searchsorted(cum, half))
            i = min(i, len(sub_sorted) - 1)
            split = sub_sorted["Split"].values[i]
            if pd.isna(split):
                result[feat] = {"type": "none"}
            else:
                result[feat] = {"type": "numeric", "threshold": float(split)}
    return result



def _bridge_feature_row(bridge_df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Most-recent row, with categoricals aligned to the training-time
    category set so XGBoost's enable_categorical=True model is fed correctly."""
    row = bridge_df.sort_values("time_idx").iloc[-1:].copy()
    cat_vals = metadata["category_values"]
    for col in CATEGORICAL_FEATURES:
        if col in row.columns:
            row[col] = pd.Categorical(
                row[col].astype(str), categories=cat_vals[col],
            )
    return row[ALL_FEATURES]


def _compute_shap_for_bridge(model, X_row: pd.DataFrame, top_features):
    """Compute SHAP values for one bridge prediction.
    Returns (shap_values_top, baseline, prediction) or (None, ..., ...) if shap not installed.
    """
    try:
        import shap
    except ImportError:
        return None, None, None
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_row)
    if shap_vals.ndim == 2:
        shap_vals = shap_vals[0]
    baseline = float(explainer.expected_value
                     if np.isscalar(explainer.expected_value)
                     else explainer.expected_value[0])
    prediction = float(baseline + shap_vals.sum())
    # Subset to top features
    feat_names = ALL_FEATURES
    pairs = [(name, float(shap_vals[feat_names.index(name)])) for name, _ in top_features]
    return pairs, baseline, prediction


# ---- Rendering ----
def _render_importance_chart(parent, top_features):
    fig = Figure(figsize=(8.5, 2.6), dpi=100)
    ax = fig.add_subplot(111)
    names = [t[0] for t in reversed(top_features)]
    vals = [t[1] * 100 for t in reversed(top_features)]
    bars = ax.barh(names, vals, color="C0")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Gain importance (% of total, normalized)")
    ax.set_title("Top 5 features by XGBoost gain importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=parent)
    cv.draw()
    cv.get_tk_widget().pack(fill="x", padx=4, pady=4)


def _render_curated_tree(parent, top_features, dominant_splits):
    """Vertical chain of boxes. Categorical boxes spell out LEFT vs RIGHT
    partitions of the dominant split; a decode table appears below the chain.
    """
    # Build the lines for each box.
    box_lines = []
    for i, (feat, imp) in enumerate(top_features):
        split = dominant_splits.get(feat, {"type": "none"})
        header = f"#{i+1}  {feat}    importance: {imp*100:.1f}%"
        if split["type"] == "numeric":
            box_lines.append([
                f"{header}    split: x ≤ {split['threshold']:.2f}"
            ])
        elif split["type"] == "categorical":
            left = split["left"] or ["(empty)"]
            right = split["right"] or ["(empty)"]
            box_lines.append([
                f"{header}    (categorical, {split.get('n_splits', '?')} splits)",
                f"     LEFT  ({len(split['left'])}):  " + ", ".join(left),
                f"     RIGHT ({len(split['right'])}): " + ", ".join(right),
            ])
        else:
            box_lines.append([f"{header}    (no usable splits found)"])

    total_lines = sum(len(lines) for lines in box_lines)
    n_boxes = len(box_lines)

    # Figure size grows with content.
    fig_h = max(4.0, total_lines * 0.42 + 1.2)
    fig = Figure(figsize=(10.5, fig_h), dpi=100)
    ax = fig.add_subplot(111)
    ax.axis("off")

    # Vertical layout: each line uses 1 unit, plus 0.5 unit gap between boxes.
    line_unit = 1.0
    gap_unit = 0.5
    pad_unit = 0.6
    total_units = (total_lines * line_unit
                   + (n_boxes - 1) * gap_unit
                   + 2 * pad_unit)

    y_cursor = 1.0 - pad_unit / total_units
    box_x = 0.04
    box_w = 0.92
    for i, lines in enumerate(box_lines):
        n_l = len(lines)
        h_frac = (n_l * line_unit) / total_units
        y_top = y_cursor
        y_bot = y_top - h_frac

        ax.add_patch(plt_rect(
            (box_x, y_bot), box_w, h_frac,
            fc="#eef4ff", ec="#1f4e79", lw=1.5,
        ))
        # Stack lines top-to-bottom inside the box
        for j, line in enumerate(lines):
            y_text = y_top - h_frac * (j + 0.5) / n_l
            ax.text(box_x + 0.015, y_text, line, va="center", fontsize=10)

        if i < n_boxes - 1:
            gap_frac = gap_unit / total_units
            y_next_top = y_bot - gap_frac
            ax.annotate(
                "", xy=(0.5, y_next_top + 0.005),
                xytext=(0.5, y_bot - 0.005),
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.0),
            )
            y_cursor = y_next_top
        else:
            y_cursor = y_bot

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(
        "Top 5 splits across the ensemble  "
        "(gain-weighted median for numeric; highest-gain partition for categorical)"
    )
    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=parent)
    cv.draw()
    cv.get_tk_widget().pack(fill="x", padx=4, pady=4)

    # Decode reference — show FHWA-decoded names for every code that appeared
    # in a categorical split above.
    cat_entries = [(f, dominant_splits.get(f, {}))
                   for f, _ in top_features
                   if dominant_splits.get(f, {}).get("type") == "categorical"]
    if cat_entries:
        ttk.Label(
            parent,
            text="Category code -> FHWA name (for the categorical splits above):",
            font=("Helvetica", 10, "bold"),
        ).pack(anchor="w", padx=8, pady=(10, 2))
        for feat, split in cat_entries:
            codes = list(split["left"]) + list(split["right"])
            pairs = []
            for code in codes:
                name = dna.decode_categorical(feat, code)
                if name and name not in ("(unknown code)",):
                    pairs.append(f"{code} = {name}")
                else:
                    pairs.append(f"{code} = (unknown)")
            joined = "   |   ".join(pairs)
            ttk.Label(
                parent,
                text=f"  {feat}:  {joined}",
                wraplength=960, justify="left",
            ).pack(anchor="w", padx=12, pady=1)



def plt_rect(xy, w, h, **kwargs):
    """Tiny helper because matplotlib.patches isn't imported at top level."""
    from matplotlib.patches import Rectangle
    return Rectangle(xy, w, h, **kwargs)


def _render_shap_waterfall(parent, shap_pairs, baseline, prediction):
    if shap_pairs is None:
        ttk.Label(
            parent,
            text=("SHAP not installed. Run `pip install shap` to enable "
                  "per-prediction feature attributions."),
            foreground="#a00",
        ).pack(anchor="w", padx=8, pady=4)
        return

    fig = Figure(figsize=(8.5, 3.0), dpi=100)
    ax = fig.add_subplot(111)
    names = [p[0] for p in reversed(shap_pairs)]
    vals = [p[1] for p in reversed(shap_pairs)]
    colors = ["#1f9d55" if v >= 0 else "#c53030" for v in vals]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), i,
                f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=9)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("SHAP contribution to predicted deck condition")
    ax.set_title(
        f"SHAP for this prediction   "
        f"(baseline {baseline:.3f}  →  predicted {prediction:.3f})"
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=parent)
    cv.draw()
    cv.get_tk_widget().pack(fill="x", padx=4, pady=4)


def _open_actual_tree(parent, model, model_label):
    """Open a secondary window showing the actual XGBoost tree #0."""
    win = tk.Toplevel(parent)
    win.title(f"{model_label} — actual tree #0")
    win.geometry("1200x750")

    fig = Figure(figsize=(12, 7), dpi=100)
    ax = fig.add_subplot(111)
    try:
        import xgboost
        xgboost.plot_tree(model, num_trees=0, ax=ax)
        ax.set_title("XGBoost tree #0  (first tree in the ensemble)")
    except Exception as exc:
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            f"Could not render tree.\n\nReason: {exc}\n\n"
            "Install graphviz (https://graphviz.org) and the `graphviz` "
            "Python package, then re-open this window.",
            ha="center", va="center", fontsize=11, color="#a00",
            wrap=True,
        )
    cv = FigureCanvasTkAgg(fig, master=win)
    cv.draw()
    cv.get_tk_widget().pack(fill="both", expand=True)


def open_xgb_interpretation(
    parent, model, metadata, bridge_df, model_label, bridge_id,
) -> None:
    if bridge_df.empty:
        messagebox.showerror("Bridge missing", f"No data for bridge {bridge_id}.")
        return

    win, inner = _make_scrollable_toplevel(
        parent,
        f"Model interpretation — {model_label} — Bridge {bridge_id}",
    )

    # Header
    ttk.Label(
        inner,
        text=f"Model interpretation: {model_label}    |    Bridge {bridge_id}",
        font=("Helvetica", 13, "bold"),
    ).pack(anchor="w", padx=4, pady=(4, 4))

    top_features = _xgb_top_features(model, n=5)
    dominant_splits = _xgb_dominant_splits(model, top_features, metadata)
    X_row = _bridge_feature_row(bridge_df, metadata)
    shap_pairs, baseline, prediction = _compute_shap_for_bridge(model, X_row, top_features)

    # 1. Feature importance bar chart
    _section_header(inner, "1. Top 5 features by gain importance")
    _render_importance_chart(inner, top_features)

    # 2. Curated 5-node tree
    _section_header(inner, "2. Curated decision summary  (top 5 splits, gain-weighted)")
    _render_curated_tree(inner, top_features, dominant_splits)
    # Button to open actual tree #0 in its own window
    btn_frame = ttk.Frame(inner)
    btn_frame.pack(anchor="w", padx=4, pady=(0, 4))
    ttk.Button(
        btn_frame,
        text="Show actual tree #0",
        command=lambda: _open_actual_tree(win, model, model_label),
    ).pack(side="left")

    # 3. SHAP waterfall
    _section_header(inner, "3. SHAP contributions for this bridge's prediction")
    _render_shap_waterfall(inner, shap_pairs, baseline, prediction)


# ===========================================================================
# TFT interpretation
# ===========================================================================
def _get_tft_embeddings(tft_model) -> dict:
    """Extract {col_name: numpy weight matrix} for each static categorical
    embedding in the loaded TFT.

    Confirmed layout (pytorch-forecasting 1.7.0):
        tft.input_embeddings                 -> MultiEmbedding
        tft.input_embeddings.embeddings      -> nn.ModuleDict
        keys are categorical column names; values are nn.Embedding with .weight
    """
    if not hasattr(tft_model, "input_embeddings"):
        raise AttributeError("TFT model has no `input_embeddings` attribute.")
    multi = tft_model.input_embeddings
    if not hasattr(multi, "embeddings"):
        raise AttributeError(
            "tft.input_embeddings has no `embeddings` ModuleDict child."
        )
    inner = multi.embeddings  # nn.ModuleDict keyed by categorical column name

    out = {}
    available = list(inner.keys())
    for col in TFT_STATIC_CATEGORICALS:
        if col not in inner:
            continue
        emb = inner[col]
        if not hasattr(emb, "weight"):
            continue
        out[col] = emb.weight.detach().cpu().numpy()
    if not out:
        raise RuntimeError(
            f"No static categoricals matched the embedding ModuleDict. "
            f"Expected {TFT_STATIC_CATEGORICALS}; ModuleDict had {available}."
        )
    return out


def _get_tft_label_maps(train_df, categoricals=None) -> dict:
    """Build {col: {emb_index_int: category_label_str}} by fitting fresh
    NaNLabelEncoder instances on the training data.

    Why fit ourselves: pytorch-forecasting 1.7 hides the fit state on its
    NaNLabelEncoder objects (the encoders stored on training_ds have only
    `add_nan` and `warn` in their __dict__, no `classes_`). To get a usable
    mapping we fit fresh encoders here and recover the mapping through
    `transform()` even if the attribute names changed.
    """
    try:
        from pytorch_forecasting.data import NaNLabelEncoder
    except ImportError as exc:
        raise RuntimeError(f"pytorch_forecasting not importable: {exc}")

    if categoricals is None:
        categoricals = TFT_STATIC_CATEGORICALS

    maps = {}
    issues: list[tuple[str, str]] = []
    for col in categoricals:
        if col not in train_df.columns:
            issues.append((col, "column not in train_df"))
            continue
        values = train_df[col].astype(str)
        enc = NaNLabelEncoder(add_nan=True)
        try:
            enc.fit(values)
        except Exception as exc:
            issues.append((col, f"fit failed: {exc}"))
            continue

        # Strategy A: known attribute names that contain a {label: idx} dict
        mapping = None
        for attr in ("classes_", "classes", "class_to_idx_", "class_to_idx",
                     "mapping_", "mapping", "labels_", "_classes"):
            val = getattr(enc, attr, None)
            if isinstance(val, dict) and val:
                sv = next(iter(val.values()))
                if isinstance(sv, (int, np.integer)) and not isinstance(sv, bool):
                    mapping = val
                    break

        # Strategy B: scan vars() for any dict whose values are ints
        if mapping is None:
            for attr_name, val in vars(enc).items():
                if attr_name.startswith("_"):
                    continue
                if isinstance(val, dict) and val:
                    sv = next(iter(val.values()))
                    if isinstance(sv, (int, np.integer)) and not isinstance(sv, bool):
                        mapping = val
                        break

        # Strategy C: call transform on the unique labels and read the indices.
        # This works regardless of how the encoder stores its state internally.
        if mapping is None:
            try:
                unique_vals = list(pd.Series(values).unique())
                encoded = enc.transform(pd.Series(unique_vals))
                if hasattr(encoded, "tolist"):
                    encoded = encoded.tolist()
                else:
                    encoded = list(encoded)
                mapping = {str(v): int(idx) for v, idx in zip(unique_vals, encoded)}
                # Try to recover the 'nan' bucket index (usually 0 with add_nan=True)
                try:
                    nan_idx = int(enc.transform(pd.Series(["nan"]))[0])
                    mapping.setdefault("nan", nan_idx)
                except Exception:
                    pass
            except Exception as exc:
                issues.append((col, f"transform-based recovery failed: {exc}"))
                continue

        if not mapping:
            issues.append((col, "no mapping recovered by any strategy"))
            continue
        try:
            maps[col] = {int(v): str(k) for k, v in mapping.items()}
        except Exception as exc:
            issues.append((col, f"mapping invert failed: {exc}"))

    if not maps:
        raise RuntimeError(
            "Could not build any label maps via fresh-encoder fit. "
            f"Per-col issues: {issues}"
        )
    return maps



def _nearest_neighbors(weight: np.ndarray, idx_map: dict, target_idx: int, k: int = 3):
    """Return list of (label, distance) for the k closest other rows."""
    if target_idx not in idx_map or weight.shape[0] <= target_idx:
        return []
    target = weight[target_idx]
    dist = np.linalg.norm(weight - target[None, :], axis=1)
    order = np.argsort(dist)
    out = []
    for i in order:
        if int(i) == int(target_idx):
            continue
        if int(i) not in idx_map:
            continue
        # Skip the 'nan' / unknown bucket label if present
        label = idx_map[int(i)]
        if label in ("nan", "NaN", "NAN"):
            continue
        out.append((label, float(dist[i])))
        if len(out) >= k:
            break
    return out


def _decode(col: str, code: str) -> str:
    return dna.decode_categorical(col, code)


def _render_neighbors_text(parent, bridge_df, embeddings, label_maps):
    bridge = bridge_df.sort_values("time_idx").iloc[-1]
    container = ttk.Frame(parent)
    container.pack(fill="x", padx=4, pady=2)
    for col in TFT_STATIC_CATEGORICALS:
        if col not in embeddings or col not in label_maps:
            continue
        weight = embeddings[col]
        idx_map = label_maps[col]
        label_to_idx = {v: k for k, v in idx_map.items()}
        bridge_code = str(bridge[col]) if col in bridge.index else ""
        target_idx = label_to_idx.get(bridge_code)
        if target_idx is None:
            continue
        neighbors = _nearest_neighbors(weight, idx_map, target_idx, k=3)
        if not neighbors:
            continue
        decoded = _decode(col, bridge_code)
        header = f"{col}  =  {bridge_code}  ({decoded})"
        ttk.Label(container, text=header, font=("Helvetica", 10, "bold")).pack(
            anchor="w", padx=4, pady=(6, 1),
        )
        for nb_code, d in neighbors:
            nb_decoded = _decode(col, nb_code)
            ttk.Label(
                container,
                text=f"      • {nb_code}  ({nb_decoded})       d = {d:.3f}",
            ).pack(anchor="w", padx=4)


def _render_material_heatmap(parent, embeddings, label_maps):
    col = "main_material"
    if col not in embeddings or col not in label_maps:
        ttk.Label(parent, text=f"(no embedding available for {col})").pack(
            anchor="w", padx=4, pady=4,
        )
        return
    weight = embeddings[col]
    idx_map = label_maps[col]

    # Order rows by emb index, skipping the 'nan' bucket
    valid = sorted(
        (i for i in idx_map if i < weight.shape[0]),
        key=lambda x: int(x),
    )
    labels = []
    rows = []
    for i in valid:
        lbl = idx_map[i]
        if lbl in ("nan", "NaN", "NAN"):
            continue
        labels.append(f"{lbl}  ({_decode(col, lbl)})")
        rows.append(weight[i])
    if len(rows) < 2:
        ttk.Label(parent, text="(too few categories to draw a heatmap)").pack(
            anchor="w", padx=4, pady=4,
        )
        return

    W = np.stack(rows, axis=0)
    diff = W[:, None, :] - W[None, :, :]
    dist = np.linalg.norm(diff, axis=2)

    fig = Figure(figsize=(8.5, 6.0), dpi=100)
    ax = fig.add_subplot(111)
    im = ax.imshow(dist, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Pairwise embedding distance — Item 43A (main_material)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Euclidean distance")
    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=parent)
    cv.draw()
    cv.get_tk_widget().pack(fill="x", padx=4, pady=4)


def open_tft_interpretation(parent, tft_model, training_ds, bridge_df, bridge_id, train_df) -> None:
    if bridge_df.empty:
        messagebox.showerror("Bridge missing", f"No data for bridge {bridge_id}.")
        return

    try:
        embeddings = _get_tft_embeddings(tft_model)
    except (AttributeError, RuntimeError) as exc:
        messagebox.showerror(
            "Embedding extraction failed",
            f"Could not pull embeddings from the TFT model:\n\n{exc}",
        )
        return
    try:
        label_maps = _get_tft_label_maps(train_df)
    except RuntimeError as exc:
        messagebox.showerror(
            "Label map extraction failed",
            f"Embeddings loaded ({len(embeddings)} categoricals) but cannot "
            f"map embedding indices to category labels:\n\n{exc}",
        )
        return
    missing = [c for c in embeddings if c not in label_maps]
    if missing:
        messagebox.showerror(
            "Label/embedding mismatch",
            f"Embeddings found for {list(embeddings.keys())}; label maps for "
            f"{list(label_maps.keys())}. Missing label maps for: {missing}.",
        )
        return

    win, inner = _make_scrollable_toplevel(
        parent, f"Model interpretation - TFT - Bridge {bridge_id}",
    )

    ttk.Label(
        inner,
        text=f"Model interpretation: TFT    |    Bridge {bridge_id}",
        font=("Helvetica", 13, "bold"),
    ).pack(anchor="w", padx=4, pady=(4, 4))

    ttk.Label(
        inner,
        text=("'Bridge DNA' embedding-space neighbors. Distance = Euclidean in the "
              "learned embedding vector space; lower means the model treats those "
              "two category values as more similar."),
        foreground="#444",
        wraplength=900,
    ).pack(anchor="w", padx=4, pady=(0, 6))

    _section_header(inner, "1. Nearest neighbors per static categorical")
    _render_neighbors_text(inner, bridge_df, embeddings, label_maps)

    _section_header(inner, "2. Pairwise distance heatmap - main_material (Item 43A)")
    _render_material_heatmap(inner, embeddings, label_maps)
