"""
stats_explorer_0619.py

Data Explorer popup for bridge_predictor_app_0503.py.

Entry: open_stats_explorer(parent, full_df, bridge_id, bridge_df).

Behavior (per PORTAL_EXTENSION_PLAN_0619.md, §2):

  - Pivot-style filtering: 6 multi-select categorical filters
    (material, design, owner, functional class, deck struct type, hwy system)
    plus 3 numeric range sliders (age, year built, structure length).
  - 16 distribution charts in a 2-column grid:
        9 numeric histograms + 1 deck_cond bar + 6 categorical bar charts.
  - Current bridge always marked on every chart, even if filtered out (with
    a "current bridge excluded by current filter" banner).
  - Filter changes debounce ~150 ms and re-draw all charts together.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import bridge_dna_0503 as dna


# ---------------------------------------------------------------------------
# Spec tables
# ---------------------------------------------------------------------------
GROUP_ID = "structure_number"
DEBOUNCE_MS = 150

# (col, label, unit_suffix, log_x)
NUMERIC_CHARTS = [
    ("age",                "Age",                "yrs", False),
    ("year_built",         "Year built",         "",    False),
    ("struct_length",      "Structure length",   "",    False),
    ("max_span",           "Max span",           "",    False),
    ("deck_width",         "Deck width",         "",    False),
    ("roadway_width",      "Roadway width",      "",    False),
    ("adt",                "ADT",                "",    True),
    ("adtt_pct",           "ADTT %",             "%",   False),
    ("years_since_recon",  "Years since recon",  "yrs", False),
]

CATEGORICAL_CHARTS = [
    ("main_material",     "Material (Item 43A)"),
    ("main_design",       "Design (Item 43B)"),
    ("deck_struct_type",  "Deck structure (Item 107)"),
    ("owner",             "Owner (Item 22)"),
    ("func_class",        "Functional class (Item 26)"),
    ("hwy_system",        "Highway system (Item 104)"),
]

CATEGORICAL_FILTERS = [
    ("main_material",     "Material"),
    ("main_design",       "Design"),
    ("owner",             "Owner"),
    ("func_class",        "Functional class"),
    ("deck_struct_type",  "Deck struct type"),
    ("hwy_system",        "Highway system"),
]

NUMERIC_FILTERS = [
    ("age",            "Age (years)"),
    ("year_built",     "Year built"),
    ("struct_length",  "Structure length"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _collapse_to_per_bridge(full_df: pd.DataFrame) -> pd.DataFrame:
    """One row per bridge, using each bridge's most-recent record. Time-varying
    fields (adt, adtt_pct, deck_cond) become the latest observed value."""
    return (
        full_df.sort_values("time_idx")
               .groupby(GROUP_ID, observed=True)
               .last()
               .reset_index()
    )


def _make_scrollable_toplevel(parent, title: str, size: str = "1320x920"):
    """Return (toplevel, inner_frame) where inner_frame is a vertically
    scrollable container."""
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
        delta = event.delta or (-120 if event.num == 5 else 120)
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


# ---------------------------------------------------------------------------
# Stats Explorer
# ---------------------------------------------------------------------------
class StatsExplorer:
    def __init__(self, parent, full_df: pd.DataFrame, bridge_id: str, bridge_df: pd.DataFrame):
        self.parent = parent
        self.bridge_id = str(bridge_id)

        # Per-bridge collapsed DF (one row per structure_number, latest values)
        self.per_bridge = _collapse_to_per_bridge(full_df)
        self.n_total = len(self.per_bridge)

        # Snapshot of the current bridge's latest row (for the marker)
        sorted_bdf = bridge_df.sort_values("time_idx")
        if sorted_bdf.empty:
            raise ValueError(f"bridge_df is empty for bridge_id={bridge_id!r}")
        self.bridge_row = sorted_bdf.iloc[-1]

        # Window
        self.win, self.inner = _make_scrollable_toplevel(
            parent, f"Data Explorer - Bridge {self.bridge_id}",
        )

        # Filter state + UI tracking
        self.filter_state = self._init_filter_state()
        self._cat_widgets: dict = {}     # col -> {"listbox": tk.Listbox, "values": [...]}
        self._num_widgets: dict = {}     # col -> {"min_var", "max_var", "min_label", "max_label"}
        self._after_id = None            # debounce timer handle

        self.subset_count_var = tk.StringVar(value="")
        self.excluded_var = tk.StringVar(value="")

        # Chart canvases: col -> dict(fig, ax, canvas, spec_kind)
        self.chart_canvases: dict = {}

        # Build the UI in order
        self._build_header()
        self._build_filters()
        self._build_chart_grid()

        # Initial render
        self._refilter_and_redraw()

    # ----- Initial filter state ----------------------------------------------
    def _init_filter_state(self) -> dict:
        state = {"cat": {}, "num": {}}
        for col, _label in CATEGORICAL_FILTERS:
            unique_vals = sorted(self.per_bridge[col].astype(str).unique())
            state["cat"][col] = {v: True for v in unique_vals}
        for col, _label in NUMERIC_FILTERS:
            vals = pd.to_numeric(self.per_bridge[col], errors="coerce").dropna()
            if len(vals) == 0:
                state["num"][col] = (0.0, 0.0)
            else:
                state["num"][col] = (float(vals.min()), float(vals.max()))
        return state

    # ----- Header ------------------------------------------------------------
    def _build_header(self) -> None:
        mat_code = str(self.bridge_row.get("main_material", ""))
        des_code = str(self.bridge_row.get("main_design", ""))
        mat = dna.decode_categorical("main_material", mat_code)
        des = dna.decode_categorical("main_design", des_code)
        age = self.bridge_row.get("age", None)
        yb = self.bridge_row.get("year_built", None)

        def _fmt(x):
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return "?"
            try:
                return f"{int(x)}"
            except (ValueError, TypeError):
                return str(x)

        text = (
            f"Bridge {self.bridge_id}    |    age {_fmt(age)}    |    "
            f"{mat} / {des}    |    built {_fmt(yb)}"
        )
        ttk.Label(
            self.inner, text=text, font=("Helvetica", 12, "bold"),
        ).pack(anchor="w", padx=8, pady=(4, 6))

        self.excluded_label = ttk.Label(
            self.inner, textvariable=self.excluded_var,
            foreground="#a00", font=("Helvetica", 10, "italic"),
        )
        self.excluded_label.pack(anchor="w", padx=8, pady=(0, 4))

    # ----- Filter section ----------------------------------------------------
    def _build_filters(self) -> None:
        section = ttk.Labelframe(self.inner, text="Filters", padding=8)
        section.pack(fill="x", padx=8, pady=4)

        # Categorical: 3-column grid (2 rows for 6 fields)
        cat_grid = ttk.Frame(section)
        cat_grid.pack(fill="x", padx=4, pady=4)
        for i, (col, label) in enumerate(CATEGORICAL_FILTERS):
            r, c = divmod(i, 3)
            self._build_cat_filter(cat_grid, col, label, r, c)
            cat_grid.grid_columnconfigure(c, weight=1)

        # Numeric range sliders, stacked
        num_frame = ttk.Frame(section)
        num_frame.pack(fill="x", padx=4, pady=(8, 4))
        for i, (col, label) in enumerate(NUMERIC_FILTERS):
            self._build_num_filter(num_frame, col, label, i)

        # Subset count + Apply/Reset
        btn_frame = ttk.Frame(section)
        btn_frame.pack(fill="x", padx=4, pady=(8, 0))
        ttk.Label(btn_frame, textvariable=self.subset_count_var,
                  font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 12))
        ttk.Button(btn_frame, text="Apply now",
                   command=self._refilter_and_redraw_now).pack(side="right", padx=4)
        ttk.Button(btn_frame, text="Reset filters",
                   command=self._reset_filters).pack(side="right", padx=4)

    def _build_cat_filter(self, parent, col, label, row, col_idx) -> None:
        frame = ttk.Labelframe(parent, text=label, padding=4)
        frame.grid(row=row, column=col_idx, sticky="nsew", padx=4, pady=4)

        unique_vals = sorted(self.per_bridge[col].astype(str).unique())

        # Build human-readable display strings: "code -- Decoded Name".
        # The raw codes are kept in unique_vals (parallel order) so the
        # filter logic still operates on FHWA codes; only the display changes.
        def _decode_short(code: str, max_len: int = 32) -> str:
            d = dna.decode_categorical(col, code)
            if d in ("(missing)", "(unknown code)"):
                return d
            if len(d) > max_len:
                return d[: max_len - 2] + ".."
            return d

        display_strings = [f"{c}  --  {_decode_short(c)}" for c in unique_vals]

        # Listbox with multi-select, wider than before to fit decoded names.
        lb_frame = ttk.Frame(frame)
        lb_frame.pack(fill="x")
        lb = tk.Listbox(
            lb_frame, selectmode="extended", height=5,
            exportselection=False, width=38,
        )
        for s in display_strings:
            lb.insert("end", s)
        for i in range(len(unique_vals)):
            lb.selection_set(i)
        lb_sb = ttk.Scrollbar(lb_frame, orient="vertical", command=lb.yview)
        lb.configure(yscrollcommand=lb_sb.set)
        lb.pack(side="left", fill="x", expand=True)
        lb_sb.pack(side="right", fill="y")

        def _on_select(_event=None):
            # Map listbox indices back to FHWA codes via unique_vals.
            selected_codes = {unique_vals[i] for i in lb.curselection()}
            self.filter_state["cat"][col] = {
                v: v in selected_codes for v in unique_vals
            }
            self._schedule_refilter()

        lb.bind("<<ListboxSelect>>", _on_select)

        mini = ttk.Frame(frame)
        mini.pack(fill="x", pady=(2, 0))
        def _all():
            lb.selection_set(0, "end")
            _on_select()
        def _none():
            lb.selection_clear(0, "end")
            _on_select()
        ttk.Button(mini, text="All", width=4, command=_all).pack(side="left")
        ttk.Button(mini, text="None", width=5, command=_none).pack(side="left", padx=2)

        self._cat_widgets[col] = {"listbox": lb, "values": unique_vals}

    def _build_num_filter(self, parent, col, label, row_idx) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=2)
        parent.grid_columnconfigure(0, weight=1)

        vmin, vmax = self.filter_state["num"][col]

        ttk.Label(frame, text=f"{label}:", width=22).grid(row=0, column=0, sticky="w")

        min_var = tk.DoubleVar(value=vmin)
        max_var = tk.DoubleVar(value=vmax)
        min_label = ttk.Label(frame, text=f"{vmin:.0f}", width=8)
        max_label = ttk.Label(frame, text=f"{vmax:.0f}", width=8)

        def _update(*_args):
            lo = min(min_var.get(), max_var.get())
            hi = max(min_var.get(), max_var.get())
            self.filter_state["num"][col] = (lo, hi)
            min_label.configure(text=f"{lo:.0f}")
            max_label.configure(text=f"{hi:.0f}")
            self._schedule_refilter()

        ttk.Label(frame, text="min").grid(row=0, column=1, padx=(8, 2))
        ttk.Scale(frame, from_=vmin, to=vmax, variable=min_var,
                  orient="horizontal", length=200).grid(row=0, column=2, padx=2)
        min_label.grid(row=0, column=3, padx=2)

        ttk.Label(frame, text="max").grid(row=0, column=4, padx=(8, 2))
        ttk.Scale(frame, from_=vmin, to=vmax, variable=max_var,
                  orient="horizontal", length=200).grid(row=0, column=5, padx=2)
        max_label.grid(row=0, column=6, padx=2)

        min_var.trace_add("write", _update)
        max_var.trace_add("write", _update)

        self._num_widgets[col] = {
            "min_var": min_var, "max_var": max_var,
            "min_label": min_label, "max_label": max_label,
            "vmin": vmin, "vmax": vmax,
        }

    # ----- Filter actions ----------------------------------------------------
    def _reset_filters(self) -> None:
        """Reset both the state dict AND the widget UI to all-selected /
        full-range. Then refilter."""
        for col, widgets in self._cat_widgets.items():
            lb = widgets["listbox"]
            lb.selection_set(0, "end")
            self.filter_state["cat"][col] = {v: True for v in widgets["values"]}
        for col, widgets in self._num_widgets.items():
            widgets["min_var"].set(widgets["vmin"])
            widgets["max_var"].set(widgets["vmax"])
            self.filter_state["num"][col] = (widgets["vmin"], widgets["vmax"])
            widgets["min_label"].configure(text=f"{widgets['vmin']:.0f}")
            widgets["max_label"].configure(text=f"{widgets['vmax']:.0f}")
        self._refilter_and_redraw_now()

    def _schedule_refilter(self) -> None:
        if self._after_id is not None:
            try:
                self.win.after_cancel(self._after_id)
            except (tk.TclError, ValueError):
                pass
        self._after_id = self.win.after(DEBOUNCE_MS, self._refilter_and_redraw)

    def _refilter_and_redraw_now(self) -> None:
        if self._after_id is not None:
            try:
                self.win.after_cancel(self._after_id)
            except (tk.TclError, ValueError):
                pass
            self._after_id = None
        self._refilter_and_redraw()

    def _refilter_and_redraw(self) -> None:
        mask = pd.Series(True, index=self.per_bridge.index)
        for col, _ in CATEGORICAL_FILTERS:
            allowed = {v for v, ok in self.filter_state["cat"][col].items() if ok}
            mask &= self.per_bridge[col].astype(str).isin(allowed)
        for col, _ in NUMERIC_FILTERS:
            lo, hi = self.filter_state["num"][col]
            col_vals = pd.to_numeric(self.per_bridge[col], errors="coerce")
            in_range = (col_vals >= lo) & (col_vals <= hi)
            # NaNs are kept (per project rule on not silently dropping). User
            # who wants to exclude unknowns can tighten the slider.
            mask &= in_range.fillna(True)

        self.subset = self.per_bridge[mask].copy()
        self.subset_count_var.set(
            f"Subset: n = {len(self.subset):,} of {self.n_total:,}"
        )

        in_subset = self.bridge_id in set(self.subset[GROUP_ID].astype(str))
        if in_subset or len(self.subset) == 0:
            self.excluded_var.set("")
        else:
            self.excluded_var.set(
                "Current bridge is excluded by these filters - marker shown in grey for reference."
            )

        self._redraw_charts(in_subset)

    # ----- Chart grid --------------------------------------------------------
    def _build_chart_grid(self) -> None:
        section = ttk.Labelframe(self.inner, text="Distributions", padding=8)
        section.pack(fill="both", expand=True, padx=8, pady=4)
        self.chart_grid = ttk.Frame(section)
        self.chart_grid.pack(fill="both", expand=True)

        # Numeric first, then deck_cond bar, then 6 categorical bars.
        order: list[tuple] = []
        for col, label, unit, log in NUMERIC_CHARTS:
            order.append(("num", col, label, unit, log))
        order.append(("deck_cond_bar", "deck_cond", "Deck condition (latest)", "", False))
        for col, label in CATEGORICAL_CHARTS:
            order.append(("cat", col, label, "", False))
        self._chart_order = order

        for i, spec in enumerate(order):
            r, c = divmod(i, 2)
            cell = ttk.Frame(self.chart_grid)
            cell.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            self.chart_grid.grid_columnconfigure(c, weight=1)

            fig = Figure(figsize=(6.0, 3.0), dpi=90)
            ax = fig.add_subplot(111)
            canvas = FigureCanvasTkAgg(fig, master=cell)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.chart_canvases[spec[1]] = {
                "fig": fig, "ax": ax, "canvas": canvas, "spec": spec,
            }

    def _redraw_charts(self, in_subset: bool) -> None:
        # Marker color and alpha: red if bridge is in subset, grey if excluded.
        marker_color = "C3" if in_subset else "#808080"
        marker_alpha = 1.0 if in_subset else 0.45

        for col, ctx in self.chart_canvases.items():
            spec = ctx["spec"]
            ax = ctx["ax"]
            ax.clear()
            kind = spec[0]
            try:
                if kind == "num":
                    self._draw_histogram(ax, col, spec, marker_color, marker_alpha)
                elif kind == "deck_cond_bar":
                    self._draw_deck_cond_bar(ax, marker_color, marker_alpha)
                elif kind == "cat":
                    self._draw_categorical_bar(ax, col, spec, marker_color, marker_alpha)
            except Exception as exc:
                # Per no-silent-error rule: surface the failure in the chart
                # space rather than crashing the entire window.
                ax.clear()
                ax.text(0.5, 0.5, f"render error:\n{exc}",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=8, color="#a00", wrap=True)
                ax.set_axis_off()
            ctx["fig"].tight_layout()
            ctx["canvas"].draw()

    # ----- Chart renderers ---------------------------------------------------
    def _draw_histogram(self, ax, col, spec, marker_color, marker_alpha) -> None:
        _, _, label, unit, log_x = spec
        vals = pd.to_numeric(self.subset[col], errors="coerce").dropna()
        n = len(vals)
        if n == 0:
            ax.text(0.5, 0.5, "(no bridges in subset)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="#666")
            ax.set_title(f"{label} (n=0)", fontsize=10)
            return

        if log_x:
            vals_pos = vals[vals > 0]
            if len(vals_pos) > 0:
                ax.hist(vals_pos, bins=40, color="C0", alpha=0.75)
                ax.set_xscale("log")
            else:
                ax.hist(vals, bins=30, color="C0", alpha=0.75)
        else:
            ax.hist(vals, bins=30, color="C0", alpha=0.75)

        cur = self.bridge_row.get(col)
        try:
            cur_v = float(cur)
            if not pd.isna(cur_v):
                ax.axvline(cur_v, color=marker_color, linewidth=2.0, alpha=marker_alpha,
                           label=f"this bridge: {cur_v:.0f}{unit}")
                ax.legend(loc="upper right", fontsize=8)
        except (TypeError, ValueError):
            pass
        ax.set_title(f"{label} (n={n:,})", fontsize=10)
        ax.grid(alpha=0.3)

    def _draw_deck_cond_bar(self, ax, marker_color, marker_alpha) -> None:
        vals = pd.to_numeric(self.subset["deck_cond"], errors="coerce").dropna()
        n = len(vals)
        counts = vals.astype(int).value_counts().sort_index()

        x = list(range(0, 10))
        y = [int(counts.get(i, 0)) for i in x]
        bars = ax.bar(x, y, color="C0", alpha=0.75)

        cur = self.bridge_row.get("deck_cond")
        try:
            cur_int = int(round(float(cur)))
            if 0 <= cur_int <= 9:
                bars[cur_int].set_color(marker_color)
                bars[cur_int].set_alpha(marker_alpha)
                # If the current-bridge value has zero count in the subset
                # (subset excludes it), force a tiny visible marker bar.
                if y[cur_int] == 0:
                    bars[cur_int].set_height(max(1, max(y) * 0.04 if max(y) > 0 else 1))
        except (TypeError, ValueError):
            pass

        ax.set_xticks(x)
        ax.set_xlabel("0 = failed   ...   9 = excellent", fontsize=8)
        ax.set_title(f"Deck condition latest (n={n:,})", fontsize=10)
        ax.grid(alpha=0.3, axis="y")

    def _draw_categorical_bar(self, ax, col, spec, marker_color, marker_alpha) -> None:
        _, _, label, _u, _log = spec
        # Always include the current bridge's code on the chart so its bar
        # exists even if the subset filters it out.
        cur_code = str(self.bridge_row.get(col, ""))

        vals = self.subset[col].astype(str)
        counts = vals.value_counts()
        codes = list(counts.index)
        if cur_code not in codes:
            codes.append(cur_code)
            counts[cur_code] = 0

        # Sort by count desc but keep the current bridge's code visible
        codes_sorted = sorted(codes, key=lambda c: (-int(counts.get(c, 0)), c))
        # Truncate to top 14 for readability — current bridge always retained.
        keep = codes_sorted[:14]
        if cur_code not in keep:
            keep = keep[:13] + [cur_code]

        # Build decoded x-tick labels
        decoded = []
        for code in keep:
            d = dna.decode_categorical(col, code)
            if d in ("(missing)", "(unknown code)"):
                d_short = d
            elif len(d) > 18:
                d_short = d[:16] + ".."
            else:
                d_short = d
            decoded.append(f"{code}\n{d_short}")

        x = list(range(len(keep)))
        y = [int(counts.get(c, 0)) for c in keep]
        colors = [marker_color if c == cur_code else "C0" for c in keep]
        alphas = [marker_alpha if c == cur_code else 0.75 for c in keep]

        # Make sure the current-bridge bar is visible even at zero count
        if cur_code in keep:
            idx_cur = keep.index(cur_code)
            if y[idx_cur] == 0 and max(y) > 0:
                y[idx_cur] = max(1, int(max(y) * 0.04))

        for xi, ci, ai, yi in zip(x, colors, alphas, y):
            ax.bar(xi, yi, color=ci, alpha=ai)
        ax.set_xticks(x)
        ax.set_xticklabels(decoded, rotation=45, ha="right", fontsize=7)
        ax.set_title(f"{label} (n={len(vals):,})", fontsize=10)
        ax.grid(alpha=0.3, axis="y")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def open_stats_explorer(parent, full_df: pd.DataFrame, bridge_id: str,
                        bridge_df: pd.DataFrame) -> None:
    """Open the Data Explorer popup for the given bridge.

    Parameters
    ----------
    parent      : Tk root or the calling Toplevel.
    full_df     : long-format DataFrame for the whole fleet (`self.df` in the app).
    bridge_id   : structure_number to highlight.
    bridge_df   : the rows for that bridge (subset of full_df) used to derive
                  the marker values.
    """
    StatsExplorer(parent, full_df, bridge_id, bridge_df)
