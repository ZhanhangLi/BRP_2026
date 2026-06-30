"""
bridge_predictor_app_0503.py

Tkinter desktop app for interactively viewing TFT predictions on NJ NBI bridges.

Layout:
  Title
  Bridge ID:        [text]
  Model:            [TFT v]
  Target:           [Deck Condition v]
  Prediction steps: [1..10 spinbox]
  [Predict]
  --- on Predict ---
  Main chart: historical + fitted + predicted (3 series, one axes)
  Fitting performance: MAE / RMSE / R^2 (fitted vs actual past)
  Similar bridges: 3 cards, each with mini-chart of actual history + fit MAE

Similar-bridge selection:
  Tier 1: same main_material + main_design (up to 3)
  Tier 2 fallback (if Tier 1 < 3): nearest in static-feature space across the
  whole fleet, regardless of material/design.

Run on Windows (RTX 4070):
    python bridge_predictor_app_0503.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

# Silence the sklearn cosmetic warning we know about.
warnings.filterwarnings(
    "ignore",
    message=".*X does not have valid feature names.*",
    category=UserWarning,
    module="sklearn",
)

import numpy as np
import pandas as pd
import torch
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer, NaNLabelEncoder

import xgb_backend_0503 as xb
import bridge_dna_0503 as dna
import model_interpretation_0503 as mi
import stats_explorer_0619 as se
import initial_only_backend_0619 as iob


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
TFT_PICKLE = OUT_DIR / "nbi_tft_long_0503.pkl"
CHECKPOINT_DIR = OUT_DIR / "tft_checkpoints_0503"
CI_QUANTILES_JSON = OUT_DIR / "conformal_quantiles_0619.json"


# ---------------------------------------------------------------------------
# Target specs — multi-target support (Tier-1 expansion from 2026-06-19)
# Maps target column name -> data + model file paths
# ---------------------------------------------------------------------------
TARGET_SPECS = {
    "deck_cond": {
        "label": "Deck Condition (Item 58)",
        "axis_label": "Deck condition (0-9)",
        "pickle": OUT_DIR / "nbi_tft_long_0503.pkl",
        "xgb_metadata": OUT_DIR / "xgb_metadata_0503.json",
        "tft_checkpoint_dir": OUT_DIR / "tft_checkpoints_0503",
        "supports_initial_only": True,
    },
    "super_cond": {
        "label": "Superstructure (Item 59)",
        "axis_label": "Superstructure condition (0-9)",
        "pickle": OUT_DIR / "nbi_super_long_0619.pkl",
        "xgb_metadata": OUT_DIR / "xgb_metadata_super_cond_0619.json",
        "tft_checkpoint_dir": OUT_DIR / "tft_checkpoints_super_cond_0619",
        "supports_initial_only": False,
    },
    "sub_cond": {
        "label": "Substructure (Item 60)",
        "axis_label": "Substructure condition (0-9)",
        "pickle": OUT_DIR / "nbi_sub_long_0619.pkl",
        "xgb_metadata": OUT_DIR / "xgb_metadata_sub_cond_0619.json",
        "tft_checkpoint_dir": OUT_DIR / "tft_checkpoints_sub_cond_0619",
        "supports_initial_only": False,
    },
    "culvert_cond": {
        "label": "Culvert (Item 62)",
        "axis_label": "Culvert condition (0-9)",
        "pickle": OUT_DIR / "nbi_culvert_long_0619.pkl",
        "xgb_metadata": OUT_DIR / "xgb_metadata_culvert_cond_0619.json",
        "tft_checkpoint_dir": OUT_DIR / "tft_checkpoints_culvert_cond_0619",
        "supports_initial_only": False,
    },
}
# Reverse: dropdown label -> target column name
TARGET_LABEL_TO_NAME = {spec["label"]: name for name, spec in TARGET_SPECS.items()}


# ---------------------------------------------------------------------------
# Feature classification (must match tft_train_0503.py)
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

# Match training-time encoder/decoder lengths
MAX_ENCODER_LENGTH = 10
MIN_ENCODER_LENGTH = 5
MAX_PREDICTION_LENGTH = 1
MIN_PREDICTION_LENGTH = 1


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------
def find_latest_checkpoint() -> Path:
    if not CHECKPOINT_DIR.is_dir():
        raise FileNotFoundError(f"{CHECKPOINT_DIR} not found - run tft_train_0503.py first.")
    ckpts = sorted(CHECKPOINT_DIR.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files under {CHECKPOINT_DIR}.")
    return ckpts[-1]


def build_training_dataset(train_df: pd.DataFrame) -> TimeSeriesDataSet:
    cat_encoders = {col: NaNLabelEncoder(add_nan=True) for col in STATIC_CATEGORICALS}
    return TimeSeriesDataSet(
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


def load_backend() -> tuple[pd.DataFrame, TimeSeriesDataSet, TemporalFusionTransformer, int]:
    """Load data, build training dataset, load TFT checkpoint. Returns the pieces the UI needs."""
    if not TFT_PICKLE.exists():
        raise FileNotFoundError(
            f"{TFT_PICKLE} not found - run tft_dataprep_0503.py first."
        )
    df = pd.read_pickle(TFT_PICKLE)
    train_df = df[df["split"] == "train"].copy()
    training_ds = build_training_dataset(train_df)

    ckpt = find_latest_checkpoint()
    print(f"Loading model from {ckpt}")
    model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt))
    model.eval()

    min_year = int(df["file_year"].min())
    return df, training_ds, model, min_year


def time_idx_to_year(time_idx, min_year: int):
    if np.isscalar(time_idx):
        return int(min_year + time_idx)
    return np.asarray(time_idx) + min_year


def compute_fitted_for_bridges(
    training_ds: TimeSeriesDataSet,
    model: TemporalFusionTransformer,
    bridges_df: pd.DataFrame,
    min_year: int,
) -> pd.DataFrame:
    """Run the TFT over the full history of one or more bridges. Returns a
    DataFrame with (structure_number, file_year, y_true, y_pred). Each row is
    a 1-step-ahead in-sample prediction made from past data only.
    """
    pred_ds = TimeSeriesDataSet.from_dataset(
        training_ds, bridges_df,
        predict=False, stop_randomization=True,
    )
    if len(pred_ds) == 0:
        raise ValueError(
            "Not enough records to build any encoder window for fitted predictions."
        )
    loader = pred_ds.to_dataloader(train=False, batch_size=256, num_workers=0)
    out = model.predict(
        loader,
        return_index=True,
        return_y=True,
        trainer_kwargs={
            "accelerator": "auto",
            "devices": 1,
            "enable_progress_bar": False,
            "logger": False,
            "enable_model_summary": False,
        },
    )
    y_pred = out.output.detach().cpu().numpy().reshape(-1)
    y_true_t = out.y[0] if isinstance(out.y, (tuple, list)) else out.y
    y_true = y_true_t.detach().cpu().numpy().reshape(-1)
    idx = out.index.reset_index(drop=True)

    fitted = pd.DataFrame({
        GROUP_ID: idx[GROUP_ID].astype(str).values,
        "time_idx": idx["time_idx"].astype(int).values,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    fitted["file_year"] = time_idx_to_year(fitted["time_idx"].values, min_year)
    return fitted


def autoregressive_predict(
    training_ds: TimeSeriesDataSet,
    model: TemporalFusionTransformer,
    bridge_df: pd.DataFrame,
    n_steps: int,
    min_year: int,
    target_col: str = "deck_cond",
) -> pd.DataFrame:
    """Predict n_steps ahead for ONE bridge by feeding each prediction back as
    if it were observed. ADT and ADTT% are held constant at the last observed
    value (we have no future covariate forecast). Returns DataFrame with
    columns (file_year, y_pred)."""
    if n_steps < 1:
        return pd.DataFrame(columns=["file_year", "y_pred"])

    df = bridge_df.sort_values("time_idx").reset_index(drop=True).copy()
    year_built = float(df["year_built"].iloc[-1])

    last_adt = float(df["adt"].iloc[-1])
    last_adtt = float(df["adtt_pct"].iloc[-1])
    last_year_recon = df["year_recon"].iloc[-1]
    if pd.isna(last_year_recon) or float(last_year_recon) <= 0:
        last_year_recon = None
    else:
        last_year_recon = float(last_year_recon)

    results = []
    for step in range(1, n_steps + 1):
        new_year = int(df["file_year"].max()) + 1
        new_time_idx = int(df["time_idx"].max()) + 1
        new_age = new_year - year_built
        new_ysr = (new_year - last_year_recon) if last_year_recon is not None else new_age

        # Build a 1-row DataFrame that mirrors df's dtypes. Naively appending
        # df.iloc[-1].copy() via .to_frame().T loses the original dtypes
        # (the Series goes through object dtype during transpose), which makes
        # pytorch-forecasting reject the resulting DataFrame with
        # "Timeseries index should be of type integer". We instead construct
        # the new row column-by-column and restore each dtype explicitly.
        overrides = {
            "file_year": new_year,
            "time_idx": new_time_idx,
            "age": new_age,
            "years_since_recon": new_ysr,
            "adt": last_adt,
            "adtt_pct": last_adtt,
            target_col: float(df[target_col].iloc[-1]),
        }
        new_row_data = {
            col: [overrides[col] if col in overrides else df[col].iloc[-1]]
            for col in df.columns
        }
        new_row_df = pd.DataFrame(new_row_data)
        for col in df.columns:
            dt = df[col].dtype
            if isinstance(dt, pd.CategoricalDtype):
                new_row_df[col] = pd.Categorical(
                    new_row_df[col],
                    categories=dt.categories,
                    ordered=dt.ordered,
                )
            else:
                new_row_df[col] = new_row_df[col].astype(dt)
        df = pd.concat([df, new_row_df], ignore_index=True)
        if not pd.api.types.is_integer_dtype(df["time_idx"]):
            raise TypeError(
                f"time_idx dtype became {df['time_idx'].dtype} after concat; "
                "expected integer. Bug in dtype-preservation logic."
            )

        pred_ds = TimeSeriesDataSet.from_dataset(
            training_ds, df,
            predict=True, stop_randomization=True,
        )
        loader = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        out = model.predict(
            loader,
            trainer_kwargs={
                "accelerator": "auto",
                "devices": 1,
                "enable_progress_bar": False,
                "logger": False,
                "enable_model_summary": False,
            },
        )
        # `out` is a tensor in prediction mode
        next_val = float(np.asarray(out.detach().cpu()).reshape(-1)[0])

        # Replace the placeholder deck_cond with the predicted value so the
        # next iteration's encoder sees it.
        df.iloc[-1, df.columns.get_loc(target_col)] = next_val
        results.append({"file_year": new_year, "y_pred": next_val})

    return pd.DataFrame(results)


def find_similar_bridges(
    df: pd.DataFrame, target_bridge_id: str, n: int = 3
) -> pd.DataFrame:
    """Tier 1: same main_material + main_design. Tier 2 fallback: nearest in
    static-feature space across the entire fleet."""
    target_rows = df[df[GROUP_ID] == target_bridge_id]
    if target_rows.empty:
        raise ValueError(f"Bridge {target_bridge_id!r} not in dataset.")
    target_first = target_rows.iloc[0]
    target_mat = target_first["main_material"]
    target_design = target_first["main_design"]

    # One row per bridge (statics are constant per bridge after dataprep).
    per_bridge = (
        df.sort_values("time_idx")
          .groupby(GROUP_ID, observed=True)
          .first()
          .reset_index()
    )
    per_bridge = per_bridge[per_bridge[GROUP_ID] != target_bridge_id].copy()

    # Tier 1: exact match on material + design.
    tier1 = per_bridge[
        (per_bridge["main_material"] == target_mat)
        & (per_bridge["main_design"] == target_design)
    ].copy()
    tier1["_tier"] = "exact (43A + 43B match)"
    chosen = tier1.head(n).copy()

    if len(chosen) < n:
        # Tier 2: static-feature k-NN over the entire fleet (whatever's left
        # after excluding bridges already in `chosen`).
        feat_cols = [c for c in STATIC_REALS if c in per_bridge.columns]
        remaining = per_bridge[~per_bridge[GROUP_ID].isin(set(chosen[GROUP_ID]))].copy()
        target_vec = target_first[feat_cols].astype(float).values
        bridges_vec = remaining[feat_cols].astype(float).values
        means = bridges_vec.mean(axis=0)
        stds = bridges_vec.std(axis=0)
        stds[stds == 0] = 1.0
        tgt_n = (target_vec - means) / stds
        brs_n = (bridges_vec - means) / stds
        dists = np.linalg.norm(brs_n - tgt_n, axis=1)
        remaining = remaining.assign(_dist=dists).sort_values("_dist")
        remaining["_tier"] = "nearest static-feature"
        need = n - len(chosen)
        chosen = pd.concat([chosen, remaining.head(need)], ignore_index=True)

    chosen = chosen.head(n).reset_index(drop=True)
    return chosen


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
class BridgePredictorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("NBI Bridge Deck Condition Predictor")
        self.root.geometry("1200x950")

        # Status label up top so we can show "loading" before backend is ready.
        self.status_var = tk.StringVar(value="Loading model and data ...")
        status = ttk.Label(root, textvariable=self.status_var, foreground="grey")
        status.pack(anchor="w", padx=10, pady=(8, 0))
        self.root.update()

        # Block: load backend (a few seconds).
        # Multi-target support: per-target state is cached in self._target_state
        # and the "current" target's attributes (self.df, self.model, etc.) are
        # swapped in by _switch_to_target. Default target is deck_cond.
        self._target_state: dict = {}
        try:
            self.current_target = "deck_cond"
            self._switch_to_target("deck_cond")
            # Initial-only proof-of-concept model (optional — None if missing).
            try:
                self.initial_only_metadata = iob.load_metadata()
                self.initial_only_model = iob.load_model(self.initial_only_metadata)
                print(f"Loaded Initial-only model from "
                      f"{iob.MODEL_PATH.name}")
            except FileNotFoundError as iio_exc:
                self.initial_only_metadata = None
                self.initial_only_model = None
                print(f"Initial-only model not found ({iio_exc}); "
                      "that dropdown option will be greyed out.")
            # Confidence-interval quantiles (optional — only present after the
            # user has run compute_conformal_quantiles_0619.py on Windows).
            import json
            if CI_QUANTILES_JSON.exists():
                self.ci_quantiles = json.loads(CI_QUANTILES_JSON.read_text())
                print(f"Loaded CI quantiles from {CI_QUANTILES_JSON}")
            else:
                self.ci_quantiles = None
                print(f"CI quantiles file {CI_QUANTILES_JSON} not found; "
                      "fan-chart bands disabled. Run "
                      "compute_conformal_quantiles_0619.py to enable.")
        except Exception as exc:
            messagebox.showerror("Startup error", f"Could not load backend:\n\n{exc}")
            self.status_var.set(f"Startup failed: {exc}")
            return

        n_bridges = self.df[GROUP_ID].nunique()
        self.status_var.set(
            f"Ready - {n_bridges:,} bridges loaded, "
            f"device: {'GPU' if torch.cuda.is_available() else 'CPU'}"
        )

        self._build_ui()

    # ---------- layout ----------
    def _build_ui(self) -> None:
        title = ttk.Label(
            self.root,
            text="NBI Bridge Deck Condition Predictor",
            font=("Helvetica", 16, "bold"),
        )
        title.pack(pady=(8, 4))

        # Input form
        form = ttk.Frame(self.root)
        form.pack(pady=8)

        ttk.Label(form, text="Bridge ID:").grid(row=0, column=0, sticky="e", padx=4, pady=4)
        self.bridge_id_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.bridge_id_var, width=22).grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(form, text="Model:").grid(row=0, column=2, sticky="e", padx=(20, 4), pady=4)
        self.model_var = tk.StringVar(value="TFT")
        ttk.Combobox(
            form, textvariable=self.model_var,
            values=[
                "TFT", "Global XGBoost", "Dedicated XGBoost (Item 43A)",
                "Initial-only model",
            ],
            state="readonly", width=28,
        ).grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(form, text="Target:").grid(row=1, column=0, sticky="e", padx=4, pady=4)
        self.target_var = tk.StringVar(value="Deck Condition (Item 58)")
        target_values = [spec["label"] for spec in TARGET_SPECS.values()]
        target_combo = ttk.Combobox(
            form, textvariable=self.target_var,
            values=target_values, state="readonly", width=28,
        )
        target_combo.grid(row=1, column=1, padx=4, pady=4)
        target_combo.bind("<<ComboboxSelected>>", self._on_target_changed)

        ttk.Label(form, text="Prediction steps:").grid(row=1, column=2, sticky="e", padx=(20, 4), pady=4)
        self.n_steps_var = tk.IntVar(value=1)
        ttk.Spinbox(
            form, from_=1, to=10, textvariable=self.n_steps_var, width=6,
        ).grid(row=1, column=3, padx=4, pady=4)

        btn_row = ttk.Frame(self.root)
        btn_row.pack(pady=8)
        self.predict_btn = ttk.Button(btn_row, text="Predict", command=self.on_predict)
        self.predict_btn.pack(side="left", padx=(0, 8))
        self.interpret_btn = ttk.Button(
            btn_row, text="Model interpretation", command=self.on_interpret,
        )
        self.interpret_btn.pack(side="left", padx=(0, 8))
        self.data_explorer_btn = ttk.Button(
            btn_row, text="Data explorer", command=self.on_data_explorer,
        )
        self.data_explorer_btn.pack(side="left")

        # Results area: scrollable Canvas with an inner Frame. All render code
        # keeps using self.results_frame as the parent for new widgets; the
        # canvas + scrollbar are wired only here.
        results_outer = ttk.Frame(self.root)
        results_outer.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        self._results_canvas = tk.Canvas(results_outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            results_outer, orient="vertical", command=self._results_canvas.yview,
        )
        self._results_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._results_canvas.pack(side="left", fill="both", expand=True)

        self.results_frame = ttk.Frame(self._results_canvas)
        self._canvas_window = self._results_canvas.create_window(
            (0, 0), window=self.results_frame, anchor="nw",
        )

        # Stretch the inner frame to match the canvas width so child widgets
        # using fill="x" actually fill the visible area.
        def _on_canvas_resize(event):
            self._results_canvas.itemconfig(self._canvas_window, width=event.width)
        self._results_canvas.bind("<Configure>", _on_canvas_resize)

        # Recompute scrollregion any time the inner content's size changes.
        def _on_frame_resize(event):
            self._results_canvas.configure(
                scrollregion=self._results_canvas.bbox("all"),
            )
        self.results_frame.bind("<Configure>", _on_frame_resize)

        # Mousewheel scrolling. Bind globally only while the pointer is over
        # the canvas, so wheel events outside don't get hijacked.
        def _on_mousewheel(event):
            delta = event.delta
            if delta == 0:           # Linux: Button-4 (up), Button-5 (down)
                delta = -120 if event.num == 5 else 120
            self._results_canvas.yview_scroll(int(-delta / 120), "units")

        def _bind_wheel(_event):
            self._results_canvas.bind_all("<MouseWheel>", _on_mousewheel)
            self._results_canvas.bind_all("<Button-4>", _on_mousewheel)
            self._results_canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_wheel(_event):
            self._results_canvas.unbind_all("<MouseWheel>")
            self._results_canvas.unbind_all("<Button-4>")
            self._results_canvas.unbind_all("<Button-5>")

        self._results_canvas.bind("<Enter>", _bind_wheel)
        self._results_canvas.bind("<Leave>", _unbind_wheel)

    # ---------- predict ----------
    def on_predict(self) -> None:
        bridge_id = self.bridge_id_var.get().strip()
        if not bridge_id:
            messagebox.showerror("Missing input", "Please enter a Bridge ID.")
            return

        # Clear previous results
        for w in self.results_frame.winfo_children():
            w.destroy()

        try:
            n_steps = int(self.n_steps_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Bad input", "Prediction steps must be an integer 1..10.")
            return
        if not (1 <= n_steps <= 10):
            messagebox.showerror("Bad input", "Prediction steps must be between 1 and 10.")
            return

        # Find the bridge
        bridge_df = self.df[self.df[GROUP_ID] == bridge_id].copy()
        if bridge_df.empty:
            messagebox.showerror(
                "Bridge not found",
                f"Bridge ID {bridge_id!r} is not in the dataset. "
                "Try one from outputs/nbi_tft_long_0503.pkl.",
            )
            return
        bridge_df = bridge_df.sort_values("time_idx").reset_index(drop=True)

        self.status_var.set("Predicting ...")
        self.predict_btn.config(state="disabled")
        self.root.update()

        try:
            # Find similar bridges (3 of them) so we can batch the fitted-predict call.
            similar = find_similar_bridges(self.df, bridge_id, n=3)
            similar_ids = list(similar[GROUP_ID].astype(str))
            all_ids = [bridge_id] + similar_ids
            all_df = self.df[self.df[GROUP_ID].isin(all_ids)].copy()

            # 1) fitted predictions for the target + each similar bridge.
            #    2) future predictions for the target.
            #    Dispatch based on the Model dropdown.
            model_choice = self.model_var.get()
            if model_choice == "TFT":
                fitted_all = compute_fitted_for_bridges(
                    self.training_ds, self.model, all_df, self.min_year,
                )
                if self.model is None:
                    raise RuntimeError(
                        f"No TFT checkpoint loaded for target {self.current_target!r}. "
                        "Train it first."
                    )
                predicted = autoregressive_predict(
                    self.training_ds, self.model, bridge_df, n_steps, self.min_year,
                    target_col=self.current_target,
                )
            elif model_choice == "Global XGBoost":
                if self.xgb_global is None:
                    raise RuntimeError(
                        f"No XGBoost model loaded for target {self.current_target!r}. "
                        "Train it first."
                    )
                fitted_all = xb.compute_fitted(self.xgb_global, all_df, self.xgb_metadata)
                predicted = xb.predict_future(self.xgb_global, bridge_df, n_steps, self.xgb_metadata)
            elif model_choice == "Dedicated XGBoost (Item 43A)":
                if self.xgb_global is None or not self.xgb_dedicated_43A:
                    raise RuntimeError(
                        f"No dedicated XGBoost ensemble loaded for target "
                        f"{self.current_target!r}. Train it first."
                    )
                fitted_all = xb.compute_fitted_dispatched(
                    self.xgb_global, self.xgb_dedicated_43A, self.xgb_dedicated_split,
                    all_df, self.xgb_metadata,
                )
                predicted = xb.predict_future_dispatched(
                    self.xgb_global, self.xgb_dedicated_43A, self.xgb_dedicated_split,
                    bridge_df, n_steps, self.xgb_metadata,
                )
            elif model_choice == "Initial-only model":
                if self.current_target != "deck_cond":
                    raise RuntimeError(
                        "Initial-only model is only trained for deck_cond. "
                        "Switch the Target dropdown to 'Deck Condition (Item 58)'."
                    )
                if self.initial_only_model is None:
                    raise RuntimeError(
                        "Initial-only model not loaded. Run "
                        "train_initial_only_0619.py to create it."
                    )
                fitted_all = iob.compute_fitted(
                    self.initial_only_model, all_df, self.initial_only_metadata,
                )
                predicted = iob.predict_future(
                    self.initial_only_model, bridge_df, n_steps,
                    self.initial_only_metadata,
                )
            else:
                raise ValueError(f"Unknown model choice: {model_choice!r}")

            target_fitted = fitted_all[fitted_all[GROUP_ID] == bridge_id].sort_values("file_year")
            similar_fitted = {
                sb: fitted_all[fitted_all[GROUP_ID] == sb].sort_values("file_year")
                for sb in similar_ids
            }

            # 3) compute CI fan-chart bands (None if quantile file not loaded)
            ci_bands = self._compute_ci_bands(predicted, model_choice, bridge_df)

            # 4) draw
            self._render_results(
                bridge_id=bridge_id,
                bridge_df=bridge_df,
                target_fitted=target_fitted,
                predicted=predicted,
                similar=similar,
                similar_fitted=similar_fitted,
                ci_bands=ci_bands,
            )
            self.status_var.set(f"Done - {bridge_id}")

        except Exception as exc:
            messagebox.showerror(
                "Prediction failed",
                f"Could not generate predictions for {bridge_id}:\n\n{exc}",
            )
            self.status_var.set(f"Error: {exc}")

        finally:
            self.predict_btn.config(state="normal")

    # ---------- target switching ----------
    def _load_target_state(self, target_name: str) -> dict:
        """Lazy-load all data + models needed to predict for a given target.
        Cached so subsequent calls for the same target are instant."""
        if target_name in self._target_state:
            return self._target_state[target_name]
        if target_name not in TARGET_SPECS:
            raise ValueError(f"Unknown target: {target_name!r}")
        spec = TARGET_SPECS[target_name]
        print(f"Loading state for target={target_name!r}...")

        # Long-format dataframe
        if not spec["pickle"].exists():
            raise FileNotFoundError(
                f"{spec['pickle']} not found. Run multi_target_dataprep_0619.py "
                f"or initial_only_dataprep_0619.py first."
            )
        df = pd.read_pickle(spec["pickle"])

        # Training dataset (uses the per-target target column!)
        train_df = df[df["split"] == "train"].copy()
        cat_encoders = {col: NaNLabelEncoder(add_nan=True)
                        for col in STATIC_CATEGORICALS}
        training_ds = TimeSeriesDataSet(
            train_df,
            time_idx="time_idx",
            target=target_name,
            group_ids=[GROUP_ID],
            min_encoder_length=MIN_ENCODER_LENGTH,
            max_encoder_length=MAX_ENCODER_LENGTH,
            min_prediction_length=MIN_PREDICTION_LENGTH,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            static_categoricals=STATIC_CATEGORICALS,
            static_reals=STATIC_REALS,
            time_varying_known_reals=["time_idx"] + TIME_VARYING_KNOWN_REALS,
            time_varying_unknown_reals=["adt", "adtt_pct", target_name],
            target_normalizer=EncoderNormalizer(),
            categorical_encoders=cat_encoders,
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
        )

        # TFT checkpoint (latest in the target's checkpoint dir)
        tft_model = None
        if spec["tft_checkpoint_dir"].is_dir():
            ckpts = sorted(spec["tft_checkpoint_dir"].glob("*.ckpt"),
                           key=lambda p: p.stat().st_mtime)
            if ckpts:
                ckpt_path = ckpts[-1]
                print(f"  loading TFT checkpoint {ckpt_path.name}")
                tft_model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt_path))
                tft_model.eval()
        if tft_model is None:
            print(f"  no TFT checkpoint found for {target_name}; "
                  "TFT option will fail if selected.")

        # XGBoost metadata + models
        xgb_metadata = None
        xgb_global = None
        xgb_dedicated_43A = None
        xgb_dedicated_split = None
        if spec["xgb_metadata"].exists():
            import json
            xgb_metadata = json.loads(spec["xgb_metadata"].read_text())
            # Resolve relative paths in metadata against the metadata's own dir
            models_dir = spec["xgb_metadata"].parent / xgb_metadata.get("models_dir", "")
            from xgboost import XGBRegressor
            xgb_global = XGBRegressor()
            xgb_global.load_model(str(models_dir / xgb_metadata["global_model"]))
            ded = xgb_metadata.get("dedicated", {}).get("43A")
            if ded:
                xgb_dedicated_split = ded["split_column"]
                xgb_dedicated_43A = {}
                for stratum, fname in ded["models"].items():
                    m = XGBRegressor()
                    m.load_model(str(models_dir / fname))
                    xgb_dedicated_43A[str(stratum)] = m

        min_year = int(df["file_year"].min())
        state = {
            "df": df,
            "training_ds": training_ds,
            "tft_model": tft_model,
            "xgb_metadata": xgb_metadata,
            "xgb_global": xgb_global,
            "xgb_dedicated_43A": xgb_dedicated_43A or {},
            "xgb_dedicated_split": xgb_dedicated_split or "main_material",
            "min_year": min_year,
        }
        self._target_state[target_name] = state
        return state

    def _switch_to_target(self, target_name: str) -> None:
        """Make the named target the active one. Lazy-loads on first switch."""
        state = self._load_target_state(target_name)
        self.df = state["df"]
        self.training_ds = state["training_ds"]
        self.model = state["tft_model"]
        self.xgb_metadata = state["xgb_metadata"]
        self.xgb_global = state["xgb_global"]
        self.xgb_dedicated_43A = state["xgb_dedicated_43A"]
        self.xgb_dedicated_split = state["xgb_dedicated_split"]
        self.min_year = state["min_year"]
        self.current_target = target_name
        # Update y-axis label string for the next render
        self.current_target_axis_label = TARGET_SPECS[target_name]["axis_label"]
        print(f"Target switched to {target_name!r}")

    def _on_target_changed(self, _event=None) -> None:
        label = self.target_var.get()
        name = TARGET_LABEL_TO_NAME.get(label, "deck_cond")
        if name == self.current_target:
            return
        try:
            self._switch_to_target(name)
            self.status_var.set(
                f"Target: {label}. Bridge universe: "
                f"{self.df[GROUP_ID].nunique():,} bridges."
            )
        except Exception as exc:
            messagebox.showerror(
                "Target switch failed",
                f"Could not switch to target {label!r}:\n\n{exc}",
            )

    # ---------- data explorer ----------
    def on_data_explorer(self) -> None:
        """Open the Data Explorer popup for the currently-entered bridge."""
        bridge_id = self.bridge_id_var.get().strip()
        if not bridge_id:
            messagebox.showerror("Missing input", "Please enter a Bridge ID.")
            return
        bridge_df = self.df[self.df[GROUP_ID] == bridge_id].copy()
        if bridge_df.empty:
            messagebox.showerror(
                "Bridge not found",
                f"Bridge ID {bridge_id!r} is not in the dataset.",
            )
            return
        try:
            se.open_stats_explorer(self.root, self.df, bridge_id, bridge_df)
        except Exception as exc:
            messagebox.showerror(
                "Data Explorer failed",
                f"Could not open the explorer:\n\n{exc}",
            )

    # ---------- confidence intervals ----------
    def _compute_ci_bands(self, predicted, model_choice, bridge_df):
        """Look up per-horizon quantiles for the selected model and turn each
        future step's point prediction into a 6-value fan-band row.
        Returns dict with keys file_year + q05/q125/q25/q75/q875/q95, all
        clipped to [0, 9]. Returns None if no quantiles are loaded or the
        predicted DataFrame is empty.
        """
        if not self.ci_quantiles or len(predicted) == 0:
            return None
        # Initial-only is an experimental POC; per design no CI bands.
        if model_choice == "Initial-only model":
            return None

        # Dispatch on model_choice.
        if model_choice == "Dedicated XGBoost (Item 43A)":
            table = self.ci_quantiles.get(model_choice, {})
            if not isinstance(table, dict) or "default" not in table:
                return None
            mat = str(bridge_df["main_material"].iloc[-1])
            qt = table.get("by_stratum", {}).get(mat) or table.get("default", {})
        else:
            qt = self.ci_quantiles.get(model_choice, {})
        if not qt:
            return None

        available_h = sorted(int(k) for k in qt.keys()
                             if str(k).lstrip("-").isdigit())
        if not available_h:
            return None

        years = predicted["file_year"].astype(int).values
        y_pred = predicted["y_pred"].astype(float).values
        keys = ("q05", "q125", "q25", "q75", "q875", "q95")
        bands = {k: [] for k in keys}
        for i in range(len(predicted)):
            h = i + 1
            h_key = str(h) if str(h) in qt else str(min(available_h, key=lambda x: abs(x - h)))
            qs = qt[h_key]
            for k in keys:
                bands[k].append(float(y_pred[i]) + float(qs[k]))
        # Clip to [0, 9] for display so the bands don't run off the rating scale.
        for k in keys:
            bands[k] = list(np.clip(bands[k], 0.0, 9.0))
        return {"file_year": years.tolist(), **bands}

    # ---------- model interpretation ----------
    def on_interpret(self) -> None:
        """Open the interpretation popup for the currently-selected model."""
        bridge_id = self.bridge_id_var.get().strip()
        if not bridge_id:
            messagebox.showerror("Missing input", "Please enter a Bridge ID.")
            return
        bridge_df = self.df[self.df[GROUP_ID] == bridge_id].copy()
        if bridge_df.empty:
            messagebox.showerror(
                "Bridge not found",
                f"Bridge ID {bridge_id!r} is not in the dataset.",
            )
            return
        bridge_df = bridge_df.sort_values("time_idx").reset_index(drop=True)

        model_choice = self.model_var.get()
        try:
            if model_choice == "TFT":
                train_df = self.df[self.df["split"] == "train"]
                mi.open_tft_interpretation(
                    self.root, self.model, self.training_ds, bridge_df, bridge_id,
                    train_df,
                )
            elif model_choice == "Global XGBoost":
                mi.open_xgb_interpretation(
                    self.root, self.xgb_global, self.xgb_metadata, bridge_df,
                    "Global XGBoost", bridge_id,
                )
            elif model_choice == "Dedicated XGBoost (Item 43A)":
                mat = str(bridge_df["main_material"].iloc[-1])
                model = self.xgb_dedicated_43A.get(mat, self.xgb_global)
                label = (f"Dedicated XGBoost (Item 43A = {mat})"
                         if mat in self.xgb_dedicated_43A
                         else f"Global XGBoost (no dedicated model for material {mat!r})")
                mi.open_xgb_interpretation(
                    self.root, model, self.xgb_metadata, bridge_df,
                    label, bridge_id,
                )
            elif model_choice == "Initial-only model":
                if self.initial_only_model is None:
                    raise RuntimeError(
                        "Initial-only model not loaded."
                    )
                mi.open_xgb_interpretation(
                    self.root, self.initial_only_model, self.initial_only_metadata,
                    bridge_df, "Initial-only XGBoost", bridge_id,
                )
            else:
                raise ValueError(f"Unknown model choice: {model_choice!r}")
        except Exception as exc:
            messagebox.showerror(
                "Interpretation failed",
                f"Could not generate interpretation:\n\n{exc}",
            )

    # ---------- rendering ----------
    def _render_results(
        self,
        bridge_id: str,
        bridge_df: pd.DataFrame,
        target_fitted: pd.DataFrame,
        predicted: pd.DataFrame,
        similar: pd.DataFrame,
        similar_fitted: dict,
        ci_bands: dict | None = None,
    ) -> None:
        # Main chart
        fig = Figure(figsize=(10, 4.5), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(
            bridge_df["file_year"], bridge_df[self.current_target],
            marker="o", linewidth=1.8, color="C0", label="historical",
        )
        ax.plot(
            target_fitted["file_year"], target_fitted["y_pred"],
            linestyle="--", linewidth=1.6, color="C1", label="fitted",
        )
        if len(predicted) > 0:
            # connect last historical to first predicted with a thin dashed line
            ax.plot(
                [bridge_df["file_year"].iloc[-1], predicted["file_year"].iloc[0]],
                [bridge_df[self.current_target].iloc[-1], predicted["y_pred"].iloc[0]],
                linestyle="--", linewidth=1.0, color="C3", alpha=0.4,
            )
            # CI rendering: vertical "candle" bars + polygon fan (≥2 points)
            if ci_bands is not None and len(ci_bands.get("file_year", [])) > 0:
                yrs = np.asarray(ci_bands["file_year"], dtype=float)
                q05  = np.asarray(ci_bands["q05"],  dtype=float).copy()
                q125 = np.asarray(ci_bands["q125"], dtype=float).copy()
                q25  = np.asarray(ci_bands["q25"],  dtype=float).copy()
                q75  = np.asarray(ci_bands["q75"],  dtype=float).copy()
                q875 = np.asarray(ci_bands["q875"], dtype=float).copy()
                q95  = np.asarray(ci_bands["q95"],  dtype=float).copy()
                y_pred = np.asarray(predicted["y_pred"].values, dtype=float)
                MIN_90 = 0.45
                MIN_75 = 0.30
                MIN_50 = 0.18
                def _expand(lo, hi, center, min_half):
                    half = (hi - lo) / 2.0
                    if half >= min_half:
                        return lo, hi
                    return center - min_half, center + min_half
                for i in range(len(yrs)):
                    q05[i],  q95[i]  = _expand(q05[i],  q95[i],  y_pred[i], MIN_90)
                    q125[i], q875[i] = _expand(q125[i], q875[i], y_pred[i], MIN_75)
                    q25[i],  q75[i]  = _expand(q25[i],  q75[i],  y_pred[i], MIN_50)
                for arr in (q05, q125, q25, q75, q875, q95):
                    np.clip(arr, 0.0, 9.0, out=arr)
                if len(yrs) >= 2:
                    ax.fill_between(yrs, q05,  q95,  color="C3", alpha=0.12, lw=0)
                    ax.fill_between(yrs, q125, q875, color="C3", alpha=0.22, lw=0)
                    ax.fill_between(yrs, q25,  q75,  color="C3", alpha=0.36, lw=0)
                for i, year in enumerate(yrs):
                    lab_90 = "90% CI" if i == 0 else None
                    lab_75 = "75% CI" if i == 0 else None
                    lab_50 = "50% CI" if i == 0 else None
                    ax.plot([year, year], [q05[i],  q95[i]],
                            color="C3", alpha=0.30, lw=2.5,
                            solid_capstyle="round", label=lab_90)
                    ax.plot([year, year], [q125[i], q875[i]],
                            color="C3", alpha=0.55, lw=6.0,
                            solid_capstyle="round", label=lab_75)
                    ax.plot([year, year], [q25[i],  q75[i]],
                            color="C3", alpha=0.80, lw=10.0,
                            solid_capstyle="round", label=lab_50)
            ax.plot(
                predicted["file_year"], predicted["y_pred"],
                marker="o", linestyle="--", linewidth=1.8, color="C3", label="predicted",
            )
        ax.set_xlabel("Year")
        ax.set_ylabel(getattr(self, "current_target_axis_label", "Deck condition (0-9)"))
        ax.set_title(f"Bridge {bridge_id}: {self.current_target.replace('_', ' ').title()} Forecast")
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
        ax.set_ylim(0, 9.5)

        canvas = FigureCanvasTkAgg(fig, master=self.results_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", padx=0, pady=(0, 4))

        # Fitting performance line
        if len(target_fitted) > 0:
            mae = mean_absolute_error(target_fitted["y_true"], target_fitted["y_pred"])
            rmse = np.sqrt(mean_squared_error(target_fitted["y_true"], target_fitted["y_pred"]))
            r2 = r2_score(target_fitted["y_true"], target_fitted["y_pred"]) if len(target_fitted) > 1 else float("nan")
            perf_text = (
                f"Fitting performance (fitted vs actual past years, n={len(target_fitted)}):  "
                f"MAE = {mae:.4f}    RMSE = {rmse:.4f}    R² = {r2:.4f}"
            )
        else:
            perf_text = "Fitting performance: insufficient history for fitted predictions."
        ttk.Label(self.results_frame, text=perf_text, font=("Helvetica", 11)).pack(
            anchor="w", padx=4, pady=(2, 8)
        )

        # Bridge DNA
        dna_panel = dna.render_dna_panel(self.results_frame, bridge_df)
        dna_panel.pack(anchor="w", fill="x", padx=4, pady=(2, 8))

        # Similar bridges
        target_first = bridge_df.iloc[0]
        target_mat = str(target_first["main_material"])
        target_design = str(target_first["main_design"])
        header_text = (
            f"Similar bridges  (Tier 1 = same Item 43A '{target_mat}' + Item 43B '{target_design}'; "
            f"Tier 2 = nearest in static-feature space):"
        )
        ttk.Label(
            self.results_frame, text=header_text, font=("Helvetica", 11, "bold")
        ).pack(anchor="w", padx=4, pady=(4, 4))

        similar_frame = ttk.Frame(self.results_frame)
        similar_frame.pack(fill="x")

        for i, row in similar.iterrows():
            sb_id = str(row[GROUP_ID])
            tier = row.get("_tier", "")
            sb_df = self.df[self.df[GROUP_ID] == sb_id].sort_values("file_year")
            sb_fit = similar_fitted.get(sb_id, pd.DataFrame(columns=["y_true", "y_pred"]))

            if len(sb_fit) > 0:
                sb_mae = mean_absolute_error(sb_fit["y_true"], sb_fit["y_pred"])
                mae_str = f"fit MAE: {sb_mae:.3f}"
            else:
                mae_str = "fit MAE: n/a"

            mini_fig = Figure(figsize=(4.0, 2.2), dpi=90)
            mini_ax = mini_fig.add_subplot(111)
            mini_ax.plot(
                sb_df["file_year"], sb_df[self.current_target],
                marker="o", markersize=3, linewidth=1.0, color="C0",
            )
            mini_ax.set_title(f"Bridge {sb_id}\n{tier} - {mae_str}", fontsize=9)
            mini_ax.set_xlabel("Year", fontsize=8)
            mini_ax.set_ylabel("Cond.", fontsize=8)
            mini_ax.tick_params(labelsize=7)
            mini_ax.set_ylim(0, 9.5)
            mini_ax.grid(alpha=0.3)
            mini_fig.tight_layout()

            mini_canvas = FigureCanvasTkAgg(mini_fig, master=similar_frame)
            mini_canvas.draw()
            mini_canvas.get_tk_widget().grid(row=0, column=i, padx=5, pady=2, sticky="nsew")
            similar_frame.grid_columnconfigure(i, weight=1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    root = tk.Tk()
    BridgePredictorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
