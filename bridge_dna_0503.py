"""
bridge_dna_0503.py

Bridge DNA panel for bridge_predictor_app_0503.py.

Renders a decoded "Bridge DNA" block for one bridge -- the static categorical
NBI fields translated from FHWA codes into human-readable names, plus the
key numeric statics. The point is to let DOT immediately see *what kind of
bridge* the model is predicting on, without having to look up Item codes.

The decoder dictionaries follow the FHWA Recording and Coding Guide
(FHWA-PD-96-001) plus a few NJ-specific extensions ('_MISSING', 'T', 'U').
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pandas as pd


# ---------------------------------------------------------------------------
# Decoder maps (FHWA Recording & Coding Guide)
# ---------------------------------------------------------------------------
_OWNER_CODES = {
    "01": "State Highway Agency",
    "02": "County Highway Agency",
    "03": "Town/Township Highway Agency",
    "04": "City/Municipal Highway Agency",
    "11": "State Park/Forest/Reservation",
    "12": "Local Park/Forest/Reservation",
    "21": "Other State Agencies",
    "25": "Other Local Agencies",
    "26": "Private (other than railroad)",
    "27": "Railroad",
    "31": "State Toll Authority",
    "32": "Local Toll Authority",
    "60": "Other Federal Agencies",
    "61": "Indian Tribal Government",
    "62": "Bureau of Indian Affairs",
    "63": "Bureau of Fish and Wildlife",
    "64": "U.S. Forest Service",
    "66": "National Park Service",
    "67": "Tennessee Valley Authority",
    "68": "Bureau of Land Management",
    "69": "Bureau of Reclamation",
    "70": "Corps of Engineers (Civil)",
    "71": "Corps of Engineers (Military)",
    "72": "Air Force",
    "73": "Navy/Marines",
    "74": "Army",
    "80": "Unknown",
}

LABEL_MAPS: dict[str, dict[str, str]] = {
    "main_material": {  # Item 43A
        "1": "Concrete",
        "2": "Concrete continuous",
        "3": "Steel",
        "4": "Steel continuous",
        "5": "Prestressed concrete",
        "6": "Prestressed concrete continuous",
        "7": "Wood or Timber",
        "8": "Masonry",
        "9": "Aluminum, Wrought Iron, or Cast Iron",
        "0": "Other",
    },
    "main_design": {  # Item 43B
        "01": "Slab",
        "02": "Stringer/Multi-beam or Girder",
        "03": "Girder and Floorbeam System",
        "04": "Tee Beam",
        "05": "Box Beam or Girders - Multiple",
        "06": "Box Beam or Girders - Single or Spread",
        "07": "Frame (except frame culverts)",
        "08": "Orthotropic",
        "09": "Truss - Deck",
        "10": "Truss - Thru",
        "11": "Arch - Deck",
        "12": "Arch - Thru",
        "13": "Suspension",
        "14": "Stayed Girder",
        "15": "Movable - Lift",
        "16": "Movable - Bascule",
        "17": "Movable - Swing",
        "18": "Tunnel",
        "19": "Culvert (includes frame culverts)",
        "20": "Mixed types",
        "21": "Segmental Box Girder",
        "22": "Channel Beam",
        "00": "Other",
    },
    "deck_struct_type": {  # Item 107
        "1": "Concrete Cast-in-Place",
        "2": "Concrete Precast Panels",
        "3": "Open Grating",
        "4": "Closed Grating",
        "5": "Steel plate (incl. orthotropic)",
        "6": "Corrugated Steel",
        "7": "Aluminum",
        "8": "Wood or Timber",
        "9": "Other",
        "N": "Not applicable (e.g., culvert)",
        "0": "Other",
    },
    "wearing_surface": {  # Item 108A
        "1": "Monolithic concrete",
        "2": "Integral concrete",
        "3": "Latex concrete or similar",
        "4": "Low slump concrete",
        "5": "Epoxy overlay",
        "6": "Bituminous",
        "7": "Wood or Timber",
        "8": "Gravel",
        "9": "Other",
        "0": "None",
        "N": "Not applicable",
    },
    "membrane": {  # Item 108B
        "0": "None",
        "1": "Built-up",
        "2": "Preformed Fabric",
        "3": "Epoxy",
        "8": "Unknown",
        "9": "Other",
        "N": "Not applicable",
    },
    "deck_protection": {  # Item 108C
        "0": "None",
        "1": "Epoxy Coated Reinforcing",
        "2": "Galvanized Reinforcing",
        "3": "Other Coated Reinforcing",
        "4": "Cathodic Protection",
        "6": "Polymer Impregnated",
        "7": "Internally Sealed",
        "8": "Unknown",
        "9": "Other",
        "N": "Not applicable",
    },
    "func_class": {  # Item 26
        "01": "Principal Arterial - Interstate (Rural)",
        "02": "Principal Arterial - Other (Rural)",
        "06": "Minor Arterial (Rural)",
        "07": "Major Collector (Rural)",
        "08": "Minor Collector (Rural)",
        "09": "Local (Rural)",
        "11": "Principal Arterial - Interstate (Urban)",
        "12": "Principal Arterial - Other Freeways/Expressways (Urban)",
        "14": "Other Principal Arterial (Urban)",
        "16": "Minor Arterial (Urban)",
        "17": "Collector (Urban)",
        "19": "Local (Urban)",
        "00": "Unclassified",
        "96": "(NJ-specific code)",
    },
    "owner":      _OWNER_CODES,
    "maint_resp": _OWNER_CODES,   # same code set as Owner
    "hwy_system": {  # Item 104
        "0": "Not on NHS",
        "1": "On the NHS",
    },
    "scour_critical": {  # Item 113
        "0": "Bridge has failed due to scour and is closed",
        "1": "Scour critical; field review confirms",
        "2": "Scour critical; preliminary review",
        "3": "Scour critical; calculations indicate",
        "4": "Stable for scour, but action recommended",
        "5": "Stable for scour; further review needed",
        "6": "Unknown foundations; stable in observed scour",
        "7": "Countermeasures have been installed",
        "8": "Stable for scour",
        "9": "Foundations on dry land",
        "N": "Not over waterway (no scour evaluation)",
        "T": "Tidal waters; scour evaluation pending",
        "U": "Unknown foundations; review pending",
    },
}


# ---------------------------------------------------------------------------
# Display ordering
# ---------------------------------------------------------------------------
# Categorical "DNA" fields, in the order they'll appear left-to-right /
# top-to-bottom in a 2-column grid.
CATEGORICAL_DISPLAY = [
    ("Material (Item 43A)",         "main_material"),
    ("Design (Item 43B)",           "main_design"),
    ("Deck structure (Item 107)",   "deck_struct_type"),
    ("Wearing surface (Item 108A)", "wearing_surface"),
    ("Membrane (Item 108B)",        "membrane"),
    ("Deck protection (Item 108C)", "deck_protection"),
    ("Functional class (Item 26)",  "func_class"),
    ("Owner (Item 22)",             "owner"),
    ("Maintenance resp (Item 21)",  "maint_resp"),
    ("Highway system (Item 104)",   "hwy_system"),
    ("Scour critical (Item 113)",   "scour_critical"),
]

# Numeric statics, in display order. The third tuple element is a Python
# format string applied to a float; the fourth is an optional unit suffix.
NUMERIC_DISPLAY = [
    ("Year built",        "year_built",         "{:.0f}",   ""),
    ("Age",               "age",                "{:.0f}",   " yrs"),
    ("Yrs since recon",   "years_since_recon",  "{:.0f}",   " yrs"),
    ("Structure length",  "struct_length",      "{:.1f}",   ""),
    ("Max span",          "max_span",           "{:.1f}",   ""),
    ("Spans, main unit",  "spans_main",         "{:.0f}",   ""),
    ("Spans, approach",   "spans_approach",     "{:.0f}",   ""),
    ("Deck width",        "deck_width",         "{:.1f}",   ""),
    ("Roadway width",     "roadway_width",      "{:.1f}",   ""),
    ("Approach width",    "approach_width",     "{:.1f}",   ""),
    ("Skew",              "skew",               "{:.0f}",   " deg"),
    ("Latest ADT",        "adt",                "{:,.0f}",  ""),
    ("ADTT (% trucks)",   "adtt_pct",           "{:.0f}",   "%"),
]


def decode_categorical(col: str, code: str) -> str:
    """Return human-readable decode for an FHWA code, or a clear placeholder."""
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return "(missing)"
    code_str = str(code).strip()
    if code_str == "" or code_str == "_MISSING":
        return "(missing)"
    return LABEL_MAPS.get(col, {}).get(code_str, "(unknown code)")


def _format_numeric(value, fmt: str, unit: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "(missing)"
    try:
        return fmt.format(float(value)) + unit
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
def render_dna_panel(parent: tk.Misc, bridge_df: pd.DataFrame) -> ttk.Frame:
    """Build (and return) a ttk.Frame containing the Bridge DNA section
    for the given bridge. Caller is responsible for packing/gridding the
    returned frame into the layout.
    """
    if bridge_df.empty:
        raise ValueError("bridge_df is empty; cannot render Bridge DNA.")

    # Statics are collapsed per-bridge in tft_dataprep_0503.py, so any row
    # is fine; we use the most-recent row for the time-varying fields (ADT,
    # ADTT%) so the panel shows the latest available snapshot.
    bridge = bridge_df.sort_values("time_idx").iloc[-1]

    container = ttk.Frame(parent)

    header = ttk.Label(
        container, text="Bridge DNA:", font=("Helvetica", 11, "bold"),
    )
    header.pack(anchor="w", pady=(2, 2))

    grid = ttk.Frame(container)
    grid.pack(fill="x", padx=10)

    # --- categorical block (2-column grid) --------------------------------
    n_cat = len(CATEGORICAL_DISPLAY)
    n_cat_rows = (n_cat + 1) // 2
    for i, (label, col) in enumerate(CATEGORICAL_DISPLAY):
        r, c = divmod(i, 2)
        raw = str(bridge[col]) if col in bridge.index else ""
        decoded = decode_categorical(col, raw)
        # Show the raw code AND the decode so DOT can cross-check against
        # the FHWA spec if they want.
        text = f"{label}:  {raw}  ({decoded})"
        ttk.Label(grid, text=text).grid(
            row=r, column=c, sticky="w", padx=(0, 24), pady=1,
        )

    # --- thin separator between categorical and numeric blocks ----------
    sep_row = n_cat_rows
    ttk.Separator(grid, orient="horizontal").grid(
        row=sep_row, column=0, columnspan=2, sticky="ew", pady=(6, 4),
    )

    # --- numeric block (2-column grid) -----------------------------------
    for i, (label, col, fmt, unit) in enumerate(NUMERIC_DISPLAY):
        r, c = divmod(i, 2)
        value = bridge[col] if col in bridge.index else None
        text = f"{label}:  {_format_numeric(value, fmt, unit)}"
        ttk.Label(grid, text=text).grid(
            row=sep_row + 1 + r, column=c, sticky="w", padx=(0, 24), pady=1,
        )

    return container
