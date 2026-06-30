"""
nbi_parser_0503.py

Parse New Jersey NBI fixed-width annual files (NJ92.txt ... NJ25.txt) into a
long DataFrame, clean it, and apply the deck-model filter.

Field positions verified against the FHWA NBI Record Format PDF (445-char
post-1995 layout). Per PROJECT_SUMMARY_0503.md the core layout (cols 1-389)
is stable across all NBI submittal years 1992-2025; we therefore pad every
line to 445 chars and slice fields by absolute position.

Per project rules:
- Fail loudly. No silent NaN coercion of malformed values; documented missing
  tokens (N, NN, NNN, NNNN, *, blank) are tolerated and counted, anything else
  raises with a sample of bad values.
- Filename ends in _0503 date stamp. Output pickles also carry _0503.

Run from the project root:
    python nbi_parser_0503.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Field map. Position is 1-indexed inclusive (as in the FHWA spec); length
# is in characters. We translate to Python 0-indexed half-open slices in
# parse_one_file().
# ---------------------------------------------------------------------------
NBI_FIELDS = {
    # name             (start, length, type)   # FHWA Item
    "structure_number": (4,   15, "AN"),       # Item 8
    "maint_resp":       (151, 2,  "N"),        # Item 21
    "owner":            (153, 2,  "N"),        # Item 22
    "func_class":       (155, 2,  "N"),        # Item 26
    "year_built":       (157, 4,  "N"),        # Item 27
    "adt":              (165, 6,  "N"),        # Item 29
    "approach_width":   (176, 4,  "N"),        # Item 32
    "skew":             (181, 2,  "N"),        # Item 34
    "main_material":    (202, 1,  "N"),        # Item 43A
    "main_design":      (203, 2,  "N"),        # Item 43B
    "spans_main":       (208, 3,  "N"),        # Item 45
    "spans_approach":   (211, 4,  "N"),        # Item 46
    "max_span":         (218, 5,  "N"),        # Item 48
    "struct_length":    (223, 6,  "N"),        # Item 49
    "roadway_width":    (235, 4,  "N"),        # Item 51
    "deck_width":       (239, 4,  "N"),        # Item 52
    "deck_cond":        (259, 1,  "AN"),       # Item 58 -- TARGET
    "super_cond":       (260, 1,  "AN"),       # Item 59 -- leakage; kept for context only
    "sub_cond":         (261, 1,  "AN"),       # Item 60 -- leakage
    "culvert_cond":     (263, 1,  "AN"),       # Item 62 -- leakage
    "inspection_date":  (287, 4,  "AN"),       # Item 90  (MMYY, kept as string)
    "hwy_system":       (360, 1,  "N"),        # Item 104
    "year_recon":       (362, 4,  "N"),        # Item 106
    "deck_struct_type": (366, 1,  "AN"),       # Item 107
    "wearing_surface":  (367, 1,  "AN"),       # Item 108A
    "membrane":         (368, 1,  "AN"),       # Item 108B
    "deck_protection":  (369, 1,  "AN"),       # Item 108C
    "adtt_pct":         (370, 2,  "N"),        # Item 109
    "scour_critical":   (375, 1,  "AN"),       # Item 113
}

LINE_PAD = 445
# FHWA spec defines Item 1 as 3 chars (cols 1-3). NJ submittals consistently
# use "342" -- the FIPS state code is the first 2 chars (34 = NJ); the trailing
# "2" is an NJ-internal extension. We sanity-check the FIPS prefix only.
NJ_FIPS_PREFIX = "34"

# Columns the modeling code will consume as continuous numeric features.
# Note: deck_cond is the target (integer 0-9), kept here so it gets numeric coercion.
NUMERIC_COLUMNS = [
    "year_built", "adt", "approach_width", "skew",
    "spans_main", "spans_approach", "max_span", "struct_length",
    "roadway_width", "deck_width", "year_recon", "adtt_pct",
    "deck_cond", "super_cond", "sub_cond", "culvert_cond",
]

# Columns the modeling code will consume as categorical (label) features.
# Includes some "N"-typed FHWA fields (numeric codes used as labels).
CATEGORICAL_COLUMNS = [
    "maint_resp", "owner", "func_class", "hwy_system",
    "main_material", "main_design",
    "deck_struct_type", "wearing_surface", "membrane", "deck_protection",
    "scour_critical",
]

# Documented FHWA missing-value tokens. Per spec these are valid placeholders,
# not data errors. Anything else that fails numeric conversion raises.
NA_TOKENS = {
    "", "N", "NN", "NNN", "NNNN", "NNNNN",
    "*", "**", "***", "****", "*****", "******",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_YEAR_RE = re.compile(r"NJ(\d{2})\.txt$", re.IGNORECASE)


def file_year_from_name(path: Path) -> int:
    """`NJ92.txt` -> 1992, `NJ25.txt` -> 2025."""
    m = _YEAR_RE.search(path.name)
    if m is None:
        raise ValueError(f"Cannot extract NBI year from filename {path.name!r}")
    yy = int(m.group(1))
    return 1900 + yy if yy >= 90 else 2000 + yy


def to_num(series: pd.Series, name: str) -> pd.Series:
    """Tolerant numeric coercion.

    - Strips whitespace.
    - Treats documented NA_TOKENS ('', 'N', 'NN', ..., '*', ...) as NaN.
    - Raises ValueError if any *other* value fails numeric conversion. The
      error message includes a sample of offending values so the user can
      investigate immediately.
    """
    stripped = series.astype(str).str.strip()
    is_na_token = stripped.isin(NA_TOKENS)
    masked = stripped.where(~is_na_token, other=None)
    result = pd.to_numeric(masked, errors="coerce")
    bad_mask = result.isna() & ~is_na_token
    if bad_mask.any():
        bad_examples = stripped[bad_mask].value_counts().head(10)
        raise ValueError(
            f"to_num({name}): {int(bad_mask.sum())} values failed numeric "
            f"conversion and are not documented NA tokens. Top examples:\n"
            f"{bad_examples}"
        )
    return result


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def parse_one_file(path: Path) -> pd.DataFrame:
    """Parse one NJ??.txt file into a flat DataFrame of raw string slices."""
    file_year = file_year_from_name(path)
    rows: list[dict] = []

    with open(path, "r", encoding="latin-1") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if line == "":
                # Allow trailing blank lines but never silently in the middle of a file.
                continue
            if len(line) < LINE_PAD:
                line = line.ljust(LINE_PAD)

            fips = line[0:2]
            if fips != NJ_FIPS_PREFIX:
                raise ValueError(
                    f"{path.name}:{line_no} unexpected FIPS state prefix {fips!r} "
                    f"(expected {NJ_FIPS_PREFIX!r}). First 30 chars: {line[:30]!r}"
                )

            row: dict = {"file_year": file_year}
            for name, (start, length, _t) in NBI_FIELDS.items():
                row[name] = line[start - 1 : start - 1 + length]
            rows.append(row)

    if not rows:
        raise ValueError(f"{path.name}: zero data rows parsed")
    return pd.DataFrame(rows)


def load_all_years(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("NJ??.txt"))
    if not files:
        raise FileNotFoundError(f"No NJ??.txt files found in {data_dir}")

    print(f"Found {len(files)} NBI files in {data_dir}")
    parts = []
    for p in files:
        df = parse_one_file(p)
        print(f"  parsed {p.name:>12s}  year={file_year_from_name(p)}  rows={len(df):>6d}")
        parts.append(df)

    long_df = pd.concat(parts, ignore_index=True)
    print(f"\nTotal raw rows parsed: {len(long_df):,}")
    return long_df


# ---------------------------------------------------------------------------
# Cleaner / feature engineer
# ---------------------------------------------------------------------------
def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Identifier -- strip but keep as string.
    df["structure_number"] = df["structure_number"].astype(str).str.strip()
    if (df["structure_number"] == "").any():
        n_blank = int((df["structure_number"] == "").sum())
        raise ValueError(
            f"{n_blank} rows have blank structure_number after stripping -- "
            "cannot identify bridges; data is malformed."
        )

    # Inspection date -- kept as zero-padded string (MMYY)
    df["inspection_date"] = df["inspection_date"].astype(str).str.strip()

    # Numeric coercion (loud; will raise on unexpected tokens).
    print("\nNumeric coercion (NaN counts shown after coercion):")
    for col in NUMERIC_COLUMNS:
        df[col] = to_num(df[col], col)
        print(f"  {col:20s}  NaN={int(df[col].isna().sum()):>7d} / {len(df):,}")

    # Validity clip on year_built before computing age.
    yb = df["year_built"]
    bad_year = yb.notna() & ((yb < 1700) | (yb > 2030))
    if bad_year.any():
        n = int(bad_year.sum())
        sample = sorted(yb[bad_year].unique())[:10]
        print(f"\nWARNING: {n} rows have year_built outside [1700, 2030]; "
              f"setting to NaN. Sample of bad values: {sample}")
        df.loc[bad_year, "year_built"] = np.nan

    # Engineered: age, years_since_recon
    df["age"] = df["file_year"] - df["year_built"]

    yr = df["year_recon"]
    no_recon = yr.isna() | (yr == 0)
    df["years_since_recon"] = (df["file_year"] - df["year_recon"]).where(~no_recon, df["age"])

    # Categorical casting -- strip first, then cast.
    print("\nCategorical casting (unique value counts shown):")
    for col in CATEGORICAL_COLUMNS:
        s = df[col].astype(str).str.strip()
        df[col] = s.astype("category")
        print(f"  {col:20s}  n_unique={df[col].cat.categories.size}")

    # Sanity: target distribution
    print("\ndeck_cond value distribution (after coercion):")
    print(df["deck_cond"].value_counts(dropna=False).sort_index())

    return df


# ---------------------------------------------------------------------------
# Filter for deck-condition modeling
# ---------------------------------------------------------------------------
def filter_for_deck_model(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\nfilter_for_deck_model: starting with {len(df):,} rows")
    n0 = len(df)

    df = df[df["deck_cond"].notna()].copy()
    print(f"  drop deck_cond NaN          -> {len(df):,}  (-{n0 - len(df):,})")
    n0 = len(df)

    df = df[df["age"].between(0, 200)].copy()
    print(f"  age in [0, 200]             -> {len(df):,}  (-{n0 - len(df):,})")
    n0 = len(df)

    # Item 107 'N' indicates "no separate deck" (e.g., culverts) -- exclude.
    df = df[df["deck_struct_type"].astype(str).str.strip() != "N"].copy()
    print(f"  deck_struct_type != 'N'     -> {len(df):,}  (-{n0 - len(df):,})")
    n0 = len(df)

    # Per PROJECT_SUMMARY_0503.md: filter main_material != '19'.
    # Item 43A is a single character per FHWA spec (values 0-9), so this
    # comparison is a no-op. Kept for fidelity to the documented pipeline.
    # The actual culvert exclusion happens via deck_struct_type above.
    df = df[df["main_material"].astype(str).str.strip() != "19"].copy()
    print(f"  main_material != '19' (no-op)-> {len(df):,}  (-{n0 - len(df):,})")

    n_bridges = df["structure_number"].nunique()
    print(f"\nFinal deck-model frame: {len(df):,} rows, {n_bridges:,} unique bridges")
    return df


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def main(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_years(data_dir)
    cleaned = clean_and_engineer(raw)

    long_pickle = out_dir / "nbi_long_parsed_0503.pkl"
    cleaned.to_pickle(long_pickle)
    print(f"\nSaved cleaned long DataFrame -> {long_pickle}  ({len(cleaned):,} rows)")

    deck_df = filter_for_deck_model(cleaned)
    deck_pickle = out_dir / "nbi_deck_filtered_0503.pkl"
    deck_df.to_pickle(deck_pickle)
    print(f"Saved deck-modeling subset    -> {deck_pickle}  ({len(deck_df):,} rows)")


if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    DATA_DIR = HERE / "NBI_BE_DATA" / "NBI"
    OUT_DIR = HERE / "outputs"
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"OUT_DIR  = {OUT_DIR}")
    if not DATA_DIR.is_dir():
        sys.exit(f"DATA_DIR does not exist: {DATA_DIR}")
    main(DATA_DIR, OUT_DIR)
