"""
load_real_data.py
------------------
Parse the real study workbook (Minor Project Data_Categorized.xlsx, Sheet1) into
a clean, person-level feature table for modelling.

The raw sheet has, per person: NAME, AGE, GENDER, OCCUPATION, then 10 fingers,
each as a (pattern, RT/RC) pair. RT/RC is a ridge COUNT for loops and a ridge
TRACE (inner / outer / meet) for whorls. Values are free-text and messy
("12 to 14", "outer or 03", "double loop whorl", ...), so we normalise them.

Because occupation is a property of the PERSON, the person is the modelling unit.
We aggregate the 10 fingers into standard dermatoglyphic features:

  n_loops / n_whorls / n_arches      pattern counts (out of fingers recorded)
  frac_loops / frac_whorls / frac_arches
  pattern_intensity_index (PII)      Furuhata index = 2*whorls + 1*loops
  total_ridge_count (TRC)            sum of finger ridge counts (loops)
  mean_ridge_count / max_ridge_count / std_ridge_count
  n_trace_inner / n_trace_outer / n_trace_meet   whorl tracing counts
  whorl_asymmetry                    |whorls_left - whorls_right|
  loop_asymmetry                     |loops_left  - loops_right|
  age, gender_M                      demographics (known confounders)
  n_fingers_recorded                 data completeness

Output: data/real_features.csv
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

WORKBOOK = "Minor Project Data_Categorized.xlsx"

# column indices in the raw (header=None) sheet
PAT_COLS = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
RC_COLS = [5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
LEFT_IDX = [0, 1, 2, 3, 4]    # first five fingers = left hand
RIGHT_IDX = [5, 6, 7, 8, 9]   # last five = right hand


def norm_pattern(val) -> str | None:
    """Collapse messy pattern text into {arch, loop, whorl} or None if missing."""
    s = str(val).strip().lower()
    if s in ("nan", "none", ""):
        return None
    if "accidental" in s or "pocket" in s:      # composite -> whorl
        return "whorl"
    if "whorl" in s:
        return "whorl"
    if "double loop" in s:                       # double-loop whorl -> whorl
        return "whorl"
    if "loop" in s:
        return "loop"
    if "arch" in s:
        return "arch"
    return None


def parse_rc(val):
    """Return (ridge_count_float_or_nan, trace_or_None) from an RT/RC cell."""
    s = str(val).strip().lower()
    if s in ("nan", "none", ""):
        return np.nan, None
    trace = None
    for t in ("inner", "outer", "meet"):
        if t in s:
            trace = t
            break
    nums = [int(n) for n in re.findall(r"\d+", s)]
    count = float(np.mean(nums)) if nums else np.nan
    return count, trace


def build_person_features(workbook: str = WORKBOOK) -> pd.DataFrame:
    raw = pd.read_excel(workbook, sheet_name="Sheet1", header=None)
    data = raw.iloc[2:].reset_index(drop=True)   # drop the two header rows

    rows = []
    for _, r in data.iterrows():
        name = str(r[0]).strip()
        occ = str(r[3]).strip()
        if occ in ("nan", "", "None") or name in ("nan", ""):
            continue

        patterns, counts, traces = [], [], []
        for pc, rcc in zip(PAT_COLS, RC_COLS):
            patterns.append(norm_pattern(r[pc]))
            cnt, tr = parse_rc(r[rcc])
            counts.append(cnt)
            traces.append(tr)

        present = [p for p in patterns if p is not None]
        n_present = len(present)
        n_loops = present.count("loop")
        n_whorls = present.count("whorl")
        n_arches = present.count("arch")

        rc_arr = np.array([c for c in counts if not np.isnan(c)], dtype=float)

        # left/right asymmetry in whorls & loops
        pat_L = [patterns[i] for i in LEFT_IDX]
        pat_R = [patterns[i] for i in RIGHT_IDX]

        age = pd.to_numeric(r[1], errors="coerce")
        gender = str(r[2]).strip().upper()

        rows.append({
            "name": name,
            "occupation": occ,
            "age": float(age) if not pd.isna(age) else np.nan,
            "gender_M": 1 if gender.startswith("M") else 0,
            "n_fingers_recorded": n_present,
            "n_loops": n_loops,
            "n_whorls": n_whorls,
            "n_arches": n_arches,
            "frac_loops": n_loops / n_present if n_present else np.nan,
            "frac_whorls": n_whorls / n_present if n_present else np.nan,
            "frac_arches": n_arches / n_present if n_present else np.nan,
            "pattern_intensity_index": 2 * n_whorls + n_loops,
            "total_ridge_count": float(rc_arr.sum()) if rc_arr.size else np.nan,
            "mean_ridge_count": float(rc_arr.mean()) if rc_arr.size else np.nan,
            "max_ridge_count": float(rc_arr.max()) if rc_arr.size else np.nan,
            "std_ridge_count": float(rc_arr.std()) if rc_arr.size > 1 else 0.0,
            "n_trace_inner": traces.count("inner"),
            "n_trace_outer": traces.count("outer"),
            "n_trace_meet": traces.count("meet"),
            "whorl_asymmetry": abs(pat_L.count("whorl") - pat_R.count("whorl")),
            "loop_asymmetry": abs(pat_L.count("loop") - pat_R.count("loop")),
        })

    df = pd.DataFrame(rows)
    # impute the few missing numeric values with the column median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


if __name__ == "__main__":
    df = build_person_features()
    out = "data/real_features.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} people -> {out}")
    print("\noccupation counts:")
    print(df["occupation"].value_counts().to_string())
    print("\nfeature columns:", [c for c in df.columns if c not in ("name", "occupation")])
