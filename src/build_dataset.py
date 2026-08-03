"""
build_dataset.py
----------------
Build the modelling table for the NEW dataset (new_data/): join image-derived
ridge-wear features with the Excel tabular data (pattern, ridge count, finger,
demographics) and the CATEGORY label.

The Excel is long-format: one row per finger, keyed by 'Sl No', which matches an
image file '<Sl No>.jpg'. Only ~238 of 820 fingers have an image, and those cover
only 3 categories (Heat Exposure, Students, Manual Labour), so the image model is
necessarily a 3-class problem.

Outputs:
  data/dataset.csv       one row per IMAGED finger  (image features + tabular)
  data/tabular_all.csv   all 820 fingers (tabular only; no image features)
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from feature_extraction import extract_features, IMAGE_FEATURES

XLSX = "new_data/MinorProject.xlsx"


def find_images() -> dict[int, str]:
    """Map serial-number -> image path (handles zero-pad and '(1)' suffixes)."""
    cand = glob.glob("new_data/**/*.jpg", recursive=True)
    out: dict[int, str] = {}
    for f in cand:
        base = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r"0*(\d+)", base)
        if m:
            out.setdefault(int(m.group(1)), f)   # first wins; ignore '(1)' dupes
    return out


def norm_pattern(val) -> str | None:
    s = str(val).strip().lower()
    if s in ("nan", "none", ""):
        return None
    if "accidental" in s or "pocket" in s or "whorl" in s or "double loop" in s:
        return "whorl"
    if "loop" in s:
        return "loop"
    if "arch" in s:
        return "arch"
    return None


def parse_ridgecount(val) -> float:
    s = str(val).strip().lower()
    nums = [int(n) for n in re.findall(r"\d+", s)]
    return float(np.mean(nums)) if nums else np.nan


def load_tabular() -> pd.DataFrame:
    df = pd.read_excel(XLSX)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "Sl No": "sl_no", "NAME": "name", "AGE": "age", "GENDER": "gender",
        "CATEGORY": "category", "FINGERS": "finger",
        "PATTERN": "pattern_raw", "RIDGECOUNT": "ridgecount_raw",
    })
    df = df[df["name"].astype(str).str.strip().ne("nan")]
    df["category"] = df["category"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["gender_M"] = df["gender"].astype(str).str.strip().str.upper().str.startswith("M").astype(int)
    df["hand_R"] = df["finger"].astype(str).str.strip().str.upper().str.startswith("R").astype(int)
    df["pattern"] = df["pattern_raw"].map(norm_pattern)
    df["ridgecount"] = df["ridgecount_raw"].map(parse_ridgecount)
    # numeric pattern encoding (arch=0, loop=1, whorl=2 -> triradii-like)
    df["pattern_code"] = df["pattern"].map({"arch": 0, "loop": 1, "whorl": 2})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dataset.csv")
    ap.add_argument("--tabular_out", default="data/tabular_all.csv")
    ap.add_argument("--limit", type=int, default=0, help="process only N images (debug)")
    args = ap.parse_args()

    os.makedirs("data", exist_ok=True)
    tab = load_tabular()
    tab.to_csv(args.tabular_out, index=False)
    print(f"[tabular] {len(tab)} finger rows, {tab['name'].nunique()} people -> {args.tabular_out}")

    images = find_images()
    imaged = tab[tab["sl_no"].isin(images.keys())].copy()
    if args.limit:
        imaged = imaged.iloc[:args.limit]
    print(f"[images] {len(imaged)} imaged fingers across categories: "
          f"{dict(imaged['category'].value_counts())}")

    rows, fails = [], []
    for i, (_, r) in enumerate(imaged.iterrows(), 1):
        path = images[int(r["sl_no"])]
        try:
            feats = extract_features(path)
        except Exception as e:
            fails.append((r["sl_no"], str(e)))
            continue
        rows.append({
            "sl_no": int(r["sl_no"]), "name": r["name"], "category": r["category"],
            "age": r["age"], "gender_M": r["gender_M"], "hand_R": r["hand_R"],
            "pattern": r["pattern"], "pattern_code": r["pattern_code"],
            "ridgecount": r["ridgecount"], **feats,
        })
        if i % 25 == 0:
            print(f"  processed {i}/{len(imaged)}")

    df = pd.DataFrame(rows)
    # impute any missing numeric feature with median
    numc = df.select_dtypes(include=[np.number]).columns
    df[numc] = df[numc].fillna(df[numc].median())
    df.to_csv(args.out, index=False)

    print(f"\n[done] wrote {len(df)} imaged-finger rows -> {args.out}")
    print(f"       image features: {IMAGE_FEATURES}")
    if fails:
        print(f"       {len(fails)} extractions failed: {fails[:5]}")


if __name__ == "__main__":
    main()
