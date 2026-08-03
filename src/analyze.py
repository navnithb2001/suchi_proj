"""
analyze.py
----------
Scientific core for the NEW (image) dataset. Answers: do image-derived ridge-wear
features predict occupational category, or is any signal explained by the severe
sex/age confound (Students are ~90% female and young; the worker groups are
~90-100% male and older)?

Every model is evaluated with StratifiedGroupKFold grouped by PERSON, so the same
person's other fingers never leak between train and test.

Sections:
  1. ANOVA per feature across the 3 categories.
  2. Grouped-CV accuracy by feature set (baseline / demographics / image / all).
  3. Confound probe: can image features alone predict GENDER? (if yes, they encode
     sex, and the 3-class "signal" is largely sex.)
  4. Heat vs Manual Labour ONLY (both ~all-male): a sex-controlled test of whether
     image features separate two occupational groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA = "data/dataset.csv"
IMAGE = ["ridge_thickness_ratio", "ridge_break_index", "minutiae_visibility",
         "ridge_orientation_coherence", "ink_area_fraction", "ridge_period_px",
         "minutiae_count", "minutiae_density", "bifurcation_ratio",
         "glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation",
         "glcm_entropy", "lbp_entropy", "lbp_uniformity"]
TABULAR = ["pattern_code", "ridgecount", "hand_R"]
DEMO = ["age", "gender_M"]


def rf():
    return Pipeline([("s", StandardScaler()),
                     ("c", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                  class_weight="balanced",
                                                  random_state=42, n_jobs=-1))])


def grouped_cv(df, cols, y, groups, n_splits=5):
    X = df[cols].values
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(rf(), X, y, cv=cv, groups=groups, n_jobs=-1)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro"), pred


def main():
    df = pd.read_csv(DATA)
    y = df["category"].astype(str).values
    groups = df["name"].values

    base = pd.Series(y).value_counts(normalize=True).max()

    print("=" * 70)
    print("1) ANOVA — does each feature differ across the 3 categories?")
    print("=" * 70)
    rows = []
    for c in IMAGE + TABULAR + DEMO:
        g = [x[c].dropna().values for _, x in df.groupby("category")]
        F, p = stats.f_oneway(*g)
        rows.append({"feature": c, "F": round(F, 2), "p": round(p, 4),
                     "sig": "YES" if p < 0.05 else "-"})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "=" * 70)
    print("2) 3-CLASS ACCURACY (person-grouped CV)   baseline = %.3f" % base)
    print("=" * 70)
    for name, cols in [("demographics only (age+gender)", DEMO),
                       ("image features only", IMAGE),
                       ("image + tabular", IMAGE + TABULAR),
                       ("image + tabular + demographics", IMAGE + TABULAR + DEMO)]:
        acc, f1, _ = grouped_cv(df, cols, y, groups)
        print(f"  {name:34s} acc={acc:.3f}  macro-F1={f1:.3f}")

    print("\n" + "=" * 70)
    print("3) CONFOUND PROBE — do image features encode SEX?")
    print("=" * 70)
    yg = df["gender_M"].astype(str).values
    base_g = pd.Series(yg).value_counts(normalize=True).max()
    acc_g, f1_g, _ = grouped_cv(df, IMAGE, yg, groups)
    print(f"  predict gender from image features: acc={acc_g:.3f} "
          f"(baseline {base_g:.3f}, macro-F1 {f1_g:.3f})")
    print("  -> if well above baseline, the image features carry sex information,")
    print("     so the 3-class result is partly sex, not occupation.")

    print("\n" + "=" * 70)
    print("4) SEX-CONTROLLED TEST — Heat Exposure vs Manual Labour (both ~all male)")
    print("=" * 70)
    sub = df[df["category"].isin(["Heat Exposure", "Manual Labour"])].copy()
    ys = sub["category"].astype(str).values
    gs = sub["name"].values
    base_s = pd.Series(ys).value_counts(normalize=True).max()
    # fewer people here; use 4 folds
    acc_s, f1_s, _ = grouped_cv(sub, IMAGE, ys, gs, n_splits=4)
    print(f"  pct male: Heat={sub[sub.category=='Heat Exposure'].gender_M.mean():.2f}, "
          f"Manual={sub[sub.category=='Manual Labour'].gender_M.mean():.2f}")
    print(f"  image features only: acc={acc_s:.3f}  macro-F1={f1_s:.3f}  "
          f"(baseline {base_s:.3f})")

    print("\n" + "=" * 70)
    print("READ-OUT")
    print("=" * 70)
    acc_img, _, _ = grouped_cv(df, IMAGE, y, groups)
    acc_demo, _, _ = grouped_cv(df, DEMO, y, groups)
    print(f"image-only 3-class acc {acc_img:.3f} vs demographics-only {acc_demo:.3f} "
          f"vs baseline {base:.3f}.")
    if acc_g > base_g + 0.15:
        print("Image features clearly encode SEX; treat the 3-class result as")
        print("largely a sex/age proxy. The Heat-vs-Manual test (section 4) is the")
        print("more honest read on genuine occupational signal.")


if __name__ == "__main__":
    main()
