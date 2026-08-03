"""
statistics.py
-------------
Run the inferential statistics from the project protocol on the extracted data,
and write a readable report to outputs/statistics_report.txt.

Tests implemented (from the protocol's Statistical Analysis table):
  * Descriptive stats (mean / SD / median) per occupation, per feature.
  * Chi-square:  pattern type  x  occupation           (categorical association)
  * One-way ANOVA: each continuous feature  ~ occupation (parametric)
  * Kruskal-Wallis: each continuous feature ~ occupation (non-parametric backup)
  * Independent t-test: each feature, males vs females
  * Correlation (Pearson & Spearman): age vs each ridge/texture feature
      (the protocol asks for YEARS-OF-EXPERIENCE vs ridge density, which is not in
       the dataset; age is used as the available proxy and labelled as such.)

Two tables are used:
  data/tabular_all.csv  (820 fingers, ALL categories) — pattern & ridgecount tests
  data/dataset.csv      (238 imaged fingers, 3 categories) — image-feature tests

CAVEAT printed in the report: fingers from the same person are not independent, so
per-finger p-values are anti-conservative (too small). Person-level results are
also reported for the continuous features.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats

IMAGE_FEATURES = [
    "ridge_thickness_ratio", "ridge_break_index", "minutiae_visibility",
    "ridge_orientation_coherence", "ink_area_fraction", "ridge_period_px",
    "minutiae_count", "minutiae_density", "bifurcation_ratio",
    "glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation",
    "glcm_entropy", "lbp_entropy", "lbp_uniformity",
]


def _fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def descriptives(df, feats, out):
    out.append("=" * 72)
    out.append("DESCRIPTIVE STATISTICS  (mean / SD / median by occupation)")
    out.append("=" * 72)
    g = df.groupby("category")[feats].agg(["mean", "std", "median"])
    out.append(g.round(3).to_string())
    out.append("")


def chi_square_pattern(tab, out):
    out.append("=" * 72)
    out.append("CHI-SQUARE:  pattern type  x  occupation   (all 820 fingers)")
    out.append("=" * 72)
    sub = tab.dropna(subset=["pattern", "category"])
    ct = pd.crosstab(sub["category"], sub["pattern"])
    out.append(ct.to_string())
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    out.append(f"\nchi2={chi2:.2f}  dof={dof}  p={_fmt_p(p)}  Cramer's V={cramers_v:.3f}")
    out.append("association: " + ("SIGNIFICANT" if p < 0.05 else "not significant")
               + "  (Cramer's V < 0.1 = negligible, ~0.3 = moderate)")
    out.append("")


def anova_kruskal(df, feats, out, label):
    out.append("=" * 72)
    out.append(f"ANOVA & KRUSKAL-WALLIS across occupations  [{label}]")
    out.append("=" * 72)
    rows = []
    for f in feats:
        groups = [x[f].dropna().values for _, x in df.groupby("category")]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        F, p_a = stats.f_oneway(*groups)
        H, p_k = stats.kruskal(*groups)
        # normality (Shapiro on residuals-ish: pooled) to guide which test to trust
        try:
            _, p_norm = stats.shapiro(df[f].dropna().values[:5000])
        except Exception:
            p_norm = np.nan
        rows.append({"feature": f, "ANOVA_F": round(F, 2), "ANOVA_p": _fmt_p(p_a),
                     "KW_H": round(H, 2), "KW_p": _fmt_p(p_k),
                     "normal?": "no" if (p_norm == p_norm and p_norm < 0.05) else "yes",
                     "sig": "YES" if min(p_a, p_k) < 0.05 else "-"})
    out.append(pd.DataFrame(rows).to_string(index=False))
    out.append("")


def ttest_sex(df, feats, out, label):
    out.append("=" * 72)
    out.append(f"INDEPENDENT t-TEST:  males vs females  [{label}]")
    out.append("=" * 72)
    rows = []
    for f in feats:
        m = df[df["gender_M"] == 1][f].dropna().values
        w = df[df["gender_M"] == 0][f].dropna().values
        if len(m) < 2 or len(w) < 2:
            continue
        t, p = stats.ttest_ind(m, w, equal_var=False)
        rows.append({"feature": f, "mean_M": round(np.mean(m), 3),
                     "mean_F": round(np.mean(w), 3), "t": round(t, 2),
                     "p": _fmt_p(p), "sig": "YES" if p < 0.05 else "-"})
    out.append(pd.DataFrame(rows).to_string(index=False))
    out.append("")


def correlations(df, feats, out):
    out.append("=" * 72)
    out.append("CORRELATION with AGE  (proxy for years of experience — NOT in data)")
    out.append("=" * 72)
    rows = []
    for f in feats:
        d = df[["age", f]].dropna()
        if len(d) < 5:
            continue
        r_p, p_p = stats.pearsonr(d["age"], d[f])
        r_s, p_s = stats.spearmanr(d["age"], d[f])
        rows.append({"feature": f, "pearson_r": round(r_p, 3), "pearson_p": _fmt_p(p_p),
                     "spearman_r": round(r_s, 3), "spearman_p": _fmt_p(p_s),
                     "sig": "YES" if min(p_p, p_s) < 0.05 else "-"})
    out.append(pd.DataFrame(rows).to_string(index=False))
    out.append("")


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/dataset.csv")     # 238 imaged fingers, 3 categories
    tab = pd.read_csv("data/tabular_all.csv")  # 820 fingers, all categories

    out = []
    out.append("STATISTICAL ANALYSIS REPORT — fingerprint features vs occupation")
    out.append(f"imaged fingers={len(df)} (3 categories) | all fingers={len(tab)} "
               f"(5 categories) | people={tab['name'].nunique()}")
    out.append("CAVEAT: fingers from one person are not independent; per-finger "
               "p-values are anti-conservative. Person-level tests included below.")
    out.append("")

    descriptives(df, IMAGE_FEATURES, out)
    chi_square_pattern(tab, out)
    anova_kruskal(df, IMAGE_FEATURES, out, "per-finger, imaged data")

    # person-level aggregation (mean per person) = independent units
    per_person = df.groupby(["name", "category", "gender_M"], as_index=False)[
        IMAGE_FEATURES + ["age"]].mean()
    anova_kruskal(per_person, IMAGE_FEATURES, out, "PERSON-LEVEL (independent units)")
    ttest_sex(df, IMAGE_FEATURES, out, "per-finger")
    correlations(df, IMAGE_FEATURES, out)

    report = "\n".join(out)
    with open("outputs/statistics_report.txt", "w") as fh:
        fh.write(report)
    print(report)
    print("\nsaved -> outputs/statistics_report.txt")


if __name__ == "__main__":
    main()
