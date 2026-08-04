"""
regression.py
-------------
Regression + variable-importance analysis, answering three questions:

  A. MULTIPLE LINEAR REGRESSION (protocol): how much of fingerprint quality (and of
     ridge discontinuity) is explained by occupation + age + gender + ridge count?
  B. HOW MANY VARIABLES PREDICT OCCUPATION?
       B1 univariate:        features that differ across occupation (person-level)
       B2 confound-adjusted: features where occupation still matters AFTER age+gender
       B3 multivariate:      L1 multinomial logistic — how many are jointly retained
  C. RANKING: the strongest predictors of occupation (random-forest importance).

All done at PERSON level (mean per person, 47 independent people) so p-values are
not inflated by using 10 correlated fingers per person. Results are printed and
saved to outputs/regression_report.txt.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

warnings.filterwarnings("ignore")

IMAGE = ["ridge_thickness_ratio", "ridge_break_index", "minutiae_visibility",
         "ridge_orientation_coherence", "ink_area_fraction", "ridge_period_px",
         "minutiae_count", "minutiae_density", "bifurcation_ratio",
         "core_count", "delta_count",
         "glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation",
         "glcm_entropy", "lbp_entropy", "lbp_uniformity"]


def person_level(df):
    agg = {f: "mean" for f in IMAGE + ["age", "fingerprint_quality_score",
                                       "ridge_break_index", "ridgecount"]}
    g = df.groupby(["name", "category", "gender_M"], as_index=False).agg(agg)
    return g


def linreg(pp, dv, out):
    out.append("-" * 70)
    out.append(f"Multiple linear regression:  {dv}  ~  occupation + age + gender + ridge_count")
    out.append("-" * 70)
    d = pp.rename(columns={"category": "occupation"}).copy()
    d["occupation"] = d["occupation"].astype("category")
    m = smf.ols(f"{dv} ~ C(occupation) + age + gender_M + ridgecount", data=d).fit()
    out.append(f"R2 = {m.rsquared:.3f}   adj-R2 = {m.rsquared_adj:.3f}   "
               f"F p-value = {m.f_pvalue:.4f}   n = {int(m.nobs)}")
    coefs = pd.DataFrame({"coef": m.params.round(3), "p_value": m.pvalues.round(4)})
    coefs["sig"] = np.where(m.pvalues < 0.05, "YES", "-")
    out.append(coefs.to_string())
    out.append("")


def main():
    df = pd.read_csv("data/dataset.csv")
    pp = person_level(df)
    out = []
    out.append("REGRESSION & VARIABLE-IMPORTANCE ANALYSIS")
    out.append(f"person-level: {len(pp)} people, 3 occupational categories")
    out.append("")

    # ---- A. multiple linear regression -----------------------------------
    out.append("=" * 70)
    out.append("A. MULTIPLE LINEAR REGRESSION")
    out.append("=" * 70)
    linreg(pp, "fingerprint_quality_score", out)
    linreg(pp, "ridge_break_index", out)   # ridge discontinuity as an outcome

    # ---- B. how many variables predict occupation ------------------------
    out.append("=" * 70)
    out.append("B. HOW MANY VARIABLES PREDICT OCCUPATION?")
    out.append("=" * 70)

    from scipy import stats
    uni = []
    for f in IMAGE:
        groups = [x[f].dropna().values for _, x in pp.groupby("category")]
        H, p = stats.kruskal(*groups)
        uni.append((f, p))
    uni_sig = [f for f, p in uni if p < 0.05]
    out.append(f"B1. Univariate (Kruskal-Wallis, person-level): "
               f"{len(uni_sig)} of {len(IMAGE)} features differ across occupation (p<0.05)")
    out.append("    " + ", ".join(uni_sig))
    out.append("")

    # B2. confound-adjusted: does occupation matter AFTER age + gender?
    adj_sig = []
    d = pp.rename(columns={"category": "occupation"}).copy()
    d["occupation"] = d["occupation"].astype("category")
    for f in IMAGE:
        reduced = smf.ols(f"{f} ~ age + gender_M", data=d).fit()
        full = smf.ols(f"{f} ~ age + gender_M + C(occupation)", data=d).fit()
        p = anova_lm(reduced, full).iloc[1]["Pr(>F)"]
        if p < 0.05:
            adj_sig.append((f, p))
    out.append(f"B2. Confound-adjusted (occupation effect AFTER controlling age+gender): "
               f"{len(adj_sig)} of {len(IMAGE)} features remain significant")
    out.append("    " + (", ".join(f"{f} (p={p:.3f})" for f, p in adj_sig) or "NONE"))
    out.append("")

    # B3. L1 multinomial logistic — how many jointly retained, and WHICH
    X = StandardScaler().fit_transform(pp[IMAGE].values)
    y = pp["category"].values
    lasso = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=10000,
                               multi_class="multinomial", random_state=42)
    lasso.fit(X, y)
    max_abs = np.abs(lasso.coef_).max(axis=0)          # strongest weight per feature
    kept = [(IMAGE[i], max_abs[i]) for i in range(len(IMAGE)) if max_abs[i] > 1e-6]
    kept.sort(key=lambda t: -t[1])
    out.append(f"B3. L1-sparse multinomial logistic (standardised, C=0.5): "
               f"{len(kept)} of {len(IMAGE)} features retained")
    for f, w in kept:
        out.append(f"      {f:28s} |max coef| = {w:.3f}")
    # per-class signed coefficients for the retained features
    if kept:
        names = [f for f, _ in kept]
        coef_tbl = pd.DataFrame(lasso.coef_[:, [IMAGE.index(n) for n in names]],
                                index=lasso.classes_, columns=names).round(2).T
        out.append("    signed coefficients (feature x occupation):")
        out.append(coef_tbl.to_string())
    out.append("")

    # ---- C. ranking (random forest importance, grouped-CV accuracy) ------
    out.append("=" * 70)
    out.append("C. STRONGEST PREDICTORS OF OCCUPATION (random-forest importance)")
    out.append("=" * 70)
    Xf = df[IMAGE].values
    yf = df["category"].values
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(StandardScaler().fit_transform(Xf), yf)
    imp = sorted(zip(IMAGE, rf.feature_importances_), key=lambda t: -t[1])
    for f, i in imp[:10]:
        out.append(f"  {f:28s} {i:.3f}  {'#' * int(round(i * 80))}")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(rf, Xf, yf, cv=cv, groups=df["name"].values).mean()
    out.append(f"\n  (person-grouped CV accuracy using all image features: {acc:.3f}, "
               f"baseline {pd.Series(yf).value_counts(normalize=True).max():.3f})")

    report = "\n".join(out)
    with open("outputs/regression_report.txt", "w") as fh:
        fh.write(report)
    print(report)
    print("\nsaved -> outputs/regression_report.txt")


if __name__ == "__main__":
    main()
