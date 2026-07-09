"""
analyze.py
----------
The scientific core of the project: does fingerprint (dermatoglyphic) data
predict occupation, or is any apparent signal just age/gender confounding?

Runs three checks on data/real_features.csv and prints a compact report:

  1. One-way ANOVA per feature  -> does the feature differ across occupations?
  2. Cross-validated accuracy for three feature sets:
        age+gender only  |  fingerprints only  |  everything
     compared against the majority-class baseline.
  3. Feature importances of the full model.

Interpretation rule of thumb: if "fingerprints only" does NOT beat baseline while
"age+gender only" does, the occupational signal lives in demographics, not ridges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

DATA = "data/real_features.csv"
DEMO = ["age", "gender_M"]


def anova(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = []
    for c in features:
        groups = [g[c].dropna().values for _, g in df.groupby("occupation")]
        groups = [g for g in groups if len(g) > 1]
        F, p = stats.f_oneway(*groups)
        out.append({"feature": c, "F": round(F, 2), "p_value": round(p, 4),
                    "differs_across_jobs": "YES" if p < 0.05 else "no"})
    return pd.DataFrame(out).sort_values("p_value").reset_index(drop=True)


def cv_score(df, cols, y, cv):
    X = df[cols].values
    m = Pipeline([("s", StandardScaler()),
                  ("c", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                               class_weight="balanced",
                                               random_state=42, n_jobs=-1))])
    p = cross_val_predict(m, X, y, cv=cv, n_jobs=-1)
    return accuracy_score(y, p), f1_score(y, p, average="macro")


def main():
    df = pd.read_csv(DATA)
    y = df["occupation"].astype(str).values
    fp = [c for c in df.columns
          if c not in (["name", "occupation"] + DEMO)
          and pd.api.types.is_numeric_dtype(df[c])]

    baseline = pd.Series(y).value_counts(normalize=True).max()

    print("=" * 68)
    print("1) DOES EACH FEATURE DIFFER ACROSS OCCUPATIONS?  (one-way ANOVA)")
    print("=" * 68)
    print(anova(df, DEMO + fp).to_string(index=False))

    print("\n" + "=" * 68)
    print("2) CROSS-VALIDATED ACCURACY BY FEATURE SET")
    print("=" * 68)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    print(f"{'baseline (majority class)':38s} acc={baseline:.3f}")
    for name, cols in [("age + gender ONLY", DEMO),
                       ("fingerprints ONLY", fp),
                       ("fingerprints + age + gender", fp + DEMO)]:
        acc, f1 = cv_score(df, cols, y, cv)
        print(f"{name:38s} acc={acc:.3f}  macro-F1={f1:.3f}")

    print("\n" + "=" * 68)
    print("3) FEATURE IMPORTANCE (full model)")
    print("=" * 68)
    X = df[fp + DEMO].values
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                               class_weight="balanced", random_state=42, n_jobs=-1)
    m.fit(StandardScaler().fit_transform(X), y)
    imp = sorted(zip(fp + DEMO, m.feature_importances_), key=lambda t: -t[1])
    for f, i in imp[:10]:
        bar = "#" * int(round(i * 60))
        print(f"  {f:26s} {i:.3f}  {bar}")

    print("\n" + "=" * 68)
    print("CONCLUSION")
    print("=" * 68)
    acc_fp, _ = cv_score(df, fp, y, cv)
    acc_demo, _ = cv_score(df, DEMO, y, cv)
    if acc_fp <= baseline + 0.02 and acc_demo > baseline + 0.05:
        print("Fingerprint features do NOT beat chance; the predictive signal is")
        print("carried by age & gender (demographic confounding), not the ridges.")
    elif acc_fp > baseline + 0.10:
        print("Fingerprint features carry real signal beyond demographics.")
    else:
        print("Fingerprint signal is weak/ambiguous on this sample.")


if __name__ == "__main__":
    main()
