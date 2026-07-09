"""
train.py
--------
Train and HONESTLY evaluate an occupation classifier on a person-level feature
table (default: data/real_features.csv from load_real_data.py).

Because the dataset is small (91 people) and very imbalanced (Students 41 ...
Chemical Exposure 4), evaluation uses out-of-fold predictions from stratified
cross-validation (every person is predicted exactly once, while held out) and is
always compared against a most-frequent-class baseline.

Two runs matter for this study:
  * --drop-demographics : fingerprint features ONLY. This is the real test of the
    hypothesis "fingerprints reveal occupation".
  * default             : fingerprints + age + gender. Usually looks better, but
    only because age/gender trivially correlate with occupation in this sample
    (students are young; manual labourers are older men). That is confounding,
    not a fingerprint effect.

Compare the two: if accuracy collapses toward baseline once demographics are
removed, the fingerprints carry little occupational signal.
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
)

DEMOGRAPHIC_COLS = ["age", "gender_M"]
ID_COLS = ["name"]


def build_model(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )),
    ])


def plot_confusion(cm, labels, path, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Train occupation classifier (real data)")
    ap.add_argument("-d", "--data", default="data/real_features.csv")
    ap.add_argument("-t", "--target", default="occupation")
    ap.add_argument("--drop-demographics", action="store_true",
                    help="use fingerprint features only (drops age & gender)")
    ap.add_argument("-m", "--model_out", default="models/model.joblib")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    df = pd.read_csv(args.data)
    y = df[args.target].astype(str).values

    drop = set(ID_COLS + [args.target])
    if args.drop_demographics:
        drop |= set(DEMOGRAPHIC_COLS)
    features = [c for c in df.columns
                if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    X = df[features].values

    labels = sorted(np.unique(y))
    counts = pd.Series(y).value_counts()
    min_class = int(counts.min())
    n_splits = max(2, min(4, min_class))          # respect the smallest class

    tag = "FINGERPRINT-ONLY" if args.drop_demographics else "FINGERPRINT + DEMOGRAPHICS"

    # ---- baseline ----------------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
    base_acc = accuracy_score(y, dummy.predict(X))

    # ---- out-of-fold predictions ------------------------------------------
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    model = build_model(args.seed)
    y_oof = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
    oof_acc = accuracy_score(y, y_oof)
    oof_f1 = f1_score(y, y_oof, average="macro")

    cm = confusion_matrix(y, y_oof, labels=labels)
    report = classification_report(y, y_oof, labels=labels, zero_division=0)

    # ---- fit final model on all data & save -------------------------------
    model.fit(X, y)
    joblib.dump({"model": model, "features": features, "labels": labels,
                 "used_demographics": not args.drop_demographics}, args.model_out)

    suffix = "_fp_only" if args.drop_demographics else "_full"
    plot_confusion(cm, labels, os.path.join(args.outdir, f"confusion{suffix}.png"),
                   f"Out-of-fold confusion ({tag})")

    summary = {
        "feature_set": tag,
        "n_samples": int(len(df)),
        "n_features": len(features),
        "features": features,
        "n_classes": len(labels),
        "cv_folds": n_splits,
        "baseline_accuracy": round(float(base_acc), 4),
        "oof_accuracy": round(float(oof_acc), 4),
        "oof_macro_f1": round(float(oof_f1), 4),
        "lift_over_baseline": round(float(oof_acc - base_acc), 4),
    }
    with open(os.path.join(args.outdir, f"metrics{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 70)
    print(f"OCCUPATION CLASSIFIER  [{tag}]")
    print("=" * 70)
    print(f"samples={len(df)}  classes={len(labels)}  features={len(features)}  "
          f"cv_folds={n_splits}")
    print(f"features: {features}")
    print("-" * 70)
    print(f"baseline (always '{counts.idxmax()}')  accuracy : {base_acc:.3f}")
    print(f"out-of-fold accuracy                    : {oof_acc:.3f}")
    print(f"out-of-fold macro-F1                    : {oof_f1:.3f}")
    print(f"lift over baseline                      : {oof_acc - base_acc:+.3f}")
    print("-" * 70)
    lift = oof_acc - base_acc
    if lift < 0.05:
        print("VERDICT: no meaningful signal beyond guessing the majority class.")
    elif lift < 0.15:
        print("VERDICT: weak signal; not reliable on this sample size.")
    else:
        print("VERDICT: measurable signal (check WHICH features drive it).")
    print("-" * 70)
    print(report)
    print(f"saved model   -> {args.model_out}")
    print(f"saved metrics -> {args.outdir}/metrics{suffix}.json")
    print(f"saved plot    -> {args.outdir}/confusion{suffix}.png")


if __name__ == "__main__":
    main()
