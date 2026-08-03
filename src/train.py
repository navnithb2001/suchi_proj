"""
train.py
--------
Train and honestly evaluate the occupation classifier on the NEW image dataset
(data/dataset.csv from build_dataset.py): one row per imaged finger, 3 categories
(Heat Exposure / Students / Manual Labour).

Evaluation uses StratifiedGroupKFold grouped by PERSON, so a person's other fingers
never leak between folds, and is compared against the majority-class baseline.

Feature sets (choose with --features):
    image        ridge-wear features from the fingerprint image (the hypothesis)
    image_tabular  image + pattern/ridgecount/hand
    all          image_tabular + age + gender  (demographics dominate — confound)
    demo         age + gender only (shows how much is just demographics)

The honest test is `--features image`: if it barely beats baseline (it does, ~0.56
vs 0.49) and the sex-controlled Heat-vs-Manual test in analyze.py fails, the image
features are not reliable occupational evidence.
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

IMAGE = ["ridge_thickness_ratio", "ridge_break_index", "minutiae_visibility",
         "ridge_orientation_coherence", "ink_area_fraction", "ridge_period_px",
         "minutiae_count", "minutiae_density", "bifurcation_ratio",
         "glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation",
         "glcm_entropy", "lbp_entropy", "lbp_uniformity"]
TABULAR = ["pattern_code", "ridgecount", "hand_R"]
DEMO = ["age", "gender_M"]
FEATURE_SETS = {
    "image": IMAGE,
    "image_tabular": IMAGE + TABULAR,
    "all": IMAGE + TABULAR + DEMO,
    "demo": DEMO,
}


def build_model(seed=42):
    return Pipeline([("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                    class_weight="balanced",
                                                    random_state=seed, n_jobs=-1))])


def plot_confusion(cm, labels, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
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
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data", default="data/dataset.csv")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="image_tabular")
    ap.add_argument("--target", default="category")
    ap.add_argument("--group", default="name")
    ap.add_argument("-m", "--model_out", default="models/model.joblib")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    df = pd.read_csv(args.data)
    features = FEATURE_SETS[args.features]
    df = df.dropna(subset=features + [args.target, args.group])
    X = df[features].values
    y = df[args.target].astype(str).values
    groups = df[args.group].values
    labels = sorted(np.unique(y))

    counts = pd.Series(y).value_counts()
    min_people = df.groupby(args.target)[args.group].nunique().min()
    n_splits = max(2, min(5, int(min_people)))

    base_acc = accuracy_score(y, DummyClassifier(strategy="most_frequent").fit(X, y).predict(X))

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    model = build_model(args.seed)
    y_oof = cross_val_predict(model, X, y, cv=cv, groups=groups, n_jobs=-1)
    oof_acc = accuracy_score(y, y_oof)
    oof_f1 = f1_score(y, y_oof, average="macro")
    cm = confusion_matrix(y, y_oof, labels=labels)
    report = classification_report(y, y_oof, labels=labels, zero_division=0)

    model.fit(X, y)
    joblib.dump({"model": model, "features": features, "labels": labels,
                 "feature_set": args.features}, args.model_out)
    plot_confusion(cm, labels, os.path.join(args.outdir, f"confusion_{args.features}.png"),
                   f"Out-of-fold confusion [{args.features}]")

    summary = {
        "feature_set": args.features, "features": features,
        "n_rows": int(len(df)), "n_people": int(df[args.group].nunique()),
        "n_classes": len(labels), "cv_folds": n_splits,
        "baseline_accuracy": round(float(base_acc), 4),
        "grouped_cv_accuracy": round(float(oof_acc), 4),
        "grouped_cv_macro_f1": round(float(oof_f1), 4),
        "lift_over_baseline": round(float(oof_acc - base_acc), 4),
    }
    with open(os.path.join(args.outdir, f"metrics_{args.features}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 70)
    print(f"OCCUPATION CLASSIFIER  [feature set: {args.features}]")
    print("=" * 70)
    print(f"rows={len(df)}  people={df[args.group].nunique()}  classes={len(labels)}  "
          f"grouped folds={n_splits}")
    print(f"features: {features}")
    print("-" * 70)
    print(f"baseline (majority '{counts.idxmax()}')     : {base_acc:.3f}")
    print(f"person-grouped CV accuracy         : {oof_acc:.3f}")
    print(f"person-grouped CV macro-F1         : {oof_f1:.3f}")
    print(f"lift over baseline                 : {oof_acc - base_acc:+.3f}")
    print("-" * 70)
    lift = oof_acc - base_acc
    if lift < 0.05:
        print("VERDICT: no meaningful signal beyond the majority class.")
    elif lift < 0.15:
        print("VERDICT: weak signal; check analyze.py's sex-controlled test before trusting it.")
    else:
        print("VERDICT: measurable signal (confirm it is not the age/gender confound).")
    print("-" * 70)
    print(report)
    print(f"saved model -> {args.model_out}")


if __name__ == "__main__":
    main()
