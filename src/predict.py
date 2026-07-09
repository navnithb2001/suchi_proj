"""
predict.py
----------
Predict occupational group for one or more people from their engineered
dermatoglyphic features, using the model saved by train.py.

Input is a CSV whose columns match the model's features (a slice of
data/real_features.csv works directly):

    python src/predict.py --csv data/real_features.csv

Prints each person's predicted occupation and confidence. Given that the study's
honest finding is that fingerprints barely beat chance, treat every prediction as
low-confidence — the probabilities are printed so that is visible.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Predict occupation from features")
    ap.add_argument("-m", "--model", default="models/model.joblib")
    ap.add_argument("--csv", required=True, help="CSV with the model's feature columns")
    ap.add_argument("--limit", type=int, default=20, help="max rows to print")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]

    df = pd.read_csv(args.csv)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise SystemExit(f"input CSV is missing model features: {missing}")

    X = df[features].values
    proba = model.predict_proba(X)
    classes = model.named_steps["clf"].classes_
    pred = classes[np.argmax(proba, axis=1)]
    conf = proba.max(axis=1)

    out = pd.DataFrame({
        "predicted": pred,
        "confidence": np.round(conf, 3),
    })
    if "name" in df.columns:
        out.insert(0, "name", df["name"].values)
    if "occupation" in df.columns:            # show truth if present
        out.insert(1, "actual", df["occupation"].values)
        acc = (out["predicted"] == out["actual"]).mean()
        print(out.head(args.limit).to_string(index=False))
        print(f"\n(in-sample) accuracy on this file: {acc:.3f}  "
              f"— use train.py's out-of-fold number for an honest estimate")
    else:
        print(out.head(args.limit).to_string(index=False))


if __name__ == "__main__":
    main()
