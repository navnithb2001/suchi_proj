"""
predict.py
----------
Predict occupational category for a fingerprint. Two modes:

  1. from an image (extracts ridge-wear features on the fly):
       python src/predict.py --image new_data/.../276.jpg
     (image-only model: train with `--features image` first.)

  2. from a feature CSV (a slice of data/dataset.csv works directly):
       python src/predict.py --csv data/dataset.csv

The model is 3-class (Heat Exposure / Students / Manual Labour) — the only
categories with images. Because the honest analysis shows the image features carry
little confound-free occupational signal, treat every prediction as low-confidence;
the full probability vector is printed so that uncertainty is visible.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd


def predict_rows(model, features, X):
    proba = model.predict_proba(X)
    classes = model.named_steps["clf"].classes_
    pred = classes[np.argmax(proba, axis=1)]
    return pred, proba, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", default="models/model.joblib")
    ap.add_argument("--image", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]

    if args.image:
        from feature_extraction import extract_features
        feats = extract_features(args.image)
        missing = [f for f in features if f not in feats]
        if missing:
            raise SystemExit(f"model needs non-image features not derivable from an image: "
                             f"{missing}. Retrain with `--features image`, or use --csv.")
        X = np.array([[feats[f] for f in features]], dtype=float)
        pred, proba, classes = predict_rows(model, features, X)
        print("extracted image features:")
        for f in features:
            print(f"  {f:28s} = {feats[f]}")
        print(f"\nPREDICTED CATEGORY: {pred[0]}")
        for cls, p in sorted(zip(classes, proba[0]), key=lambda t: -t[1]):
            print(f"  {cls:16s} {p:6.1%}  {'#' * int(round(p * 30))}")

    elif args.csv:
        df = pd.read_csv(args.csv)
        miss = [f for f in features if f not in df.columns]
        if miss:
            raise SystemExit(f"CSV missing model features: {miss}")
        X = df[features].values
        pred, proba, _ = predict_rows(model, features, X)
        out = pd.DataFrame({"predicted": pred, "confidence": np.round(proba.max(1), 3)})
        for c in ("sl_no", "name", "category"):
            if c in df.columns:
                out.insert(0, c, df[c].values)
        print(out.head(args.limit).to_string(index=False))
        if "category" in df.columns:
            print(f"\n(in-sample) accuracy: {(out['predicted']==out['category']).mean():.3f} "
                  f"— use train.py's grouped-CV number for an honest estimate")
    else:
        ap.error("provide --image or --csv")


if __name__ == "__main__":
    main()
