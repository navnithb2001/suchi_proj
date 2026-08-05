"""
export_image_features.py
------------------------
Export ONE tidy per-image table covering every dependent variable in the study
protocol (Pattern type -> LBP), one row per fingerprint image.

Columns are named as in the protocol and grouped: identifiers, Global, Ridge,
Minutiae, Quality, Texture. Variables that cannot be measured automatically from
these phone photos (scar_count, abrasion_score, callus_score) are included as EMPTY
columns for a human observer to fill in.

Reads:  data/dataset.csv (extracted features) + data/tabular_all.csv (pattern subtype)
Writes: data/image_features_full.csv   (open directly in Excel)
"""

from __future__ import annotations

import pandas as pd

# protocol name  ->  source column in data/dataset.csv  (None = manual entry)
MAPPING = {
    # ---- identifiers ----
    "image_file": None, "sl_no": "sl_no", "name": "name", "age": "age",
    "gender": "gender_M", "occupation": "category", "finger": None, "hand": "hand_R",
    # ---- Global features ----
    "pattern_type": "pattern", "pattern_subtype": None, "ridge_count": "ridgecount",
    "core_count": "core_count", "core_location_x": "core_x", "core_location_y": "core_y",
    "delta_count": "delta_count",
    # ---- Ridge features ----
    "ridge_density": "ridge_density_per_100px", "ridge_width": "ridge_thickness_px",
    "ridge_spacing": "ridge_period_px", "ridge_orientation": "ridge_orientation_deg",
    "ridge_clarity": "minutiae_visibility",
    # ---- Minutiae features ----
    "ridge_endings": "n_endings", "bifurcations": "n_bifurcations",
    "minutiae_count": "minutiae_count", "minutiae_density": "minutiae_density",
    # ---- Quality features ----
    "fingerprint_quality_score": "fingerprint_quality_score",
    "scar_count": None, "abrasion_score": None,
    "ridge_discontinuity": "ridge_break_index", "callus_score": None,
    # ---- Image texture features ----
    "contrast": "glcm_contrast", "energy": "glcm_energy",
    "homogeneity": "glcm_homogeneity", "entropy": "glcm_entropy",
    "correlation": "glcm_correlation",
    "lbp_entropy": "lbp_entropy", "lbp_uniformity": "lbp_uniformity",
}
MANUAL = ["scar_count", "abrasion_score", "callus_score"]

# column -> (protocol group, description / unit)
DICT = {
    "image_file": ("id", "image filename (<serial>.jpg)"),
    "sl_no": ("id", "serial number linking image to Excel row"),
    "name": ("id", "participant name"),
    "age": ("id", "age in years"),
    "gender": ("id", "M / F"),
    "occupation": ("id", "occupational category (label)"),
    "finger": ("id", "finger position code (LRP, LP, ... RLP)"),
    "hand": ("id", "Left / Right"),
    "pattern_type": ("Global", "loop / whorl / arch (examiner)"),
    "pattern_subtype": ("Global", "detailed pattern text (examiner)"),
    "ridge_count": ("Global", "examiner ridge count"),
    "core_count": ("Global", "number of cores (Poincare index) — approximate"),
    "core_location_x": ("Global", "core x, 0-1 of ROI width"),
    "core_location_y": ("Global", "core y, 0-1 of ROI height"),
    "delta_count": ("Global", "number of deltas (Poincare index) — approximate"),
    "ridge_density": ("Ridge", "ridges per 100 px (uncalibrated, not per mm)"),
    "ridge_width": ("Ridge", "mean ridge width in px (uncalibrated)"),
    "ridge_spacing": ("Ridge", "ridge period/spacing in px (uncalibrated)"),
    "ridge_orientation": ("Ridge", "dominant ridge orientation in degrees (0-180)"),
    "ridge_clarity": ("Ridge", "0-1 clarity index (coherence x contrast)"),
    "ridge_endings": ("Minutiae", "number of ridge endings"),
    "bifurcations": ("Minutiae", "number of bifurcations"),
    "minutiae_count": ("Minutiae", "endings + bifurcations"),
    "minutiae_density": ("Minutiae", "minutiae per 1000 px of ridge length"),
    "fingerprint_quality_score": ("Quality", "0-100 composite quality"),
    "scar_count": ("Quality", "MANUAL — score by observer"),
    "abrasion_score": ("Quality", "MANUAL — score by observer"),
    "ridge_discontinuity": ("Quality", "break index: endings per ridge-spacing of ridge length"),
    "callus_score": ("Quality", "MANUAL — score by observer"),
    "contrast": ("Texture", "GLCM contrast"),
    "energy": ("Texture", "GLCM energy (angular second moment)"),
    "homogeneity": ("Texture", "GLCM homogeneity"),
    "entropy": ("Texture", "GLCM entropy"),
    "correlation": ("Texture", "GLCM correlation"),
    "lbp_entropy": ("Texture", "entropy of uniform-LBP histogram"),
    "lbp_uniformity": ("Texture", "uniformity of uniform-LBP histogram"),
}


def clean_subtype(x):
    s = str(x).strip().lower()
    return {"nan": ""}.get(s, s).replace("doble", "double").replace("loopwhorl", "loop whorl")


def main():
    df = pd.read_csv("data/dataset.csv")
    tab = pd.read_csv("data/tabular_all.csv").set_index("sl_no")

    out = pd.DataFrame()
    for name, src in MAPPING.items():
        if name == "image_file":
            out[name] = df["sl_no"].astype(int).astype(str) + ".jpg"
        elif name == "gender":
            out[name] = df["gender_M"].map({1: "M", 0: "F"})
        elif name == "hand":
            out[name] = df["hand_R"].map({1: "Right", 0: "Left"})
        elif name == "finger":
            out[name] = df["sl_no"].map(tab["finger"]).values
        elif name == "pattern_subtype":
            out[name] = df["sl_no"].map(tab["pattern_raw"]).map(clean_subtype).values
        elif name in MANUAL:
            out[name] = ""                       # for manual scoring
        else:
            out[name] = df[src].values

    path = "data/image_features_full.csv"
    out.to_csv(path, index=False)

    # also write an Excel workbook with a data-dictionary sheet
    xlsx = "data/image_features_full.xlsx"
    ddict = pd.DataFrame(
        [{"column": c, "group": DICT.get(c, ("", ""))[0],
          "description": DICT.get(c, ("", ""))[1]} for c in out.columns])
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xl:
            out.to_excel(xl, sheet_name="per_image_data", index=False)
            ddict.to_excel(xl, sheet_name="data_dictionary", index=False)
        print(f"wrote Excel -> {xlsx} (sheets: per_image_data, data_dictionary)")
    except Exception as e:
        print(f"(Excel export skipped: {e})")

    print(f"wrote {len(out)} images x {out.shape[1]} columns -> {path}")
    print("\ncolumn groups:")
    print("  identifiers :", "image_file, sl_no, name, age, gender, occupation, finger, hand")
    print("  Global      :", "pattern_type, pattern_subtype, ridge_count, core_count, "
          "core_location_x/y, delta_count")
    print("  Ridge       :", "ridge_density, ridge_width, ridge_spacing, ridge_orientation, ridge_clarity")
    print("  Minutiae    :", "ridge_endings, bifurcations, minutiae_count, minutiae_density")
    print("  Quality     :", "fingerprint_quality_score, scar_count*, abrasion_score*, "
          "ridge_discontinuity, callus_score*   (* = fill in manually)")
    print("  Texture     :", "contrast, energy, homogeneity, entropy, correlation, "
          "lbp_entropy, lbp_uniformity")
    print("\npreview (first 5 rows, key columns):")
    cols = ["image_file", "occupation", "pattern_type", "pattern_subtype", "ridge_count",
            "core_count", "delta_count", "ridge_density", "ridge_clarity",
            "minutiae_count", "fingerprint_quality_score", "contrast", "correlation"]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(out[cols].head().to_string(index=False))


if __name__ == "__main__":
    main()
