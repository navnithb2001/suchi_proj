# Fingerprints → Occupational Group (Minor Project)

Image-based analysis of whether **fingerprint ridge-wear features predict a
person's occupational group**, using the photographed ink-print dataset in
`new_data/` (`MinorProject.xlsx` + 248 fingerprint images named by serial number).

## Headline finding

Image ridge-wear features give only a **weak** occupational signal that does **not
survive a confound check**. A demographics-only model (age + gender) reaches 0.77
accuracy; image features alone reach just 0.56 (baseline 0.49) and add nothing on
top of demographics. In the sex-controlled test (Heat vs. Manual Labour, both
~all-male) the image features fall *below* baseline. The most likely driver of the
small signal is **print-quality differences between groups**, not occupational
ridge wear. Full reasoning in [FINDINGS.md](FINDINGS.md).

| Model (person-grouped CV, 3 classes) | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (majority class) | 0.492 | — |
| Image features only (ridge + minutiae + GLCM/LBP) | 0.601 | 0.46 |
| Image + tabular | 0.601 | 0.43 |
| **Demographics only (age+gender)** | **0.769** | 0.72 |
| Image + tabular + demographics | 0.739 | 0.67 |

## The data

`new_data/MinorProject.xlsx` (Sheet1): **820 finger rows from 82 people**, long
format — one row per finger keyed by `Sl No`, matching an image `<Sl No>.jpg`.
Columns: NAME, AGE, GENDER, CATEGORY, FINGER, PATTERN, RIDGECOUNT.

Images are **blue ink prints on paper, phone-photographed** (uncalibrated scale, so
features are scale-invariant ratios, not millimetres). Only **238 of 820 fingers
(47 of 82 people) have an image, covering just 3 categories:**

| Category | imaged fingers | people |
|---|---|---|
| Heat Exposure | 117 | 18 |
| Students | 93 | 20 |
| Manual Labour | 28 | 9 |

(Office/IT and Chemical Exposure have **no** images.) The severe catch: Students
are ~90% female and young; the worker groups are ~90-100% male and older — so
occupation is heavily confounded with sex and age.

## Pipeline

```bash
pip install -r requirements.txt

python src/build_dataset.py            # images + xlsx -> data/dataset.csv (238 rows)
python src/export_image_features.py    # tidy per-image table of ALL protocol variables
python src/statistics.py               # chi-square / ANOVA / Kruskal / t-test / correlation
python src/regression.py               # multiple regression + "how many variables predict occupation"
python src/analyze.py                  # grouped-CV + confound tests (main ML result)
python src/train.py --features image           # honest test: image features only
python src/train.py --features image_tabular   # deliverable 3-class model
python src/predict.py --image "new_data/extracted/Minor project samples /276.jpg"
```

`build_dataset.py` expects the zip already extracted under `new_data/` (any
subfolder of `*.jpg`); it auto-discovers images by serial number.

## Image features (per fingerprint)

Extracted in [src/feature_extraction.py](src/feature_extraction.py) after isolating
the blue-ink print (excludes red/pencil finger labels) and tracing ridges:

- **Ridge/structure:** `ridge_thickness_ratio` (width/spacing), `ridge_break_index`,
  `minutiae_visibility`, `ridge_orientation_coherence`, `ink_area_fraction`,
  `ridge_period_px` (raw, not scale-calibrated).
- **Minutiae:** `minutiae_count`, `minutiae_density`, `bifurcation_ratio`.
- **Texture (GLCM):** `glcm_contrast`, `glcm_energy`, `glcm_homogeneity`,
  `glcm_correlation`, `glcm_entropy`. **LBP:** `lbp_entropy`, `lbp_uniformity`.

See [PROTOCOL.md](PROTOCOL.md) for how these map to the full study protocol (and
what the current data can't support). Save a debug overlay with
`python src/feature_extraction.py <img> --overlay out.png`.

## Files

| File | Role |
|---|---|
| `src/feature_extraction.py` | ink-print image → ridge + minutiae + GLCM/LBP features (+ overlay) |
| `src/build_dataset.py` | join images + xlsx → `data/dataset.csv` |
| `src/export_image_features.py` | tidy per-image table of every protocol variable → `data/image_features_full.csv` |
| `src/statistics.py` | protocol stats: chi-square, ANOVA, Kruskal-Wallis, t-test, correlation |
| `src/regression.py` | multiple linear regression + how many variables predict occupation |
| `src/analyze.py` | grouped-CV + sex-confound tests (the ML result) |
| `src/train.py` | train/evaluate (person-grouped CV, chance baseline) |
| `src/predict.py` | predict category from an image or feature CSV |
| `METHODOLOGY.md` | detailed methods + detailed results (for the report) |
| `RESULTS.md` | consolidated results + future-work suggestions (for the report) |
| `FINDINGS.md` | written interpretation for the project report |
| `PROTOCOL.md` | maps the full study protocol to what the current data supports |

## Important caveats

- **Person-grouped CV is mandatory.** Fingers from one person share age/gender/
  category; a random split leaks identity and inflates accuracy. All evaluation
  here groups by person.
- **Uncalibrated scale.** No known DPI, so only scale-invariant features are
  trustworthy; `ridge_period_px` may reflect camera distance, not ridge density.
- **Print-quality confound.** `ridge_break_index` is highest for Students, which is
  the opposite of a wear hypothesis and points to smudged prints inflating spurious
  minutiae — i.e. capture quality, not occupation.
- **Sex/age confound.** Report image-only accuracy against demographics-only, and
  lean on the Heat-vs-Manual (both male) test for a confound-free read.
