# Methodology & Detailed Results

Detailed write-up of methods and results for the study *"Relationship between
occupation and quantitative fingerprint characteristics."* Companion to
[RESULTS.md](RESULTS.md) (summary) and [PROTOCOL.md](PROTOCOL.md) (feature coverage).

---

## 1. Materials & data

- **Participants:** 82 individuals; 10 rolled ink fingerprints each recorded in an
  Excel sheet (820 finger records) with name, age, gender, occupational category,
  finger position, pattern type (loop/whorl/arch) and ridge count.
- **Images:** 248 fingerprints were photographed (blue ink on paper, smartphone
  camera, ≈1100–1280 px, uncalibrated) and named by serial number, linking each
  image to its Excel row.
- **Analysed subset:** 238 image-linked fingers from **47 people** across **3
  occupational categories** — Heat Exposure (117 fingers / 18 people), Students
  (93 / 20) and Manual Labour (28 / 9). Office/IT and Chemical Exposure had no
  images and were excluded from the image analysis.
- **Scale caveat:** because the photographs are uncalibrated (unknown DPI, variable
  camera distance), absolute millimetre measurements are not valid; features were
  therefore designed to be **scale-invariant ratios / dimensionless indices**
  wherever possible, and raw-pixel features are flagged as approximate.

## 2. Image pre-processing

1. **Down-scaling** to 600 px width for consistent processing.
2. **Ink segmentation:** the fingerprint is blue ink, whereas the handwritten
   finger labels are red pen / pencil. A blueness map `B − R` (channel difference)
   isolates the ink; the image is thresholded and the **largest connected
   component** is taken as the fingerprint region of interest (ROI), automatically
   excluding labels and paper. The ROI is morphologically closed, hole-filled and
   lightly eroded to trim ragged edges.
3. **Ridge intensity image:** the **red channel** (blue ink absorbs red, so ridges
   are dark on light paper) is used as the grayscale fingerprint.
4. **Normalisation** to a target mean/variance (Hong et al., 1998).

## 3. Feature extraction (per fingerprint) — `src/feature_extraction.py`

| # | Feature | Method |
|---|---|---|
| Orientation | ridge_orientation, coherence | gradient structure tensor; block-averaged; coherence = √((Gxx−Gyy)²+4Gxy²)/(Gxx+Gyy) |
| Frequency | ridge_period_px, ridge_density_per_100px | block projection perpendicular to ridge flow → dominant wavelength; density = 100 / period |
| Width | ridge_thickness_px, ridge_thickness_ratio | Euclidean distance transform on binarised ridges (skeleton value ≈ half-width); ratio = width / spacing (scale-free) |
| Minutiae | ridge_endings, bifurcations, minutiae_count, minutiae_density, bifurcation_ratio | crossing-number on the thinned skeleton (CN=1 ending, CN=3 bifurcation); density per 1000 px ridge length; ratio = bif / total |
| Discontinuity | ridge_break_index | ridge endings per ridge-spacing of ridge length (scale-free breakage index) |
| Singular pts | core_count, delta_count, core_x/y | Poincaré index on a Gaussian-smoothed block orientation field (+½ = core, −½ = delta, +1 = whorl centre); location normalised to ROI box |
| Clarity | minutiae_visibility, fingerprint_quality_score | 0.6·coherence + 0.4·contrast; quality = composite of coherence, contrast and ink coverage (0–100) |
| Texture (GLCM) | glcm_contrast/energy/homogeneity/correlation/entropy | grey-level co-occurrence matrix on a central all-ridge window, distances {1,2,3}, angles {0,45,90,135}°, 32 grey levels, averaged |
| Texture (LBP) | lbp_entropy, lbp_uniformity | uniform local binary pattern (P=8, R=1); Shannon entropy and uniformity of the code histogram |

Manual-only variables from the protocol (**scar count, abrasion score, callus
score**) cannot be read reliably from these photos and are left as blank columns for
observer scoring in [data/image_features_full.csv].

## 4. Unit of analysis & confound control

- Occupation is a **person-level** attribute, and the 10 fingers of one person are
  statistically dependent. Two safeguards were used:
  - **Inferential statistics** were computed on **person-level means** (47
    independent people), not on the 238 correlated fingers.
  - **Machine-learning** used **StratifiedGroupKFold grouped by person**, so no
    person's fingers appear in both training and test folds.
- **Age and sex are strong confounders** (Students young/female; workers older/male),
  so every occupational comparison is reported both unadjusted and **adjusted for age
  and gender**.

## 5. Statistical methods — `src/statistics.py`

- Descriptives (mean, SD, median) per occupation.
- **Chi-square** test of independence for pattern type × occupation, with **Cramér's
  V** effect size.
- **One-way ANOVA** (parametric) and **Kruskal-Wallis** (non-parametric) for each
  continuous feature across occupations; Shapiro-Wilk used to judge normality.
- **Independent (Welch) t-test** for each feature, males vs females.
- **Pearson and Spearman correlation** of each feature with age (used as a proxy for
  years of experience, which was not recorded).
- Significance threshold α = 0.05; because 18 features are tested, a **Bonferroni**
  threshold (0.05/18 ≈ 0.0028) is also reported.

## 6. Regression methods — `src/regression.py`

- **Multiple linear regression (OLS)**, person-level: `fingerprint_quality_score ~
  occupation + age + gender + ridge_count`, and the same model for
  `ridge_break_index`. Reported: R², adjusted R², overall F p-value, per-coefficient
  p-values.
- **Confound-adjusted feature test:** for each feature, two nested OLS models —
  `feature ~ age + gender` vs `feature ~ age + gender + occupation` — compared with
  an F-test (`anova_lm`); a significant result means occupation explains the feature
  *beyond* age and sex.
- **LASSO (L1-penalised) multinomial logistic regression:** features standardised,
  `C = 0.5`, `saga` solver; used to count and identify how many features are jointly
  retained (non-zero coefficient).

## 7. Machine-learning methods — `src/analyze.py`, `src/train.py`

- **Classifier:** RandomForest (500 trees, `min_samples_leaf=2`, balanced class
  weights) in a StandardScaler pipeline.
- **Feature sets compared:** image-only, image+tabular (pattern/ridgecount/hand),
  image+tabular+demographics, and demographics-only (age+gender).
- **Validation:** person-grouped stratified 5-fold cross-validation; metrics =
  accuracy and macro-F1; **baseline** = always predicting the majority class.
- **Confound probes:** (a) can image features predict **sex**? and (b) a
  **sex-controlled** classification of Heat Exposure vs Manual Labour (both ~all-male).

## 8. Software

Python 3.10 with OpenCV and scikit-image (image processing), NumPy/SciPy/pandas
(computation), scikit-learn (machine learning), statsmodels (regression), and
Matplotlib (plots).

---

## 9. Detailed results

### 9.1 Descriptive & univariate
- Person-level ANOVA/Kruskal: **9 of 18** image features differ across occupation
  (ridge_break_index, ink_area_fraction, minutiae_density, bifurcation_ratio, and all
  five GLCM features).
- Chi-square (pattern × occupation, 820 fingers): χ² = 16.7, p = 0.033, **Cramér's V
  = 0.11** (negligible effect).
- t-test M vs F: ink_area_fraction and ridge_break_index differ by sex (p < 0.001).

### 9.2 Multiple linear regression
| Outcome | R² | adj-R² | model p | significant predictor |
|---|---|---|---|---|
| fingerprint_quality_score | 0.27 | 0.18 | 0.021 | none individually |
| ridge_break_index | 0.30 | 0.21 | 0.010 | **Manual Labour** (+0.48, p = 0.030) |

The only occupation-linked effect: manual labourers show more ridge discontinuity,
adjusting for age, sex and ridge count (weak; partly a print-quality artefact).

### 9.3 How many variables predict occupation
9 differ univariately → **3** survive adjustment for age+gender (ridge_break_index,
ink_area_fraction, glcm_correlation, all borderline p ≈ 0.04) → **≈ 0** survive
Bonferroni correction. **LASSO retained 5:** glcm_contrast, bifurcation_ratio,
delta_count, ridge_orientation_coherence, glcm_energy — four of which mainly separate
Heat Exposure from Students, i.e. the sex/age contrast (see [RESULTS.md](RESULTS.md)
for the coefficient table).

### 9.4 Classification (person-grouped CV, 3 classes, baseline 0.49)
| Feature set | Accuracy | Macro-F1 |
|---|---|---|
| Image features only | 0.60 | 0.46 |
| Image + tabular | 0.60 | 0.43 |
| **Age + gender only** | **0.77** | 0.72 |
| Image + tabular + demographics | 0.74 | 0.67 |
| Sex-controlled (Heat vs Manual, image only) | 0.72 | (baseline 0.81) |

### 9.5 Conclusion
Fingerprint features show weak, largely **confounded** differences between
occupational groups; the signal is explained by sex, age and print quality rather
than occupational ridge change. No fingerprint variable robustly and independently
predicts occupation. See [RESULTS.md §5](RESULTS.md) for recommended improvements.
