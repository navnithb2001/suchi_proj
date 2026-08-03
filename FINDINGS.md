# Findings: Do Fingerprint Images Predict Occupation?

Analysis of the image dataset (`new_data/`: 238 photographed ink prints from 47
people, 3 categories). Reproduce with `python src/analyze.py`. All accuracy figures
use **person-grouped** cross-validation (a person's fingers never span train/test).

## Summary

Image-derived features (ridge structure, minutiae, and **GLCM/LBP texture**) show
a **real but weak** association with occupational category that **does not survive
confound control**. Occupation in this sample is strongly confounded with **sex and
age**, and once those are removed (Heat vs. Manual Labour, both ~all-male) the image
features do not beat chance. The differences are best explained by **print-quality /
capture differences between groups**, not by occupational ridge wear.

> Adding GLCM texture features raised image-only accuracy from 0.56 to **0.60** and
> the texture features differ across groups even at person level (glcm_contrast,
> glcm_correlation p<0.001) — but every confound check below still fails, so the
> texture signal is most consistent with systematic capture differences per group,
> not skin change. See `src/statistics.py` output in `outputs/statistics_report.txt`.

## Evidence

### 1. Several image features differ across groups — but so do age and gender

One-way ANOVA across the 3 categories:

| Feature | F | p | Differs? |
|---|---|---|---|
| gender_M | 213.7 | <0.001 | **YES (confounder)** |
| age | 65.4 | <0.001 | **YES (confounder)** |
| ink_area_fraction | 23.6 | <0.001 | yes |
| ridge_break_index | 16.4 | <0.001 | yes |
| minutiae_visibility | 5.3 | 0.006 | yes |
| ridge_thickness_ratio | 5.3 | 0.006 | yes |
| ridge_orientation_coherence | 3.6 | 0.029 | yes |
| ridge_period_px | 0.6 | 0.56 | no |
| ridgecount / pattern / hand | — | >0.12 | no |

The image features do differ across groups — but the demographic confounders differ
far more strongly (gender F = 214).

### 2. Demographics beat fingerprints, and fingerprints add nothing to them

Person-grouped CV, baseline (majority class) = 0.492:

| Feature set | Accuracy | Macro-F1 |
|---|---|---|
| Image features only (incl. GLCM/LBP) | 0.601 | 0.46 |
| Image + tabular | 0.601 | 0.43 |
| **Age + gender only** | **0.769** | 0.72 |
| Image + tabular + age + gender | 0.739 | 0.67 |

Age + gender alone (0.77) far exceed image features (0.60), and adding image
features to demographics does not improve — it slightly lowers — accuracy.

**Chi-square (pattern type × occupation, all 820 fingers):** χ²=16.7, p=0.033, but
Cramér's V = 0.11 — statistically significant only because N is large; the effect
size is **negligible**. Pattern type does not meaningfully track occupation.

### 3. The image features are NOT a simple sex proxy...

Predicting **gender** from the image features (grouped CV) gives 0.58 vs a 0.59
baseline — i.e. at chance. So the modest 3-class signal is *not* just the model
reading sex off the ridges. That points the finger at something else that differs
by group...

### 4. ...it is most likely print quality, not wear

`ridge_break_index` is **highest for Students** (1.38) and lowest for Heat Exposure
(0.88). A ridge-wear hypothesis predicts the opposite (manual/heat work should
break ridges more, students least). Inspection of the debug overlays shows the
"breaks" are largely **spurious minutiae from smudged / over-inked prints**. So
this feature tracks **capture quality**, which happened to differ by group, not
occupational damage.

### 5. Sex-controlled test: no occupational signal

Restricting to **Heat Exposure vs. Manual Labour** (both ~all male, so sex is held
roughly constant), image features give **0.724 accuracy vs. a 0.807 baseline** —
below chance, even with the texture features added. With the sex confound removed,
the image features do not distinguish the two occupational groups.

## Why a clean result is hard here

1. **Confounding**: Students ≈ young females; workers ≈ older males. Occupation,
   sex, and age move together.
2. **Coverage**: only 3 of 5 categories have images; Manual Labour has just 9
   people (28 fingers) and is never reliably predicted (F1 = 0.00).
3. **Uncalibrated capture**: phone photos of ink prints, no known scale, variable
   inking/pressure/lighting — quality varies systematically enough to masquerade
   as signal.
4. **Spurious minutiae**: adaptive thresholding on noisy photos over-detects ridge
   endings, so break-based features are noisy.

## Recommendations

- **Report the weak, confounded result honestly.** State image-only accuracy (0.56)
  against baseline (0.49) *and* demographics-only (0.77), and the failed
  sex-controlled test. Do not claim fingerprints reveal occupation.
- **Control the confounds by design**: collect groups **matched on sex and age**,
  and enough people per group (Manual/Office/Chemical are far too small).
- **Standardise capture**: same scanner/DPI, same inking protocol, so `ridge_break`
  and density reflect skin, not smudging. A calibrated scan would also make the
  millimetre features (thickness, ridges/5 mm) meaningful.
- **The cleanest sub-question** the current data can pose is Heat vs. Manual (both
  male); even there, more samples are needed before trusting any difference.
