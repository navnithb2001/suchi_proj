# Findings: Do Fingerprints Predict Occupation?

Analysis of `Minor Project Data_Categorized.xlsx` (91 people, 5 occupational
groups). Reproduce everything with `python src/analyze.py`.

## Summary

**No.** In this dataset, fingerprint (dermatoglyphic) features do not predict
occupational group. What little predictive power exists comes entirely from
**age** and **gender**, which are confounded with occupation in how the sample was
collected — not from any property of the ridges.

## Evidence

### 1. No fingerprint feature differs across occupations (ANOVA)

One-way ANOVA of each feature across the 5 occupations:

| Feature | p-value | Differs across jobs? |
|---|---|---|
| age | < 0.001 | **YES** (confounder) |
| gender_M | < 0.001 | **YES** (confounder) |
| n_fingers_recorded | 0.03 | trivial (recording completeness, not biology) |
| pattern_intensity_index | 0.14 | no |
| total_ridge_count | 0.19 | no |
| frac_whorls | 0.73 | no |
| frac_loops | 0.78 | no |
| mean_ridge_count | 0.86 | no |

Every genuine fingerprint feature (loop/whorl/arch proportions, ridge counts,
pattern intensity, asymmetry, whorl tracings) has p > 0.05 — statistically
indistinguishable across occupations. Only age and gender separate the groups.

### 2. A model on fingerprints alone loses to guessing

Cross-validated accuracy (4-fold, stratified; baseline = always predict the
majority class "Students" = 0.451):

| Feature set | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (majority class) | 0.451 | — |
| **Fingerprints only** | **0.407** | 0.218 |
| Age + gender only | 0.659 | 0.476 |
| Fingerprints + age + gender | 0.626 | 0.353 |

Two things stand out:
- Fingerprints alone score **below** the baseline — no usable signal.
- Age + gender alone score **higher** than fingerprints + age + gender. Adding the
  fingerprint features to demographics slightly *hurts*, i.e. they act as noise.

### 3. Feature importance is dominated by age

In the full model, `age` (importance 0.25) is ~2.6× the next feature and
`gender_M` (0.10) is second. Every fingerprint feature is minor and, per the
ANOVA, not individually significant.

## Why this happens

The occupational groups are strongly confounded with demographics:

| Group | mean age | % male |
|---|---|---|
| Students | 20 | 15% |
| Manual Labour | 39 | 77% |
| Heat Exposure | 25 | 92% |
| Office/IT | 39 | 50% |
| Chemical Exposure | 41 | 25% |

A classifier can score well above baseline just by learning "young → student,
older male → manual/heat". That is age/sex discrimination, not fingerprint
science.

## Limitations that make a positive result unlikely here

1. **Sample size**: 91 people for a 5-class problem is very small.
2. **Imbalance**: Chemical Exposure (n=4) and Office/IT (n=8) cannot be learned or
   validated; both get F1 = 0.00 in every run.
3. **Confounding**: age and sex are not matched across groups, so they dominate.
4. **Feature type**: pattern class + ridge count are *genetically determined and
   stable from birth*. They are not expected to change with occupation. The
   proposal's original hypothesis was about *acquired* wear (thickness, breaks,
   micro-damage, clarity), which requires ridge-image measurements this dataset
   does not contain.

## Recommendations

- **Report the null result honestly.** State the fingerprint-only accuracy (0.407)
  against the baseline (0.451) and the age/gender confound. This is a legitimate,
  defensible finding.
- **If the goal is to detect occupational wear**, collect actual fingerprint
  *images* and measure acquired features (ridge thickness, break density, minutiae
  clarity) — genetic pattern type will never show occupational effects.
- **If you keep pattern data**, you would need many more subjects with
  **balanced** groups **matched on age and sex**, so any occupational effect isn't
  swamped by demographics.
- **Control for confounders**: always report fingerprint-only performance
  alongside the demographics-included number, so reviewers can see what is really
  driving predictions.
