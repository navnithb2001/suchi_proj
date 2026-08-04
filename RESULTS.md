# Results & Interpretation

Consolidated results for the image dataset (238 fingerprints, 47 people, 3
occupational categories: Heat Exposure, Students, Manual Labour). Reproduce with
`python src/statistics.py`, `python src/regression.py`, `python src/analyze.py`.
All inferential tests are **person-level** (47 independent people) unless stated,
so p-values aren't inflated by using 10 correlated fingers per person.

---

## 1. Statistical analysis (`src/statistics.py`)

**Chi-square — pattern type × occupation** (all 820 fingers): χ² = 16.7, p = 0.033,
but **Cramér's V = 0.11** (negligible). Significant only because N is large; pattern
type does not meaningfully track occupation.

**ANOVA / Kruskal-Wallis across occupations** — at person level, **9 of 18** image
features differ (p < 0.05): ridge_break_index, ink_area_fraction, minutiae_density,
bifurcation_ratio, and all five GLCM texture features.

**t-test, males vs females**: ink_area_fraction (p<0.001), ridge_break_index
(p<0.001) and ridge_thickness_ratio (p=0.035) differ by sex — confirming that some
"occupation" features are partly **sex** features (Students ≈ female, workers ≈ male).

**Correlation with age** (proxy for experience — years not recorded): weak; no
feature strongly tracks age once groups are pooled.

---

## 2. Multiple linear regression (`src/regression.py`)

**Predicting fingerprint quality** — `quality ~ occupation + age + gender + ridge_count`:
R² = 0.27, adj-R² = 0.18, model p = 0.021, but **no single predictor is significant**
(occupation p = 0.10 / 0.23). Quality is not explained by occupation once everything
is in the model.

**Predicting ridge discontinuity** — `ridge_break_index ~ occupation + age + gender +
ridge_count`: R² = 0.30, model p = 0.010, and **Manual Labour is significant**
(coef +0.48, p = 0.030) vs the Heat-Exposure reference. This is the **one genuinely
occupation-linked effect**: manual labourers show more ridge discontinuity, adjusting
for age/sex/ridge count — consistent with the wear hypothesis (but see the caveat: the
break index is also inflated by print smudging, and Students score high too).

---

## 3. How many variables predict occupation?

| Filter | # of 18 image features | which |
|---|---|---|
| Raw univariate difference (p<0.05) | **9** | break_index, ink_fraction, minutiae_density, bifurcation_ratio, 5×GLCM |
| **After controlling for age + gender** | **3** | ridge_break_index (0.035), ink_area_fraction (0.037), glcm_correlation (0.047) |
| After also correcting for multiple testing (Bonferroni p<0.0028) | **≈ 0** | none clears the bar |
| Jointly kept by a sparse (L1 LASSO) model | 5 | glcm_contrast, bifurcation_ratio, delta_count, ridge_orientation_coherence, glcm_energy |

**The 5 LASSO-selected features** (standardised multinomial logistic, C=0.5), with
signed coefficients showing what each separates:

| Feature | Heat Exposure | Manual Labour | Students | reads as |
|---|---|---|---|---|
| glcm_contrast | +0.53 | 0 | −0.48 | high in Heat, low in Students |
| bifurcation_ratio | +0.44 | 0 | −0.29 | high in Heat, low in Students |
| delta_count | 0 | −0.38 | 0 | lower in Manual Labour |
| ridge_orientation_coherence | 0 | −0.18 | +0.19 | low Manual, high Students |
| glcm_energy | 0 | 0 | +0.14 | slightly high in Students |

Four of the five mainly separate **Heat Exposure vs Students** — which is largely the
**male-older vs female-younger** contrast, i.e. the sex/age confound, not a proven
occupational effect. That `delta_count` (a genetic pattern trait, not wear) is
selected further shows the model leans on incidental group differences.

**Direct answer:** at face value ~9 fingerprint variables separate the groups, but
only **3 survive adjustment for sex and age**, and those three are borderline
(p ≈ 0.035–0.047) — **none survives correction for testing 18 features at once**. So,
statistically, **no fingerprint variable robustly and independently predicts
occupation** in this sample. The strongest single candidate is **ridge discontinuity
/ break index** (higher in Manual Labour).

**Machine-learning view** (`src/analyze.py`, person-grouped CV): all 18 image features
together give **0.60** accuracy vs a 0.49 baseline; **age+gender alone give 0.77** and
images add nothing on top; and in the sex-controlled Heat-vs-Manual test the image
features fall **below** baseline. Same conclusion as the statistics.

---

## 4. Overall conclusion

Fingerprint features show **weak, mostly confounded** differences between occupational
groups. The apparent signal is driven by (a) sex and age differences between groups
and (b) systematic print-quality differences, not by occupational ridge change. The
only effect with a plausible occupational reading — more ridge discontinuity in manual
labourers — is weak and not robust to multiple testing. **The data do not support a
claim that fingerprints predict occupation.**

---

## 5. How to improve this study (future work)

### Data collection (most important)
1. **Use a calibrated live-scan or 500–1000 dpi scanner**, not phone photos of ink
   prints. This removes the inking/smudging confound and makes millimetre features
   (ridge density per 5 mm, ridge width in mm) and singular points reliable.
2. **Balance the groups** — equal numbers per occupation; here Students = 41% and
   Manual Labour = 11%, and only 3 of 5 groups have images at all.
3. **Match or stratify on sex and age.** The current groups are almost perfectly
   confounded (Students young/female, workers older/male); until that is fixed, any
   "occupation" effect is unidentifiable from sex/age.
4. **Increase sample size** toward the protocol's 240–400, guided by a power analysis.
5. **Image every finger of every participant**, and record the **missing exposure
   variables**: years of experience, hours/day of manual work, glove use, dominant hand.
6. **Score scar / callus / abrasion manually** with a written rubric and two raters
   (report inter-rater reliability) — these can't be read off photos.

### Study design (biggest scientific leverage)
7. **Within-person control: compare dominant vs non-dominant hand.** Both hands share
   the same person's sex, age and genetics, but the dominant hand gets more
   occupational wear — this isolates the occupational effect from every person-level
   confound and is the single most powerful design change available.
8. **Longitudinal / before–after** sampling (e.g. new apprentices over 1–2 years)
   would show whether ridges actually change with exposure.

### Analysis
9. **Always report confound-adjusted results** (ANCOVA / multivariable models), not
   just raw group comparisons, and **correct for multiple comparisons** (FDR/Bonferroni).
10. **Mixed-effects models** with a random intercept per person to use all 10 fingers
    without inflating significance (cleaner than the person-mean aggregation used here).
11. **Report effect sizes** (Cramér's V, η², Cohen's d), not only p-values — large N
    makes trivial differences "significant".
12. **Deep learning (CNN)** only once the dataset is large and balanced; note it will
    exploit the same sex/age/quality confounds unless the design above removes them.
