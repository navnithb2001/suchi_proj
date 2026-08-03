# Protocol → Implementation Mapping

How the project protocol maps onto what the **current data** (`new_data/`: 248
photographed ink prints, `MinorProject.xlsx`) actually supports. Legend:
✅ implemented · ⚠️ partial / proxy · ❌ needs data you don't have yet.

## Feature extraction (per fingerprint)

| Protocol feature | Status | Where / note |
|---|---|---|
| **Global** | | |
| Pattern type | ✅ | `pattern` (loop/whorl/arch) from Excel; used in chi-square |
| Pattern subtype | ⚠️ | raw had ulnar/radial/double-loop etc.; collapsed to 3 classes (can be preserved) |
| Ridge count | ✅ | `ridgecount` from Excel |
| Core location | ⚠️ | `core_count`, `core_location_x/y` via Poincaré index — **approximate** on smudged photos |
| Delta count | ⚠️ | `delta_count` via Poincaré index — approximate (orientation field smoothed to reduce spurious points) |
| **Ridge** | | |
| Ridge density | ⚠️ | `ridge_density` (ridges per 100 px) — **not** ridges/5 mm; no DPI/scale |
| Ridge orientation (value) | ✅ | `ridge_orientation` (dominant angle, degrees) |
| Ridge width | ✅ | `ridge_thickness_ratio` (scale-free), `ridge_thickness_px` (raw) |
| Ridge spacing | ✅ | `ridge_period_px` |
| Ridge orientation | ✅ | orientation field computed; `ridge_orientation_coherence` reported |
| Ridge clarity | ✅ | `minutiae_visibility` (coherence × contrast) |
| **Minutiae** | | |
| Ridge endings | ✅ | `n_endings` |
| Bifurcations | ✅ | `n_bifurcations` |
| Minutiae count | ✅ | `minutiae_count` |
| Minutiae density | ✅ | `minutiae_density` (per 1000 px ridge length) |
| **Quality** | | |
| Fingerprint quality score | ⚠️ | `minutiae_visibility` + coherence as proxy (no NFIQ) |
| Scar count | ❌ | needs manual annotation; not reliably auto-detected |
| Abrasion score | ❌ | manual |
| Ridge discontinuity | ✅ | `ridge_break_index` (proxy; noisy on photos) |
| Callus score | ❌ | manual |
| **Texture** | | |
| Contrast / Energy / Homogeneity / Entropy / Correlation | ✅ | `glcm_*` (GLCM over 4 angles, d=1–3) |
| LBP | ✅ | `lbp_entropy`, `lbp_uniformity` (uniform LBP, P=8,R=1) |

## Participant metadata

| Field | Status |
|---|---|
| Age, Gender, Occupation | ✅ in Excel |
| Finger (which of 10) | ✅ `finger` / `hand_R` |
| Years of experience | ❌ not collected (age used as a weak proxy) |
| Daily manual-work duration | ❌ not collected |
| Use of gloves | ❌ not collected |
| Dominant hand | ❌ not collected (finger hand ≠ dominant hand) |

## Statistical analysis (all in `src/statistics.py`)

| Protocol test | Status |
|---|---|
| Descriptives (mean/SD/median per group) | ✅ |
| Chi-square: pattern × occupation | ✅ (also reports Cramér's V effect size) |
| One-way ANOVA: feature × occupation | ✅ (per-finger **and** person-level) |
| Kruskal-Wallis (non-normal) | ✅ |
| Independent t-test: M vs F | ✅ |
| Pearson / Spearman: experience × ridge density | ⚠️ done with **age** (experience not in data) |
| Multiple linear regression: predict quality | ❌ not added (say if you want it) |

## Design gaps vs the protocol (important for the write-up)

| Protocol target | Actual | Consequence |
|---|---|---|
| 8 occupational groups | 5 categories, different taxonomy | can't match the listed groups |
| 30–50 per group, 240–400 total | 82 people; **only 47 imaged** | underpowered |
| all groups imaged | images for **3** of 5 groups only | image model is 3-class |
| balanced groups | Students 41% … Chemical 4% | severe imbalance |
| matched design | Students young/female, workers older/male | sex & age **confounded** with occupation |
| 500–1000 dpi scanner | phone photos of ink prints, no scale | mm features (ridges/5 mm, width in mm) not possible |

## What to collect next to actually answer the question

1. **Calibrated scans** (fixed DPI) → real ridge density in ridges/5 mm and width in mm.
2. **Balanced groups matched on sex and age** → remove the dominant confound.
3. **The missing metadata** (years of experience, gloves, work hours) → the
   correlation/regression objectives become possible.
4. **Manual quality scoring** (scar/callus/abrasion) by a trained observer, or a
   validated quality algorithm, since these can't be read off phone photos.
