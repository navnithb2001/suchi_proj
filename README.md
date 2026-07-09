# Fingerprints → Occupational Group (Minor Project)

A machine-learning analysis of whether **fingerprint (dermatoglyphic) features
predict a person's occupational group**, using the real study data in
`Minor Project Data_Categorized.xlsx`.

## Headline finding

**Fingerprint features do not predict occupation in this dataset.** A model using
only fingerprint features scores *below* the majority-class baseline. The apparent
accuracy only appears once **age and gender** are added — and those are confounders
(students are young; manual labourers are older men), not fingerprint effects.
Full reasoning in [FINDINGS.md](FINDINGS.md).

| Feature set | CV accuracy | vs. baseline (0.451) |
|---|---|---|
| Fingerprints only | **0.407** | worse than chance |
| Age + gender only | 0.659 | +0.21 |
| Fingerprints + age + gender | 0.626 | (lower than age+gender alone) |

## The data

`Minor Project Data_Categorized.xlsx`, Sheet1: **91 people**, each with 10 fingers
recorded as a *pattern* (loop / whorl / arch) and a *ridge count* (or whorl tracing
inner/outer/meet). Target = `OCCUPATION`, categorised into 5 groups:

| Occupation | n |
|---|---|
| Students | 41 |
| Manual Labour | 26 |
| Heat Exposure | 12 |
| Office/IT Professionals | 8 |
| Chemical Exposure | 4 |

(Sheet2 just maps specific jobs — Cook, Loco pilot, Postman … — to these groups.)

The dataset is small and very imbalanced; the two smallest groups (Chemical n=4,
Office/IT n=8) cannot be learned or validated reliably.

## Install & run

```bash
pip install -r requirements.txt

python src/load_real_data.py     # xlsx -> data/real_features.csv (91 people)
python src/analyze.py            # ANOVA + the accuracy comparison above (main result)
python src/train.py --drop-demographics   # honest test: fingerprints only
python src/train.py              # fingerprints + age + gender (shows the confound)
python src/predict.py --csv data/real_features.csv   # per-person predictions
```

## Engineered features (person level)

From the 10 fingers per person: pattern counts (`n_loops`, `n_whorls`, `n_arches`)
and fractions, `pattern_intensity_index` (2·whorls + loops), ridge-count summaries
(`total_ridge_count`, `mean/max/std`), whorl-tracing counts, left/right asymmetry,
plus `age` and `gender_M`. See [src/load_real_data.py](src/load_real_data.py).

## Files

| File | Role |
|---|---|
| `src/load_real_data.py` | parse & clean the xlsx into `data/real_features.csv` |
| `src/analyze.py` | ANOVA + feature-set accuracy comparison + importances (the result) |
| `src/train.py` | train/evaluate the classifier (out-of-fold, vs. baseline) |
| `src/predict.py` | predict occupation for people in a feature CSV |
| `FINDINGS.md` | written interpretation for the project report |

## What this means for the project

A null result is still a valid finding. To write it up honestly, report the
fingerprint-only accuracy against the baseline and note the age/gender confound.
If you want to *pursue* a signal, the realistic options are (a) collect many more
people with **balanced** groups and matched age/sex, or (b) switch to
image-based ridge metrics (thickness, break density, minutiae clarity) that this
categorical pattern data doesn't contain. Details in [FINDINGS.md](FINDINGS.md).
