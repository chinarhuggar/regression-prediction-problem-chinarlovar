# Regression Prediction Problem — Airbnb Nightly Price

A Kaggle-style regression competition predicting the **nightly price of Airbnb listings**
from listing, host, and review features. Submissions are scored on **Mean Absolute
Error (MAE)** against a held-out test set of 5,738 listings.

The modeling insight is that the data contains two very different
subpopulations: ~8,500 normal listings and a tiny cluster of ~48 hotel-chain listings
priced at \$40,000–\$50,000/night. The final pipeline **classifies outliers first, then
regresses on normal listings**, rather than fitting one regression to everything.

---

## Repository structure

```
regression-prediction-problem-chinarlovar/
├── README.md                          # This file
├── regression-prediction-...Rproj     # RStudio project file
│
├── Ahmad_Zalal_regression_report.qmd  # Written report (Quarto source)
├── Ahmad_Zalal_regression_report.html # Written report (rendered, self-contained)
│
├── 01_initial_cleaning.R              # Step 1 — clean raw data → cleaned .rda
├── 02_data_splitting.R               # Step 2 — train/test split + CV folds
│
├── attempt_scripts/                   # Modeling attempts, in chronological order
│   ├── 03_model_submission.R          #   Plain regression (filtered training)
│   ├── 04_retrain.R                   #   Full-data retrain + manual hotel override
│   ├── 05_log_w_hotel_override.R      #   Log-scale price + hotel override
│   ├── 06_classification_then_regression.R  # Two-stage clf→reg (the key idea)
│   └── 07_clf_xgb.R                   #   Final two-stage models (XGB + RF)
│
├── data/
│   ├── regression-problem-2026/       # Raw competition data (read-only inputs)
│   │   ├── train.csv                  #   8,610 labeled listings, 57 features
│   │   ├── test.csv                   #   5,738 unlabeled listings to predict
│   │   ├── sample_submission.csv      #   Required output format (id, predicted)
│   │   └── data_dictionary.xlsx       #   Column definitions for the raw data
│   ├── cleaned_rda/                   # Intermediate objects from scripts 01–02
│   │   ├── df_train.rda               #   Cleaned full training set (price ≤ 354 filter)
│   │   ├── df_test.rda                #   Cleaned test set
│   │   ├── reg_train.rda              #   90% training split
│   │   ├── reg_test.rda              #   10% held-out split
│   │   └── reg_folds.rda             #   5-fold × 3-repeat CV resamples
│   └── submission.csv                 # A working/intermediate submission copy
│
└── submissions/                       # All generated prediction files (see below)
```

---

## Scripts

| Order | Script | What it does | Produces |
|-------|--------|--------------|----------|
| 1 | `01_initial_cleaning.R` | Parses/cleans raw CSVs, engineers features, filters extreme prices | `data/cleaned_rda/df_train.rda`, `df_test.rda` |
| 2 | `02_data_splitting.R` | 90/10 split stratified on price + 5×3 CV folds | `reg_train.rda`, `reg_test.rda`, `reg_folds.rda` |
| 3 | `attempt_scripts/07_clf_xgb.R` | **Final two-stage pipeline** (classifier + tuned XGB and RF regressors) | `submission_clf_xgb_v2.csv`, `submission_clf_rf_v2.csv` |

Scripts `03`–`06` are earlier attempts kept for documentation; they are **not** required
to reproduce the final submissions. They re-clean the raw data inline rather than
depending on the `.rda` files, so each is self-contained.

**Required packages:** `tidyverse`, `tidymodels`, `finetune`, `doParallel`, plus the
`xgboost` and `ranger` engines. Tuning runs in parallel across all but one core.

---

## Modeling approach (summary)

1. **Cleaning & feature engineering** (`01`): parse the dollar-string `price`; parse
   percentage strings; extract a numeric bathroom count and a shared-bath flag; build
   binary amenity flags (pool, gym, parking, washer, A/C, hot tub, workspace, EV
   charger, etc.); derive host tenure, log-accommodates, beds/bath-per-guest ratios,
   an entire-home flag, a composite review score, a luxury score, and an availability
   ratio. Drop leaky/low-quality columns (overflowed night limits, near-constant
   availability flag, free-text fields).
2. **Splitting** (`02`): price-stratified 90/10 split and repeated 5-fold CV, tuned on
   the training portion only.
3. **The key insight** (`06`, `07`): the \$40k–\$50k hotel-chain listings dominate MAE.
   They are near-perfectly separable (hosts with thousands of listings and few reviews),
   so a Random Forest classifier (~99.98% training accuracy) flags them first.
   Outliers get a deterministic price (\$40k if no reviews, \$50k otherwise); normal
   listings go to a regression model trained on **log10(price)**.
4. **Final models**: same classifier front-end, two regression back-ends —
   tuned **XGBoost** (primary submission) and tuned **Random Forest** (selected
   submission, kept as a hedge with a different inductive bias).

Full narrative, CV results, and reasoning are in
`Ahmad_Zalal_regression_report.html`.

---

## Submissions guide

The `submissions/` folder accumulates every attempt. *Roughly* chronological:

| File(s) | Source | Notes |
|---------|--------|-------|
| `submission_1.csv`, `submission_2.csv` (+ `_clean`, `_2.1`, `_2.2`) | `03` | Plain regression on price-filtered data; early baselines |
| `submission_sample_test.csv` | — | Format/sanity check against the sample submission |
| `submission_new_1.csv`, `submission_new_2.csv` | `04` | Full-data retrain with manual hotel override |
| `submission_hotel_fix.csv`, `submission_hotel_fix2.csv` | manual fixes | Iterations on the hotel-override rule |
| `submission_log_1.csv`, `submission_log_2.csv` | `05` | Log10-scale regression + hotel override |
| `submission_clf_reg.csv`, `submission_clf_rf.csv` | `06` | First two-stage (classify → regress) attempts |
| `submission_clf_xgb_v2.csv` | `07` | **Final — Model 1: classifier + tuned XGBoost (first selection)** |
| `submission_clf_rf_v2.csv` | `07` | **Final — Model 2: classifier + tuned Random Forest (second selection)** |
| `submission_final.csv` | — | Copy of the suspected (but not actual) final submission |

All submission files follow the required format: two columns, `id` and `predicted`.

---

## Notes

- Set `seed = 3012` (and `9999` in `07`) is used throughout for reproducibility.
- `data_dictionary.xlsx` documents the 57 raw columns (field, type, description).
- The rendered report (`.html`) is self-contained and can be opened directly in a
  browser without rebuilding.
