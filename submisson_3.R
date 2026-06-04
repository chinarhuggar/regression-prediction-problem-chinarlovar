library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

# ── 1. Load cleaned data ───────────────────────────────────────────────────────
load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# sanity check — price must be in log10 scale (range ~0.9 to 4.7, not dollars)
# if this prints values like 100, 200, 500 you have a cleaning problem
stopifnot(max(df_train_cleaned$price) < 10)

# ── 2. Recipe ──────────────────────────────────────────────────────────────────
rec <- recipe(price ~ ., data = df_train_cleaned) |>
  step_rm(
    id, amenities, description, host_about,
    host_neighbourhood, host_location, host_verifications,
    bathrooms_text, first_review, last_review, host_since
  ) |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_other(all_nominal_predictors(), threshold = 0.01) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_corr(all_numeric_predictors(), threshold = 0.95)

# ── 3. CV folds ────────────────────────────────────────────────────────────────
set.seed(2026)
folds <- vfold_cv(df_train_cleaned, v = 5, repeats = 3, strata = price)

# ── 4. XGBoost ─────────────────────────────────────────────────────────────────
xgb_spec <- boost_tree(
  trees          = tune(),
  learn_rate     = tune(),
  tree_depth     = tune(),
  min_n          = tune(),
  loss_reduction = tune(),
  sample_size    = tune(),
  mtry           = tune()
) |>
  set_engine("xgboost", nthread = parallel::detectCores() - 1) |>
  set_mode("regression")

xgb_wf <- workflow() |>
  add_recipe(rec) |>
  add_model(xgb_spec)

set.seed(2026)
xgb_res <- tune_race_anova(
  xgb_wf,
  resamples = folds,
  grid      = 30,
  metrics   = metric_set(mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

# ── 5. Random Forest ───────────────────────────────────────────────────────────
rf_spec <- rand_forest(
  trees = 1000,
  mtry  = tune(),
  min_n = tune()
) |>
  set_engine("ranger", importance = "impurity", num.threads = parallel::detectCores() - 1) |>
  set_mode("regression")

rf_wf <- workflow() |>
  add_recipe(rec) |>
  add_model(rf_spec)

set.seed(5677)
rf_res <- tune_grid(
  rf_wf,
  resamples = folds,
  grid      = 15,
  metrics   = metric_set(mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
)

# ── 6. Compare CV MAE and pick winner ─────────────────────────────────────────
xgb_mae <- show_best(xgb_res, metric = "mae", n = 1)$mean
rf_mae  <- show_best(rf_res,  metric = "mae", n = 1)$mean

# winner is whichever has lower cross-validated MAE (still in log10 scale here)
winner_wf <- if (xgb_mae <= rf_mae) {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
} else {
  finalize_workflow(rf_wf,  select_best(rf_res,  metric = "mae"))
}

runner_up_wf <- if (xgb_mae <= rf_mae) {
  finalize_workflow(rf_wf,  select_best(rf_res,  metric = "mae"))
} else {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
}

# ── 7. Refit both on ALL training data ────────────────────────────────────────
# critical: refit on full df_train_cleaned, not just the tuning split
set.seed(5677)
fit_winner   <- fit(winner_wf,    data = df_train_cleaned)
fit_runner   <- fit(runner_up_wf, data = df_train_cleaned)

# ── 8. Predict and back-transform ─────────────────────────────────────────────
make_submission <- function(fit, test_data, filename) {
  preds <- predict(fit, new_data = test_data)
  
  # sanity check — .pred should be in log10 scale (~1 to 4), not dollars
  stopifnot(median(preds$.pred) < 10)
  
  sub <- test_data |>
    select(id) |>
    bind_cols(preds) |>
    # back-transform from log10 to dollars
    mutate(predicted = 10^.pred) |>
    select(id, predicted)
  
  dir.create("submissions", showWarnings = FALSE)
  write_csv(sub, filename)
  sub
}

sub_1 <- make_submission(fit_winner,  df_test_cleaned, "submissions/submission_1_winner.csv")
sub_2 <- make_submission(fit_runner,  df_test_cleaned, "submissions/submission_2_runner_up.csv") 

stopCluster(cl)