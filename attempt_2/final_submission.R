library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# ── Custom dollar MAE metric ───────────────────────────────────────────────────
# predictions and truth are in log10 scale inside CV folds;
# back-transform both to dollars before computing MAE so the model
# is penalized correctly for missing high-price listings
dollar_mae_vec <- function(truth, estimate, na_rm = TRUE, ...) {
  mae_vec(truth = 10^truth, estimate = 10^estimate, na_rm = na_rm)
}

dollar_mae <- new_numeric_metric(
  function(data, truth, estimate, na_rm = TRUE, ...) {
    numeric_metric_summarizer(
      name      = "dollar_mae",
      fn        = dollar_mae_vec,
      data      = data,
      truth     = !!rlang::enquo(truth),
      estimate  = !!rlang::enquo(estimate),
      na_rm     = na_rm
    )
  },
  direction = "minimize"
)

# ── Recipe ─────────────────────────────────────────────────────────────────────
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

# ── CV folds on full unfiltered data ──────────────────────────────────────────
set.seed(2026)
folds <- vfold_cv(df_train_cleaned, v = 5, repeats = 3, strata = price)

# ── XGBoost ────────────────────────────────────────────────────────────────────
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
  metrics   = metric_set(dollar_mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

# ── Random Forest ──────────────────────────────────────────────────────────────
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

set.seed(2026)
rf_res <- tune_grid(
  rf_wf,
  resamples = folds,
  grid      = 15,
  metrics   = metric_set(dollar_mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
)

# ── Pick winner ────────────────────────────────────────────────────────────────
xgb_best <- show_best(xgb_res, metric = "dollar_mae", n = 1)$mean
rf_best  <- show_best(rf_res,  metric = "dollar_mae", n = 1)$mean

winner_wf <- if (xgb_best <= rf_best) {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "dollar_mae"))
} else {
  finalize_workflow(rf_wf, select_best(rf_res, metric = "dollar_mae"))
}

runner_up_wf <- if (xgb_best <= rf_best) {
  finalize_workflow(rf_wf, select_best(rf_res, metric = "dollar_mae"))
} else {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "dollar_mae"))
}

# ── Refit on full training data ────────────────────────────────────────────────
set.seed(2026)
fit_winner  <- fit(winner_wf,    data = df_train_cleaned)
fit_runner  <- fit(runner_up_wf, data = df_train_cleaned)

# ── Generate submissions ───────────────────────────────────────────────────────
make_submission <- function(fit, test_data, filename) {
  preds <- predict(fit, new_data = test_data)
  stopifnot(median(preds$.pred) < 10)
  sub <- test_data |>
    select(id) |>
    bind_cols(preds) |>
    mutate(predicted = 10^.pred) |>
    select(id, predicted)
  dir.create("submissions", showWarnings = FALSE)
  write_csv(sub, filename)
  sub
}

sub_1 <- make_submission(fit_winner,  df_test_cleaned, "submissions/submission_final_1.csv")
sub_2 <- make_submission(fit_runner,  df_test_cleaned, "submissions/submission_final_2.csv")

stopCluster(cl)