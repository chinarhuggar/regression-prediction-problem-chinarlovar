library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

load("data/cleaned_rda/df_train.rda")
load("data/cleaned_rda/df_test.rda")
load("data/cleaned_rda/reg_train.rda")
load("data/cleaned_rda/reg_folds.rda")

# predict in raw dollar scale
rec <- recipe(price ~ ., data = reg_train) |>
  step_rm(id) |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_other(all_nominal_predictors(), threshold = 0.01) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_corr(all_numeric_predictors(), threshold = 0.95)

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

set.seed(3012)
xgb_res <- tune_race_anova(
  xgb_wf,
  resamples = reg_folds,
  grid      = 30,
  metrics   = metric_set(mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

rf_spec <- rand_forest(
  trees = 1000,
  mtry  = tune(),
  min_n = tune()
) |>
  set_engine("ranger", importance = "impurity",
             num.threads = parallel::detectCores() - 1) |>
  set_mode("regression")

rf_wf <- workflow() |>
  add_recipe(rec) |>
  add_model(rf_spec)

set.seed(3012)
rf_res <- tune_grid(
  rf_wf,
  resamples = reg_folds,
  grid      = 15,
  metrics   = metric_set(mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
)

xgb_mae <- show_best(xgb_res, metric = "mae", n = 1)$mean
rf_mae  <- show_best(rf_res,  metric = "mae", n = 1)$mean

winner_wf <- if (xgb_mae <= rf_mae) {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
} else {
  finalize_workflow(rf_wf, select_best(rf_res, metric = "mae"))
}

runner_up_wf <- if (xgb_mae <= rf_mae) {
  finalize_workflow(rf_wf, select_best(rf_res, metric = "mae"))
} else {
  finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
}

set.seed(3012)
fit_winner  <- fit(winner_wf,    data = df_train)
fit_runner  <- fit(runner_up_wf, data = df_train)

make_submission <- function(fit, filename) {
  preds <- predict(fit, new_data = df_test)
  df_test |>
    select(id) |>
    bind_cols(preds) |>
    mutate(predicted = pmax(.pred, 10)) |>
    select(id, predicted) |>
    write_csv(filename)
}

dir.create("submissions", showWarnings = FALSE)
make_submission(fit_winner,  "submissions/submission_1.csv")
make_submission(fit_runner,  "submissions/submission_2.csv")

stopCluster(cl)