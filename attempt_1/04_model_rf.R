library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/reg_train.rda")
load("data/cleaned_rda/reg_folds.rda")
load("recipe/rec_full.rda")

rf_spec <- rand_forest(
  trees = 1000,   # fixed — stability plateaus well before 1000
  mtry  = tune(), # predictors sampled per split
  min_n = tune()  # minimum observations required to split a node
) |>
  set_engine("ranger", importance = "impurity", num.threads = parallel::detectCores() - 1) |>
  set_mode("regression")

rf_wf <- workflow() |>
  add_recipe(rec_full) |>
  add_model(rf_spec)

set.seed(5567)
rf_res <- tune_grid(
  rf_wf,
  resamples = reg_folds,
  grid      = 15,
  metrics   = metric_set(mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
)

best_rf_params <- select_best(rf_res, metric = "mae")

final_rf_wf  <- finalize_workflow(rf_wf, best_rf_params)
final_rf_fit <- fit(final_rf_wf, data = reg_train)

dir.create("results", showWarnings = FALSE)
save(rf_res,       file = "results/rf_res.rda")
save(final_rf_wf,  file = "results/final_rf_wf.rda")
save(final_rf_fit, file = "results/final_rf_fit.rda")
