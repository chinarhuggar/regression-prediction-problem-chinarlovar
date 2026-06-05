library(tidyverse)
library(tidymodels)
library(finetune)

load("data/cleaned_rda/reg_train.rda")
load("data/cleaned_rda/reg_folds.rda")
load("recipe/rec_full.rda")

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
  add_recipe(rec_full) |>
  add_model(xgb_spec)

# tune_race_anova eliminates poor candidates early — much faster than full grid
set.seed(2026)
xgb_res <- tune_race_anova(
  xgb_wf,
  resamples = reg_folds,
  grid      = 30,
  metrics   = metric_set(mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

best_xgb_params <- select_best(xgb_res, metric = "mae")

final_xgb_wf  <- finalize_workflow(xgb_wf, best_xgb_params)
final_xgb_fit <- fit(final_xgb_wf, data = reg_train)

dir.create("results", showWarnings = FALSE)
save(xgb_res,       file = "results/xgb_res.rda")
save(final_xgb_wf,  file = "results/final_xgb_wf.rda")
save(final_xgb_fit, file = "results/final_xgb_fit.rda")