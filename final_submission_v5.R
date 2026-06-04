library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# ── Feature engineering ────────────────────────────────────────────────────────
engineer <- function(df) {
  df |>
    mutate(
      log_accommodates      = log1p(accommodates),
      beds_per_accommodates = beds / pmax(accommodates, 1),
      bath_per_accommodates = num_bath / pmax(accommodates, 1),
      is_entire_home        = as.numeric(str_detect(
        as.character(room_type), regex("entire", ignore_case = TRUE)
      )),
      review_composite      = (review_scores_rating +
                                 review_scores_cleanliness +
                                 review_scores_location) / 3,
      luxury_score          = as.numeric(has_pool) + as.numeric(has_hot_tub) +
        as.numeric(has_gym) + as.numeric(has_ev_charger),
      availability_ratio    = availability_365 / 365
    )
}

df_train_eng <- engineer(df_train_cleaned)
df_test_eng  <- engineer(df_test_cleaned)

# ── Recipe ─────────────────────────────────────────────────────────────────────
rec <- recipe(price ~ ., data = df_train_eng) |>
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
folds <- vfold_cv(df_train_eng, v = 5, repeats = 3, strata = price)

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
  metrics   = metric_set(mae),  # plain log mae — what worked for 321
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
  metrics   = metric_set(mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
) 

#### nn 

library(brulee)

nn_spec <- mlp(
  hidden_units = tune(),
  penalty      = tune(),
  epochs       = tune(),
  learn_rate   = tune()
) |>
  set_engine("brulee") |>
  set_mode("regression")

nn_wf <- workflow() |>
  add_recipe(rec |> step_normalize(all_numeric_predictors())) |>
  add_model(nn_spec)

set.seed(2026)
nn_res <- tune_race_anova(
  nn_wf,
  resamples = folds,
  grid      = 20,
  metrics   = metric_set(mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

# ── Pick winner ────────────────────────────────────────────────────────────────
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

# ── Refit on full training data ────────────────────────────────────────────────
set.seed(2026)
fit_winner  <- fit(winner_wf,    data = df_train_eng)
fit_runner  <- fit(runner_up_wf, data = df_train_eng)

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

sub_1 <- make_submission(fit_winner,  df_test_eng, "submissions/submission_v5_1.csv")
sub_2 <- make_submission(fit_runner,  df_test_eng, "submissions/submission_v5_2.csv")

stopCluster(cl)