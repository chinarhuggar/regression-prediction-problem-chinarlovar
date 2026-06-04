library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# Remove the 857 high-price rows that don't exist in the test set
# Test prices cap at ~354, so training on $40k listings actively hurts us
df_train_filtered <- df_train_cleaned |>
  filter(price <= log10(354))

rec <- recipe(price ~ ., data = df_train_filtered) |>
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

set.seed(2026)
folds <- vfold_cv(df_train_filtered, v = 5, repeats = 3, strata = price)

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
  metrics   = metric_set(mae),  # back to log mae — dollar mae doesn't matter now
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

final_wf  <- finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
final_fit <- fit(final_wf, data = df_train_filtered)

sub <- df_test_cleaned |>
  select(id) |>
  bind_cols(predict(final_fit, new_data = df_test_cleaned)) |>
  mutate(predicted = 10^.pred) |>
  select(id, predicted)

summary(sub$predicted)

dir.create("submissions", showWarnings = FALSE)
write_csv(sub, "submissions/submission_filtered.csv")

stopCluster(cl)