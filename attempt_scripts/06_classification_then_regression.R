library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

train_raw <- read_csv("data/regression-problem-2026/train.csv")
test_raw  <- read_csv("data/regression-problem-2026/test.csv")

# ── Cleaning ───────────────────────────────────────────────────────────────────
clean_data <- function(df, is_train = TRUE) {
  df |>
    mutate(
      price = if (is_train) parse_number(price) else NA_real_,
      host_response_rate   = parse_number(host_response_rate),
      host_acceptance_rate = parse_number(host_acceptance_rate),
      bathrooms_lower = str_to_lower(bathrooms_text) |>
        str_replace("half-bath", "0.5 bath"),
      num_bath    = parse_number(bathrooms_lower),
      shared_bath = as.numeric(str_detect(bathrooms_lower, "shared")),
      amenities_lower = str_to_lower(amenities),
      num_amenities   = str_count(amenities, ",") + 1L,
      has_pool        = as.numeric(str_detect(amenities_lower, "pool")),
      has_gym         = as.numeric(str_detect(amenities_lower, "gym|fitness")),
      has_parking     = as.numeric(str_detect(amenities_lower, "parking")),
      has_washer      = as.numeric(str_detect(amenities_lower, "washer")),
      has_ac          = as.numeric(str_detect(amenities_lower, "air conditioning")),
      has_hot_tub     = as.numeric(str_detect(amenities_lower, "hot tub")),
      has_workspace   = as.numeric(str_detect(amenities_lower, "dedicated workspace")),
      has_ev_charger  = as.numeric(str_detect(amenities_lower, "ev charger")),
      host_tenure_days      = as.numeric(as.Date("2025-01-01") - host_since),
      log_accommodates      = log1p(accommodates),
      beds_per_accommodates = beds / pmax(accommodates, 1),
      bath_per_accommodates = num_bath / pmax(accommodates, 1),
      is_entire_home        = as.numeric(str_detect(str_to_lower(room_type), "entire")),
      review_composite      = rowMeans(
        cbind(review_scores_rating, review_scores_cleanliness, review_scores_location),
        na.rm = TRUE
      ),
      luxury_score       = has_pool + has_hot_tub + has_gym + has_ev_charger,
      availability_ratio = availability_365 / 365,
      across(where(is.logical), as.numeric),
      across(where(is.character), as.factor)
    ) |>
    select(
      -bathrooms_lower, -amenities_lower,
      -maximum_maximum_nights, -maximum_nights_avg_ntm,
      -has_availability, -host_location, -host_verifications,
      -host_neighbourhood, -description, -host_about,
      -amenities, -bathrooms_text,
      -first_review, -last_review, -host_since
    )
}

df_train <- clean_data(train_raw, is_train = TRUE)
df_test  <- clean_data(test_raw,  is_train = FALSE) |> select(-price)

# ── Step 1: Label outliers in training data ────────────────────────────────────
# Outliers are listings with price == 40000 or price == 50000
df_train <- df_train |>
  mutate(is_outlier = factor(if_else(price %in% c(40000, 50000), "outlier", "normal")))

cat("Outlier counts:\n")
print(table(df_train$is_outlier))

# ── Step 2: Classification model to identify outliers ─────────────────────────
# drop price before classifier so test set (no price col) matches training
df_train_clf <- df_train |> select(-price)

clf_rec <- recipe(is_outlier ~ ., data = df_train_clf) |>
  step_rm(id) |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_other(all_nominal_predictors(), threshold = 0.01) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())

clf_spec <- rand_forest(trees = 500) |>
  set_engine("ranger") |>
  set_mode("classification")

clf_wf <- workflow() |>
  add_recipe(clf_rec) |>
  add_model(clf_spec)

set.seed(3012)
clf_fit <- fit(clf_wf, data = df_train_clf)

# ── Step 3: Predict outlier status on test set ─────────────────────────────────
test_outlier_pred <- predict(clf_fit, new_data = df_test, type = "class")$.pred_class
cat("\nPredicted outliers in test set:", sum(test_outlier_pred == "outlier"), "\n")

# ── Step 4: Regression model on normal listings only ─────────────────────────
df_train_normal <- df_train |>
  filter(is_outlier == "normal") |>
  mutate(log_price = log10(price)) |>
  select(-is_outlier, -price)

reg_rec <- recipe(log_price ~ ., data = df_train_normal) |>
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
  add_recipe(reg_rec) |>
  add_model(xgb_spec)

set.seed(3012)
folds <- vfold_cv(df_train_normal, v = 5, repeats = 3, strata = log_price)

xgb_res <- tune_race_anova(
  xgb_wf,
  resamples = folds,
  grid      = 30,
  metrics   = metric_set(mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

cat("\nBest XGBoost CV MAE (log scale):", show_best(xgb_res, metric = "mae", n = 1)$mean, "\n")

final_xgb_wf  <- finalize_workflow(xgb_wf, select_best(xgb_res, metric = "mae"))
final_xgb_fit <- fit(final_xgb_wf, data = df_train_normal)

# ── Step 5: Generate predictions ───────────────────────────────────────────────
# Normal listings: use regression model
df_test_normal <- df_test[test_outlier_pred == "normal", ]
df_test_outlier <- df_test[test_outlier_pred == "outlier", ]

reg_preds <- predict(final_xgb_fit, new_data = df_test_normal)$.pred

normal_sub <- df_test_normal |>
  select(id) |>
  mutate(predicted = 10^reg_preds)

# Outlier listings: 0 reviews → $40k, >0 reviews → $50k
outlier_sub <- df_test_outlier |>
  select(id, number_of_reviews) |>
  mutate(predicted = if_else(number_of_reviews == 0, 40000, 50000)) |>
  select(id, predicted)

cat("\nOutlier predictions:\n")
print(table(outlier_sub$predicted))

# Combine
submission <- bind_rows(normal_sub, outlier_sub) |>
  arrange(id)

cat("\nFinal submission stats:\n")
print(summary(submission$predicted))
cat("Rows:", nrow(submission), "\n")

dir.create("submissions", showWarnings = FALSE)
write_csv(submission, "submissions/submission_clf_reg.csv")
 
stopCluster(cl) 

################## RF MODEL

# RF on normal listings only
rf_spec <- rand_forest(trees = 1000, mtry = tune(), min_n = tune()) |>
  set_engine("ranger", num.threads = parallel::detectCores() - 1) |>
  set_mode("regression")

rf_wf <- workflow() |>
  add_recipe(reg_rec) |>
  add_model(rf_spec)

set.seed(3012)
rf_res <- tune_grid(
  rf_wf,
  resamples = folds,
  grid      = 15,
  metrics   = metric_set(mae),
  control   = control_grid(verbose = TRUE, save_pred = TRUE)
)

cat("RF CV MAE:", show_best(rf_res, metric = "mae", n = 1)$mean, "\n")

final_rf_wf  <- finalize_workflow(rf_wf, select_best(rf_res, metric = "mae"))
final_rf_fit <- fit(final_rf_wf, data = df_train_normal)

rf_preds <- predict(final_rf_fit, new_data = df_test_normal)$.pred

normal_sub_rf <- df_test_normal |>
  select(id) |>
  mutate(predicted = 10^rf_preds)

submission_rf <- bind_rows(normal_sub_rf, outlier_sub) |>
  arrange(id)

summary(submission_rf$predicted)
write_csv(submission_rf, "submissions/submission_clf_rf.csv")