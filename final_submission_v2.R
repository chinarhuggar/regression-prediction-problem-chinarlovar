library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# ── Custom dollar MAE metric ───────────────────────────────────────────────────
dollar_mae_vec <- function(truth, estimate, na_rm = TRUE, ...) {
  mae_vec(truth = 10^truth, estimate = 10^estimate, na_rm = na_rm)
}
dollar_mae <- new_numeric_metric(
  function(data, truth, estimate, na_rm = TRUE, ...) {
    numeric_metric_summarizer(
      name     = "dollar_mae",
      fn       = dollar_mae_vec,
      data     = data,
      truth    = !!rlang::enquo(truth),
      estimate = !!rlang::enquo(estimate),
      na_rm    = na_rm
    )
  },
  direction = "minimize"
)

# ── Feature engineering ────────────────────────────────────────────────────────
engineer <- function(df) {
  df |>
    mutate(
      log_accommodates          = log1p(accommodates),
      beds_per_accommodates     = beds / pmax(accommodates, 1),
      bath_per_accommodates     = num_bath / pmax(accommodates, 1),
      is_entire_home            = as.numeric(str_detect(
        as.character(room_type), regex("entire", ignore_case = TRUE)
      )),
      review_composite          = (review_scores_rating +
                                     review_scores_cleanliness +
                                     review_scores_location) / 3,
      luxury_score              = as.numeric(has_pool) + as.numeric(has_hot_tub) +
        as.numeric(has_gym) + as.numeric(has_ev_charger),
      availability_ratio        = availability_365 / 365,
      is_hotel                  = as.numeric(property_type == "Room in hotel"),
      
      # Near North Side hotels: median training price = $40,000 (55% are $40k+)
      # Kalorama Heights hotels: median training price = $40,000 (85% are $40k+)
      # West End DC hotels: 67% are $40k+
      # Predicting the group median directly minimizes MAE for these clusters
      is_highprice_hotel_cluster = as.numeric(
        property_type == "Room in hotel" &
          neighbourhood_cleansed %in% c(
            "Near North Side",
            "Kalorama Heights, Adams Morgan, Lanier Heights",
            "West End, Foggy Bottom, GWU"
          )
      ),
      
      # log10(40000) = 4.602 — the median price for high-price hotel clusters
      # inject this directly as a feature so the model has a strong anchor
      hotel_cluster_anchor      = if_else(
        property_type == "Room in hotel" &
          neighbourhood_cleansed %in% c(
            "Near North Side",
            "Kalorama Heights, Adams Morgan, Lanier Heights",
            "West End, Foggy Bottom, GWU"
          ),
        4.602,  # log10(40000)
        0
      ),
      
      prop_room_interaction     = paste(
        as.character(property_type),
        as.character(room_type),
        sep = "_"
      )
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

# ── CV folds ───────────────────────────────────────────────────────────────────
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
  metrics   = metric_set(dollar_mae),
  control   = control_race(verbose = TRUE, save_pred = TRUE)
)

# ── Finalize and refit ─────────────────────────────────────────────────────────
final_wf  <- finalize_workflow(xgb_wf, select_best(xgb_res, metric = "dollar_mae"))
final_fit <- fit(final_wf, data = df_train_eng)

# ── Predict ────────────────────────────────────────────────────────────────────
preds <- predict(final_fit, new_data = df_test_eng)
stopifnot(median(preds$.pred) < 10)

sub <- df_test_eng |>
  select(id, property_type, neighbourhood_cleansed) |>
  bind_cols(preds) |>
  mutate(
    predicted = 10^.pred,
    
    # Post-processing override: directly assign the MAE-minimizing prediction
    # for hotel clusters where we know the median training price is $40,000.
    # Near North Side: 55% are $40k → predicting $40k beats predicting $270
    # Kalorama Heights: 85% are $40k → predicting $40k is clearly better
    # West End DC: 67% are $40k → predicting $40k is better
    predicted = case_when(
      property_type == "Room in hotel" &
        neighbourhood_cleansed == "Near North Side"
      ~ 40000,
      property_type == "Room in hotel" &
        neighbourhood_cleansed == "Kalorama Heights, Adams Morgan, Lanier Heights"
      ~ 40000,
      property_type == "Room in hotel" &
        neighbourhood_cleansed == "West End, Foggy Bottom, GWU"
      ~ 40000,
      TRUE ~ predicted
    )
  ) |>
  select(id, predicted)

dir.create("submissions", showWarnings = FALSE)
write_csv(sub, "submissions/submission_best.csv")

stopCluster(cl)