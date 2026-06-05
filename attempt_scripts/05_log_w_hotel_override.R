library(tidyverse)
library(tidymodels)
library(finetune)
library(doParallel)

cl <- makePSOCKcluster(parallel::detectCores() - 1)
registerDoParallel(cl)

train_raw <- read_csv("data/regression-problem-2026/train.csv")
test_raw  <- read_csv("data/regression-problem-2026/test.csv")

clean_data <- function(df, is_train = TRUE) {
  df |>
    mutate(
      # log10 scale for training — better for normal listings
      price = if (is_train) log10(parse_number(price)) else NA_real_,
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
      has_coffee      = as.numeric(str_detect(amenities_lower, "coffee")),
      has_bathtub     = as.numeric(str_detect(amenities_lower, "bathtub")),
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

set.seed(3012)
split     <- initial_split(df_train, prop = 0.9, strata = price)
reg_train <- training(split)
reg_folds <- vfold_cv(reg_train, v = 5, repeats = 3, strata = price)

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

# confirmed high-price hotel neighbourhoods from training data analysis:
# Near North Side: median $40k, 55% over $5k
# Kalorama Heights: median $40k, 85% over $5k
# West End DC: 67% over $5k
high_price_nbhds <- c(
  "Near North Side",
  "Kalorama Heights, Adams Morgan, Lanier Heights",
  "West End, Foggy Bottom, GWU"
)

make_submission <- function(fit, filename) {
  preds <- predict(fit, new_data = df_test)
  df_test |>
    select(id) |>
    bind_cols(preds) |>
    bind_cols(test_raw |> select(property_type, host_listings_count,
                                 number_of_reviews, neighbourhood_cleansed)) |>
    mutate(
      predicted = 10^.pred,
      predicted = pmax(predicted, 10),
      predicted = case_when(
        property_type == "Room in hotel" &
          host_listings_count > 500 &
          number_of_reviews < 20 &
          neighbourhood_cleansed %in% high_price_nbhds ~ 40000,
        TRUE ~ predicted
      )
    ) |>
    select(id, predicted) |>
    write_csv(filename)
}

dir.create("submissions", showWarnings = FALSE)
make_submission(fit_winner,  "submissions/submission_log_1.csv")
make_submission(fit_runner,  "submissions/submission_log_2.csv")

stopCluster(cl)