library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")

# baseline linear model using the strongest predictors only
# run this first to get a valid submission on the leaderboard while tuning runs
rec_cheap <- recipe(
  price ~ accommodates + bedrooms + beds +
    listing_location + room_type + property_type +
    neighbourhood_cleansed + latitude + longitude +
    num_bath + shared_bath + num_amenities +
    number_of_reviews + review_scores_rating +
    host_tenure_days + instant_bookable,
  data = df_train_cleaned
) |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_other(all_nominal_predictors(), threshold = 0.01) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

wf_cheap <- workflow() |>
  add_recipe(rec_cheap) |>
  add_model(linear_reg() |> set_engine("lm"))

fit_cheap <- fit(wf_cheap, data = df_train_cleaned)

# back-transform from log10 to dollars; floor at $10 to prevent nonsense values
submission_cheap <- df_test_cleaned |>
  select(id) |>
  bind_cols(predict(fit_cheap, new_data = df_test_cleaned)) |>
  mutate(predicted = pmax(10^.pred, 10)) |>
  select(id, predicted)

dir.create("submissions", showWarnings = FALSE)
write_csv(submission_cheap, "submissions/submission_cheap_lm.csv")