library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train.rda")
load("data/cleaned_rda/df_test.rda")

# simple recipe

rec <- recipe(price ~ accommodates + bedrooms + beds + listing_location +
                room_type + number_of_reviews + review_scores_rating,
              data = df_train) |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors()) |>
  step_nzv(all_predictors())

# simple linear regression model

lm_spec <- linear_reg() |>
  set_engine("lm")

# workflow
wf <- workflow() |>
  add_recipe(rec) |>
  add_model(lm_spec)

# fit on full training data
final_fit <- fit(wf, data = df_train)

# predict on test set
predictions <- predict(final_fit, new_data = df_test) |>
  bind_cols(df_test |> select(id)) |>
  rename(predicted = .pred) |>
  select(id, predicted) |>
  mutate(predicted = pmax(predicted, 0))  # no negative prices

# save submission
write_csv(predictions, "data/submission.csv")