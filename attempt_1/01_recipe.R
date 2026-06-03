library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train_cleaned.rda")

# latitude/longitude kept — tree models use them for spatial price effects
# neighbourhood_cleansed kept (120 levels) — rare levels collapsed by step_other
rec_full <- recipe(price ~ ., data = df_train_cleaned) |>
  
  # remove ID and raw text columns replaced by engineered features above
  step_rm(
    id,
    amenities,           # replaced by num_amenities + has_* binary flags
    description,
    host_about,
    host_neighbourhood,  # neighbourhood_cleansed is the geocoded clean version
    host_location,
    host_verifications,
    bathrooms_text,      # replaced by num_bath + shared_bath
    first_review,
    last_review,
    host_since           # replaced by host_tenure_days
  ) |>
  
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>            # handles unseen levels at predict time
  step_other(all_nominal_predictors(), threshold = 0.01) |>  # collapse levels < 1% of data
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>    # one-hot avoids ref-level issues in trees
  step_zv(all_predictors()) |>
  step_corr(all_numeric_predictors(), threshold = 0.95)      # removes near-duplicate numeric cols

dir.create("recipe", showWarnings = FALSE)
save(rec_full, file = "recipe/rec_full.rda")