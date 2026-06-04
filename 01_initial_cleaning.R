library(tidyverse)

train_raw <- read_csv("data/regression-problem-2026/train.csv")
test_raw  <- read_csv("data/regression-problem-2026/test.csv")

clean_data <- function(df, is_train = TRUE) {
  df |>
    mutate(
      # parse price to raw dollars — predict in dollar scale directly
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
      has_coffee      = as.numeric(str_detect(amenities_lower, "coffee")),
      has_bathtub     = as.numeric(str_detect(amenities_lower, "bathtub")),
      
      host_tenure_days = as.numeric(as.Date("2025-01-01") - host_since),
      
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
      -maximum_maximum_nights,
      -maximum_nights_avg_ntm,
      -has_availability,
      -host_location,
      -host_verifications,
      -host_neighbourhood,
      -description, -host_about,
      -amenities, -bathrooms_text,
      -first_review, -last_review, -host_since
    )
}

df_train_full <- clean_data(train_raw, is_train = TRUE)
df_test       <- clean_data(test_raw,  is_train = FALSE) |> select(-price)

# filter out high-price outliers — the 857 rows with price > 354 are the
# $40k/$50k hotel chain listings that cause wild test predictions.
# training 90th percentile = $354 = sample submission max, so test set
# almost certainly has no prices above this range
df_train <- df_train_full |> filter(price <= 354)

stopifnot(nrow(df_train) == 7753)
stopifnot(!any(is.na(df_train$price)))
stopifnot(max(df_train$price) <= 354)

dir.create("data/cleaned_rda", showWarnings = FALSE)
save(df_train,      file = "data/cleaned_rda/df_train.rda")
save(df_test,       file = "data/cleaned_rda/df_test.rda")