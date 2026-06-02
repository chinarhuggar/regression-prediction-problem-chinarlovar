library(tidyverse)

df_train_raw <- read_csv("data/regression-problem-2026/train.csv") |>
  janitor::clean_names()

df_test_raw <- read_csv("data/regression-problem-2026/test.csv") |>
  janitor::clean_names()

clean_airbnb <- function(df, is_train = TRUE) {
  
  df <- df |>
    mutate(
      # replace "N/A" strings with true NA first so parsers below don't choke
      across(where(is.character), ~ na_if(.x, "N/A")),
      
      # parse price from "$119.00" to log10(dollars) — must happen before
      # the final across(is.character, as.factor) would convert it to a factor
      price = if (is_train) log10(parse_number(price)) else NA_real_,
      
      host_response_rate   = parse_number(host_response_rate),
      host_acceptance_rate = parse_number(host_acceptance_rate),
      
      # bathroom features derived from text
      bathrooms_text_lower = str_to_lower(bathrooms_text),
      num_bath             = parse_number(bathrooms_text_lower),
      shared_bath          = str_detect(bathrooms_text_lower, "shared"),
      
      # amenity count and binary flags — high signal for price
      amenities_lower = str_to_lower(amenities),
      num_amenities   = str_count(amenities, ",") + 1L,
      has_pool        = str_detect(amenities_lower, "pool"),
      has_gym         = str_detect(amenities_lower, "gym|fitness"),
      has_parking     = str_detect(amenities_lower, "parking"),
      has_washer      = str_detect(amenities_lower, "washer"),
      has_ac          = str_detect(amenities_lower, "air conditioning"),
      has_hot_tub     = str_detect(amenities_lower, "hot tub"),
      has_workspace   = str_detect(amenities_lower, "dedicated workspace"),
      has_ev_charger  = str_detect(amenities_lower, "ev charger"),
      has_coffee      = str_detect(amenities_lower, "coffee"),
      has_bathtub     = str_detect(amenities_lower, "bathtub"),
      
      # host tenure in days as a proxy for experience
      host_since       = as.Date(host_since),
      host_tenure_days = as.numeric(as.Date("2025-01-01") - host_since),
      
      across(where(is.logical), as.numeric),
      across(where(is.character), as.factor)
    ) |>
    select(-bathrooms_text_lower, -amenities_lower)
  
  # test data has no price column — drop the NA placeholder
  if (!is_train) {
    df <- df |> select(-price)
  }
  
  df
}

df_train_cleaned <- clean_airbnb(df_train_raw, is_train = TRUE)
df_test_cleaned  <- clean_airbnb(df_test_raw,  is_train = FALSE)

save(df_train_cleaned, file = "data/cleaned_rda/df_train_cleaned.rda")
save(df_test_cleaned,  file = "data/cleaned_rda/df_test_cleaned.rda")

