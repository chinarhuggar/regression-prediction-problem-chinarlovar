library(tidyverse)

df_train <- read_csv("data/regression-problem-2026/train.csv") |>
  janitor::clean_names() |>
  mutate(
    price = parse_number(price),
    across(where(~ is.character(.x)), ~ na_if(.x, "N/A")),
    host_response_rate = parse_number(host_response_rate),
    host_acceptance_rate = parse_number(host_acceptance_rate),
    across(where(~ is.character(.x)), as.factor)
  )

df_test <- read_csv("data/regression-problem-2026/test.csv") |>
  janitor::clean_names() |>
  mutate(
    across(where(~ is.character(.x)), ~ na_if(.x, "N/A")),
    host_response_rate = parse_number(host_response_rate),
    host_acceptance_rate = parse_number(host_acceptance_rate),
    across(where(~ is.character(.x)), as.factor)
  ) 

# clean training data 

df_train_cleaned <- df_train |> 
  mutate(
    price = parse_number(price), 
    host_response_rate = parse_number(host_acceptance_rate),
    host_acceptance_rate = parse_number(host_acceptance_rate), 
    bathrooms_text = str_remove_all(bathrooms_text, "[H|h]alf-bath", "0.5") |>
      str_to_lower(), 
    num_bath = parse_number(bathrooms_text), 
    shared_bath = str_detect(bathrooms_text, "shared")
    amenities = amenities |> str_remove_all(`[\\[\\\"\\]]`) |> 
      str_to_lower(),
    num_amenities = str_count(amenities, ",") + 1, 
    
    has_coffee = str_detect(amenitites, "Coffee"),
    across(where(is.logical), as.numeric), 
    across(where(is.character), as.factor)
  )

# factor column unique counts (maybe some should not be used?)

df_train_cleaned |> 
  summarise(across(where(is.factor), n_distinct)) |> 
  pivot_longer(
    cols = everything(),
    names_to = "column", 
    values_to = "count"
  ) |>
  arrange(count)






save(df_train, file = "data/cleaned_rda/df_train.rda")
save(df_test, file = "data/cleaned_rda/df_test.rda")