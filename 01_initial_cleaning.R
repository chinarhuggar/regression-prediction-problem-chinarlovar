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

save(df_train, file = "data/cleaned_rda/df_train.rda")
save(df_test, file = "data/cleaned_rda/df_test.rda")