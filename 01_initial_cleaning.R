library(tidyverse) 

df_train <- read_csv("data/regression-problem-2026/train.csv") |> 
  janitor::clean_names() |>
  mutate(
    listing_location = factor(listing_location),
    price = parse_number(price)
  )

df_test <- read_csv("data/regression-problem-2026/test.csv") |> 
  janitor::clean_names() |> 
  mutate(
    listing_location = factor(listing_location)
  )

save(df_train, file = "data/cleaned_rda/df_train.rda")
save(df_test, file = "data/cleaned_rda/df_test.rda")