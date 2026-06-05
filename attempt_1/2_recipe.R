library(tidyverse) 
library(tidymodels) 

load("data/cleaned_rda/df_train_cleaned.rda") 
rec_base <- recipe(price ~ ., data = df_train_cleaned) |> 
  step_rm(
          amenities, description, host_about, 
          host_neighborhood, 
          host_location, host_verifications
          ) 

save(rec_base, file = "recipe/rec_based.rda")