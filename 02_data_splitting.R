library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train_cleaned.rda")

# 90/10 split stratified on price to preserve its distribution
set.seed(5677)
reg_split <- initial_split(df_train_cleaned, strata = price, prop = 0.9)

reg_train <- training(reg_split)
reg_test  <- testing(reg_split)

save(reg_train, file = "data/cleaned_rda/reg_train.rda")
save(reg_test,  file = "data/cleaned_rda/reg_test.rda")

# 5-fold CV with 3 repeats — tunes on reg_train only
reg_folds <- vfold_cv(reg_train, v = 5, repeats = 3, strata = price)

save(reg_folds, file = "data/cleaned_rda/reg_folds.rda")
