library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train.rda")

# 90/10 split stratified on price to preserve its distribution
set.seed(3012)
split     <- initial_split(df_train, prop = 0.9, strata = price)
reg_train <- training(split)
reg_test  <- testing(split)

# 5-fold CV with 3 repeats — tuned on reg_train only
reg_folds <- vfold_cv(reg_train, v = 5, repeats = 3, strata = price)

dir.create("data/cleaned_rda", showWarnings = FALSE)
save(reg_train, file = "data/cleaned_rda/reg_train.rda")
save(reg_test,  file = "data/cleaned_rda/reg_test.rda")
save(reg_folds, file = "data/cleaned_rda/reg_folds.rda")