library(tidyverse)
library(tidymodels)
library(vip)

load("data/cleaned_rda/df_train_cleaned.rda")
load("results/final_xgb_wf.rda")
load("results/final_rf_wf.rda")

# last_fit() refits each workflow on reg_train and evaluates on reg_test
# using the same split object ensures identical train/test rows as 02_data_splitting.R
set.seed(5677)
reg_split <- initial_split(df_train_cleaned, strata = price, prop = 0.9)

xgb_last <- last_fit(final_xgb_wf, reg_split, metrics = metric_set(mae, rmse, rsq))
rf_last  <- last_fit(final_rf_wf,  reg_split, metrics = metric_set(mae, rmse, rsq))

# inspect these to decide the winner — lower MAE wins
collect_metrics(xgb_last)
collect_metrics(rf_last)

# variable importance plot for the XGBoost finalist
xgb_last |>
  extract_fit_parsnip() |>
  vip(num_features = 20)

# set winner_wf to whichever model had lower MAE above
winner_wf <- final_xgb_wf  # swap to final_rf_wf if RF wins

dir.create("results", showWarnings = FALSE)
save(winner_wf, file = "results/winner_wf.rda")