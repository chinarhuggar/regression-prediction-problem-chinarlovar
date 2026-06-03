library(tidyverse)
library(tidymodels)

load("data/cleaned_rda/df_train_cleaned.rda")
load("data/cleaned_rda/df_test_cleaned.rda")
load("results/winner_wf.rda")

# refit winner on ALL training data — do not reuse the tuning fit, which
# was only trained on the 90% reg_train split
set.seed(2026)
final_full_fit <- fit(winner_wf, data = df_train_cleaned)

save(final_full_fit, file = "results/final_full_fit.rda")

# back-transform from log10 to dollars; floor at $10 to prevent nonsense values
submission_1 <- df_test_cleaned |>
  select(id) |>
  bind_cols(predict(final_full_fit, new_data = df_test_cleaned)) |>
  mutate(predicted = pmax(10^.pred, 10)) |>
  select(id, predicted)

dir.create("submissions", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)
write_csv(submission_1, "submissions/submission_1_winner.csv")

# submission 2 — runner-up model as a hedge against public-leaderboard overfitting
# swap final_rf_wf for final_xgb_wf here if RF was the winner above
load("results/final_rf_wf.rda")

set.seed(2026)
final_full_fit_2 <- fit(final_rf_wf, data = df_train_cleaned)

submission_2 <- df_test_cleaned |>
  select(id) |>
  bind_cols(predict(final_full_fit_2, new_data = df_test_cleaned)) |>
  mutate(predicted = pmax(10^.pred, 10)) |>
  select(id, predicted)

write_csv(submission_2, "submissions/submission_2_runner_up.csv")