# Dataset 4 - Logged-in history, longer windows and lifetime rates

Dataset 4 rebuilds the snapshot table from the event logs with three changes to Dataset 3: it keeps only logged-in events, it reads up to 20 days before each cutoff plus the user's whole visible history, and it scores users with a blend of two models. It produced our first competition submission, and the modelling notebook reproduces that file exactly. Only aggregate validation results are shared.

## Run locally

Place this folder at `dataset4/`, next to `baseline/`, `dataset2/` and `dataset3/`. Use Python 3.12. Install `requirements.txt` in a virtual environment and select its Python kernel in JupyterLab or VS Code. Use `dataset4/` as the working directory for both notebooks.

1. Get `train.parquet`, `test.parquet` and `example_submission.csv` through your authorized competition access and put them in `baseline/`. Dataset 4 does not need the Dataset 1 to 3 exports.
2. In a fresh kernel, run **Dataset 4 - Construction.ipynb**. It reads the two event logs from `../baseline/`, keeps events with `auth` equal to `Logged In` or `Cancelled`, builds one row per user per day, and saves `dataset4_historical.parquet` and `dataset4_prediction.parquet` locally.
3. In a fresh kernel, run **Dataset 4 - Modelling.ipynb**. It compares logistic regression, LightGBM and their blend on the user and date splits below, then refits the selected blend on all historical users and writes `submission_dataset4.csv` locally. Section 4 adds the running totals of ads and thumbs down and writes `submission_dataset4_fatigue.csv`. Section 5 adds a random forest as a third blend member and writes `submission_dataset4_rf.csv`, our best public file.

If construction changes, rerun it before modelling. If only modelling changes, reuse the existing exports. Keep competition files, generated tables, caches and model artifacts out of Git. Clear notebook outputs before sharing.

## How to read the features and scores

- **Logged-in filter:** the prediction log contains about 650,000 logged-out and guest events (Home, Login, About, Help, Register) and the training log contains none. They all carry one placeholder user id and no song is ever played logged out. Counting them would inflate page counts for prediction users only, so both logs are filtered the same way before any aggregate.
- **Observation and target:** for cutoff `D`, features use events strictly before `D`; `y` is 1 when the user's Cancellation Confirmation falls in `[D, D + 10 days)`. Users who cancelled before `D` are not eligible. Cutoffs run daily from Oct 21 to Oct 31 for validation runs and to Nov 10 for the final refit, so every training label is mature.
- **Windows:** page counts, sessions, listening time, active days and per-song rates over 3, 7, 14 and 20 days. A missing rate means no song in the window, not a zero rate.
- **Lifetime rates:** the same counts over all visible history before `D`, divided by days since the user's first visible event. They describe a user's usual pace; `events7_vs_life` compares the last week with that pace.
- **Profile:** recency in hours, account age, days since first visible event, gender, device and browser parsed from `userAgent`.
- **Fatigue totals (section 4):** total ads and thumbs down seen since the first visible event (lifetime rate x days), plus the log of total ads. Free users' 10-day churn rises from about 2% under 10 ads to 25% at 50 to 100 ads.
- **Three-model blend (section 5):** logistic regression, LightGBM and a random forest (300 trees, leaves of at least 100 rows) averaged with equal weights; the top 45% are flagged.
- **Blend:** the average of logistic regression (`C = 0.1`, balanced classes) and LightGBM probabilities. A user is flagged when the blend is at least 0.52, which flags about 45% of prediction users.
- **Validation:** users are split 70/30 into disjoint groups (two seeds). Models are trained on snapshots whose labels end before each validation date and scored on Nov 3, 6 and 10. Validation uses about 160 churners per date, so differences under about 0.01 are noise.

## Results

| Step | Change | Validation balanced accuracy | Public leaderboard |
|---|---|---|---|
| Dataset 3 reproduction | 10-day window, all events | 0.661 | - |
| Windows 3/7/14/20 days | logged-in events, longer windows | 0.673 | - |
| Lifetime rates | LightGBM | 0.680 | - |
| Blend | logistic regression + LightGBM, threshold 0.52 | 0.685 to 0.698 (AUC 0.743 to 0.753) | 0.67538 |
| Tuned blend | LightGBM settings from Optuna (40 trials, separate tuning split) | 0.690 (AUC 0.745) | 0.66151 |
| Fatigue totals | blend + total ads and thumbs down seen | 5-fold CV 0.678 vs 0.676 (+0.0025) | 0.68036 |
| Three-model blend | + random forest member, flag 45% | 5-fold CV 0.6785 (+0.0017 vs fatigue) | **0.68666** |

Local validation runs about 0.01 above the public leaderboard. The public leaderboard uses about 51% of prediction users, roughly 60 to 120 churners, so its scores move by about 0.03 from chance alone. We select final submissions on validation, not on the public leaderboard.

## What did not move the score

Decision share of 30% or 60% instead of 45%, 20-day labels, 21 behaviour features from user stories, a single score built from the simulator's cancel probabilities, and reweighting training rows to resemble prediction users all stayed within noise (public 0.644 to 0.675). Running totals for every page (0.675 in CV) and a wider fatigue set with errors, Help and Settings (public 0.674) did not beat the two-total version. Details and reasoning are in the project log.
