# Dataset 4 - Logged-in history, longer windows and lifetime rates

Dataset 4 rebuilds the snapshot table from the event logs with three changes to Dataset 3: it keeps only logged-in events, it reads up to 20 days before each cutoff plus the user's whole visible history, and it scores users with a blend of models. It produced our first competition submission, and the modelling notebook reproduces that file exactly. A third notebook holds the validation protocol and the audit of the prediction set. A fourth standalone companion notebook adds the Dec 8 **ad proneness** features (5 columns) and reproduces our final best public files (`v30` at **0.71004** and `v31` at **0.70552**), plus audited Empirical Bayes refits. Only aggregate validation results are shared.

## Run locally

Place this folder at `dataset4/`, next to `baseline/`, `dataset2/` and `dataset3/`. Use Python 3.12. Install `requirements.txt` in a virtual environment and select its Python kernel in JupyterLab or VS Code. Use `dataset4/` as the working directory for the notebooks.

1. Get `train.parquet`, `test.parquet` and `example_submission.csv` through your authorized competition access and put them in `baseline/`. Dataset 4 does not need the Dataset 1 to 3 exports.
2. In a fresh kernel, run **Dataset 4 - Construction.ipynb**. It reads the two event logs from `../baseline/`, keeps events with `auth` equal to `Logged In` or `Cancelled`, builds one row per user per day, and saves `dataset4_historical.parquet` and `dataset4_prediction.parquet` locally. Section 4 also saves `dataset4_train_nov20.parquet`: the training users who have not cancelled by Nov 20, described on that date, without label.
3. In a fresh kernel, run **Dataset 4 - Modelling.ipynb**. It compares logistic regression, LightGBM and their blend on the user and date splits below, then refits the selected blend on all historical users and writes `submission_dataset4.csv` locally. Section 4 adds the running totals of ads and thumbs down and writes `submission_dataset4_fatigue.csv`. Section 5 adds a random forest as a third blend member and writes `submission_dataset4_rf.csv`.
4. In a fresh kernel, run **Dataset 4 - Validation and test-set audit.ipynb** (about 30 minutes). It runs the 15% secondary replication holdout and 5-fold protocol for the three models, compares the prediction users with the training users on the same date, and writes `submission_dataset4_trees.csv` (LightGBM + random forest, 0.69247 public), plus two probe files.
5. In a fresh kernel, run **Dataset 4 - Ad proneness and final submissions.ipynb**. Default mode (`RUN_FULL_REFIT = False`) runs in a few seconds with no raw logs, executes deterministic unit tests for the Empirical Bayes variance fix (`H1`), zero-transduction prior fitting (`H2`), and submission writer contract, and prints the verified benchmark tables. Set `RUN_FULL_REFIT = True` to rebuild the 5 ad-proneness columns directly from `../baseline/` and `dataset4_*.parquet` and write verified Kaggle CSVs: `submission_dataset4_trees_prone.csv` (`v30`, **0.71004**), `submission_dataset4_blend3_prone.csv` (`v31`, **0.70552**), and the audited H1+H2 refits (`*_ebfix_tr20prior.csv`).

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
- **Final protocol (audit notebook):** all users are shuffled once (seed 2026), 15% are held out outside the 5-fold CV loop as a **secondary replication holdout** (later consulted to reject NBD expected active days and replicate ad proneness, so no longer an untouched final test set), and the other 85% are split into 5 folds by user, with the same three validation dates. Every 5-fold number below comes from this protocol.
- **Ad proneness (Dec 8, companion notebook):** a user's ad rate per song is a persistent personal trait (odd vs even days correlation 0.49 paid, 0.68 free), and every paid ad carries a 2.2% immediate cancel risk (0.4% free). Five columns capture per-plan Empirical Bayes shrunk ad rates, lifetime and 20-day excess ads over the plan mean, and expected ads over the next 10 days. The companion notebook supports both exact reproduction of `v30`/`v31` (`legacy_eb=True`) and the audited variance + train-prior formulation (`legacy_eb=False`, `fit_ad_priors` strictly on training users).
- **Prediction set (audit notebook):** prediction users are 40% more active than training users on the same date, and our churn score separates the two groups as well as a model trained for that (AUC 0.614). Our 23 public scores are only possible if at least 24% of public users churn (median of the consistent solutions: 51%), against 4.9% of historical snapshots. So we flag 45% of prediction users although the 5 folds prefer 30% to 40%, and one standard deviation of a public score is about 0.013.

## Results

| Step | Change | Validation balanced accuracy | Public leaderboard |
|---|---|---|---|
| Dataset 3 reproduction | 10-day window, all events | 0.661 | - |
| Windows 3/7/14/20 days | logged-in events, longer windows | 0.673 | - |
| Lifetime rates | LightGBM | 0.680 | - |
| Blend | logistic regression + LightGBM, threshold 0.52 | 0.685 to 0.698 (AUC 0.743 to 0.753) | 0.67538 |
| Tuned blend | LightGBM settings from Optuna (40 trials, separate tuning split) | 0.690 (AUC 0.745) | 0.66151 |
| Fatigue totals | blend + total ads and thumbs down seen | 5-fold CV 0.678 vs 0.676 (+0.0025) | 0.68036 |
| Three-model blend | + random forest member, flag 45% | 5-fold CV 0.6785 (+0.0017 vs fatigue), AUC 0.7477; reserved users 0.713 | 0.68666 |
| Trees only | LightGBM + random forest, flag 45% | 5-fold CV 0.6765, AUC 0.7452; reserved users 0.704 | **0.69247** |
| Logistic regression alone | flag 45% | 5-fold CV 0.6703, AUC 0.7314 | 0.65972 |
| LightGBM alone | flag 45% | 5-fold CV 0.6737, AUC 0.7399 | 0.69158 |
| Random forest alone | flag 45% | 5-fold CV 0.6765, AUC 0.7448 | 0.68438 |
| Logistic regression + ad proneness | +5 ad-proneness cols, flag 45% | 5-fold CV AUC 0.7321 (0.7339 with H1+H2) | 0.67583 |
| LightGBM + ad proneness | +5 ad-proneness cols, flag 45% | 5-fold CV AUC 0.7484 (+0.84 pp vs placebo, 5/5 folds, p = 0.0033) | 0.70239 |
| Random forest + ad proneness | +5 ad-proneness cols, flag 45% | 5-fold CV AUC 0.753; 15% holdout AUC 0.8019 (0.8035 with H1+H2) | 0.70911 |
| Three-model blend + ad proneness (`v31`) | LR + LightGBM + RF, flag 45% | 5-fold CV 0.679, AUC 0.7543; 15% holdout AUC 0.8085 (0.8093 with H1+H2) | **0.70552** |
| Trees only + ad proneness (`v30`) | LightGBM + RF, flag 45% | 5-fold CV 0.680, AUC 0.7535; 15% holdout AUC 0.8065 (0.8061 with H1+H2) | **0.71004** |

The public leaderboard uses about 51% of prediction users. We first assumed 60 to 120 churners among them and a noise of about 0.03; the audit shows at least 24% of churners (and at least 35.2% when all 30 submissions through Dec 8 are included; median ~49%), so the noise is about 0.013. Adding the 5 ad-proneness features lifts every model and blend on the public leaderboard by +0.9 to +2.5 pp while keeping the same trees-vs-three-model trade-off: the two tie in 5-fold CV (AUC 0.7535 vs 0.7543), while trees lead on the public leaderboard (0.71004 vs 0.70552). We therefore propose one file of each kind as our two final selections: **trees + ad proneness (`v30`, `submission_dataset4_trees_prone.csv`, 0.71004)** and **three-model blend + ad proneness (`v31`, `submission_dataset4_blend3_prone.csv`, 0.70552)** (with the audited H1+H2 refits `*_ebfix_tr20prior.csv` also reproducible from the companion notebook).

## What did not move the score

Decision share of 30% or 60% instead of 45%, 20-day labels, 21 behaviour features from user stories, a single score built from the simulator's cancel probabilities, and reweighting training rows to resemble prediction users all stayed within noise (public 0.644 to 0.675). Running totals for every page (0.675 in CV) and a wider fatigue set with errors, Help and Settings (public 0.674) did not beat the two-total version. Details and reasoning are in the project log.

The ideas tested on Dec 7–8 (Markov user types, 2-day checkpoints, literature churn features under the intra-cutoff placebo rule, `isDC`, ad bursts, plan-split ads, Wikidata music genres) are documented in `../IDEAS_NOT_KEPT.md`, Parts C and D. The exploratory experiment scripts live in `memo_tests/` (archive log; see `memo_tests/README.md`), while `Dataset 4 - Ad proneness and final submissions.ipynb` is the standalone reproducible entry point for the kept Dec 8 feature block and final submissions.
