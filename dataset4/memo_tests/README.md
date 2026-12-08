# Memo tests - 5-fold checks of the prospective ideas

These scripts test the two memos in `Prospective Ideas - Maurice/` (Markov user types, discrete-time survival), the question "do the small ideas add up?", and a training set restricted to users who stay active. All use the 5-fold protocol of **Dataset 4 - Validation and test-set audit.ipynb** (15% of users reserved, 5 folds by user on the other 85%, validation dates Nov 3, 6 and 10) with the logistic regression + LightGBM blend and the fatigue totals as reference.

They are the record of what was run on Dec 7, not notebooks. They were run from one working folder; paths were made relative afterwards and the scripts were not re-run from this layout.

## Order

1. `build_daily.py`: one row per user and day from the raw logs (same code as section 1 of the Construction notebook).
2. `exp3.py`, then `q17.py`: snapshot tables for training cutoffs and validation dates, with the fatigue totals and the recency and persistence columns (`tab_e5x.parquet`, `val_e5x.parquet`). `tab_full.parquet` is `dataset4_historical.parquet`.
3. `q18_prep.py`: daily counts of page-to-page transitions (17 pages).
4. `q18.py` (user types), `q19.py` and `q22.py` (2-day checkpoints), `q21.py` (all ideas together), `q24.py` (training on users who stay active). `common_cv.py` holds the shared folds and models; `run.py` and `features.py` hold the feature functions.

## Results

Balanced accuracy with 45% of validation users flagged, mean of 5 folds. Reference: 0.6764 (AUC 0.7439).

| Test | Script | Result | Folds won |
|---|---|---|---|
| Markov user types (K = 3, 17 pages, last 20 days, fit on training users only) | `q18.py` | -0.07 pp | 1 of 5 |
| Mixture without order (control) | `q18.py` | -0.26 pp | 1 of 5 |
| Transition rates out of ads, Thumbs Down, Settings, Downgrade | `q18.py` | -0.21 pp | 1 of 5 |
| 2-day checkpoints, same training cutoffs | `q19.py` | -0.05 pp | 1 of 5 |
| 2-day checkpoints with cutoffs up to 2 days before validation | `q22.py` | +0.06 pp (AUC +0.35 pp) | 3 of 5 |
| All extra features together (15 columns + user types) | `q21.py` | -0.39 pp (AUC -0.36 pp) | 1 of 5 |
| Train only on users active in the next 3, 5 or 10 days | `q24.py` | AUC on active users 0.690 to 0.704, against 0.691 to 0.703 when training on all | no gain |

--> no idea reaches the +0.50 pp rule. The user types are real (they cancel at 2.2%, 5.6% and 9.7%) but ads and plan already carry that information. The extra features together score lower than the reference, so small gains inside the noise do not add up.

## Dec 8 tests: placebo rule, literature ideas, ad proneness

Same protocol (15% of users reserved, 5 folds by user on the other 85%, validation dates Nov 3, 6 and 10), with one change. Adding any 3 columns, even shuffled ones, moves every fold the same way (LightGBM samples columns with a fixed seed), so most of the fold-to-fold noise is self-inflicted. Each idea is therefore compared with **placebo copies of itself** (the same columns shuffled within each cutoff), not only with the reference. Rule: an idea with a mechanism behind it is kept if it beats its placebo on average; an exploratory idea must beat it significantly after Holm correction, and then replicate on the reserved users and on the public leaderboard.

### Order

1. `q26.py` (fatigue totals vs placebo), `q27.py` (Maurice's recency and persistence vs placebo).
2. `lit_build.py`, `lit_run_build.py`, then `q28.py` and `q28_eval.py`: 8 feature families from churn papers, each vs 2 placebos. `q30_reserved.py` and `sub_v25.py`: replication of the winner (expected active days, NBD) on the reserved users and on Kaggle.
3. `q29.py`: isDC flag vs 8 placebo states, like share, logouts per session.
4. `paid_ads.py` to `paid_ads4.py`: who gets the paid ads. `k_build.py`, `q31.py`: paid ads per paid song as a feature.
5. `m_build.py`, `q32.py`: ad proneness, ad bursts, ads split by plan, each vs 2 placebos. `m_feats.py` holds the ad proneness functions; `sub_v30.py` builds the Kaggle files v30 and v31; `oof_prone.py` re-scores the model table with them.
6. `qa_*.py`: weekend, logout, hour and upgrade-path checks. `genres/`: artist genres from Wikidata (`wd2.js` ran in the browser), `genre_an.py`, `clusters.py`.

### Results

Gain over the placebo, mean of 5 folds, 45% flagged. Reserved = the 15% of users never used in the folds.

| Test | Script | Balanced accuracy | AUC | Verdict |
|---|---|---|---|---|
| Fatigue totals (kept since Dec 6) | `q26.py` | +0.17 pp (p 0.15) | +0.17 pp (p 0.06) | kept on mechanism |
| Recency and persistence (Maurice) | `q27.py` | +0.14 pp (p 0.29) | -0.10 pp, 5 of 5 folds | not kept |
| Expected active days in the next 10 days (NBD, Fader, Hardie and Lee 2005) | `q28.py` | +0.45 pp, 5 of 5 (Holm p 0.024) | +0.11 pp | passed 5 folds, failed replication: reserved -0.21 pp, public 0.68799 vs 0.69247 |
| Trend slopes; page-mix distance | `q28.py` | +0.17 pp; +0.23 pp (Holm 0.06; 0.18) | | not kept |
| Spread, entropy, session gaps and burstiness, lags, rank within date | `q28.py` | no signal | | not kept |
| isDC flag (vs 8 placebo states) | `q29.py` | +0.16 pp (rank 1 of 9, p 0.11); honest in-fold pick -0.05 pp | | not kept |
| Like share; logouts per session | `q29.py` | +0.01 pp; -0.27 pp | | not kept |
| Paid ads per paid song | `q31.py` | -0.33 pp | | not kept |
| **Ad proneness** (5 columns, `m_feats.py`) | `q32.py` | LightGBM +0.29 pp (5 of 5, p 0.08), reserved +0.54 pp; blend -0.09 pp, reserved +0.42 pp | LightGBM +0.82 pp (5 of 5, p 0.008), reserved +0.87 pp; blend +0.49 pp (p 0.03), reserved +0.56 pp | **kept**: public +0.9 to +2.5 pp for all six models and blends, trees 0.69247 to 0.71004 (`sub_v30.py`) |
| Ad bursts (5 columns) | `q32.py` | blend -0.16 pp | +0.03 pp | not kept |
| Ads split by plan, 7 and 20 days | `q32.py` | blend -0.36 pp | +0.06 pp | not kept |

Public scores with the 5 ad proneness columns (same models, 45% flagged): logistic regression 0.67583 (0.65972 before), LightGBM 0.70239 (0.69158), random forest 0.70911 (0.68438), LR + LightGBM 0.68977 (0.68036), all three 0.70552 (0.68666), LightGBM + RF **0.71004** (0.69247).

--> ad proneness is the only idea of the round that passes all three checks: shuffled copies (AUC up in 5 of 5 folds), the reserved users, and the leaderboard (six gains out of six). Expected active days passed the folds but failed the other two, which is why a gain now has to replicate before we keep it. Bursts and the plan split are the same personal trait measured over shorter, noisier windows. Why it works: a user's ad rate per song is a stable personal trait (odd against even days: correlation 0.49 for paid users, 0.68 for free users), and every ad is a chance to cancel (2.2% of the next clicks after a paid ad are Cancel).

Model table with the ad proneness columns (`oof_prone.py`, same out-of-fold setup as the audit notebook, mean of 5 folds x 3 dates). AUC before -> after: logistic regression 0.731 -> 0.732, LightGBM 0.739 -> 0.747, random forest 0.745 -> 0.753, LR + LightGBM 0.744 -> 0.749, all three 0.747 -> 0.754, LightGBM + RF 0.745 -> 0.754. --> every model gains; trees and the three-model blend now tie in cross-validation (AUC 0.7535 against 0.7543; balanced accuracy 0.680 against 0.679), while trees lead the leaderboard (0.710 against 0.706).
