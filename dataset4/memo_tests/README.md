# Memo tests - 5-fold checks of the prospective ideas

These scripts are the **exploratory experiment archive** for Dec 7-8: they test the two memos in `Prospective Ideas - Maurice/` (Markov user types, discrete-time survival), literature churn features under the intra-cutoff placebo rule, and ad proneness. For the **standalone reproducible entry point** that builds the 5 kept ad-proneness features and writes verified Kaggle CSVs (`v30` at **0.71004**, `v31` at **0.70552**, plus audited `H1+H2` refits) directly from `Dataset 4 - Construction.ipynb` exports and `../baseline/`, use **`../Dataset 4 - Ad proneness and final submissions.ipynb`** (or run `sub_v30.py` from this folder).

All tests below use the 5-fold protocol of **Dataset 4 - Validation and test-set audit.ipynb**: 15% secondary replication holdout (seed 2026, kept outside the 5-fold CV fits - later consulted for NBD `E` and ad proneness, so no longer an untouched final test set) and 5 folds by user on the remaining 85%, evaluated on Nov 3, 6 and 10.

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

Gain over the placebo, mean of 5 folds, 45% flagged. Secondary replication holdout = the 15% of users kept outside the 5-fold CV fits (seed 2026).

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

## Post-audit fixes applied to archive scripts (C1, H1, H2, H3)

- **C1 (reproducibility & dependencies):** removed untracked helper references (`mkbits.py`, `exp2.py`, `test_e5.parquet`, `p_members.parquet`, `oof_val.parquet`) from `sub_v30.py`, `sub_v25.py`, `exp3.py`, `oof_prone.py`, and `q22.py`; fixed `genres/genre_an.py` and `genres/clusters.py` relative paths (`../../../baseline/train.parquet`) and added missing-artifact guards; added `scipy`, `joblib`, and `statsmodels` to `../requirements.txt`.
- **H1 (Empirical Bayes variance formula):** fixed `m_feats.py` and `m_build.py` to subtract `m / np.mean(n[ok])` instead of `m * np.mean(1 / n[ok])` (which over-estimated sampling variance by Jensen's inequality and inflated `paid` prior strength `b` up to 733,824 on `train_nov20` vs 839.5 fixed). Pass `legacy_eb=True` (or `--mode legacy_v30` in `sub_v30.py`, or `SUBMISSION_MODE = 'reproduce_v30_v31'` in the companion notebook) to reproduce the exact pre-audit `v30`/`v31` CSVs.
- **H2 (zero-transduction priors & Family F in-fold LLR):** split `m_feats.py` into `fit_prior()` + `prone(..., params=...)` so `q32.py`, `oof_prone.py`, and `sub_v30.py` fit EB priors strictly on training users per cutoff (and apply `train_nov20` priors to test in `fixed_eb_train_prior` mode). Moved Family F's churner LLR `profile` out of `lit_run_build.py` and into the training fold loop in `q28.py` so validation/holdout labels never enter `F_llr14`.
- **Verified real-data comparison (`prone_h1_h2` vs `prone_orig`):**
  - **5-fold CV (LR / LightGBM):** `prone_h1_h2` lifts `LR` AUC by **+0.18 pp** (`0.73393` vs `0.73214`, 5/5 folds, p = 0.0080), while `LightGBM` shifts gain share toward `M_eb_ad_rate_*` (`2.67%` paid / `3.11%` free vs `2.04%` / `2.82%`) and sits at `0.74623` vs `0.74835` (still +0.63 pp vs placebo, 5/5 folds, p = 0.0173; BA@45% `0.67701` vs `0.67678`).
  - **15% secondary replication holdout (all 3 models):** `prone_h1_h2` improves `LR` (`0.7921` vs `0.7891`), `RF` (`0.8035` vs `0.8019`), and achieves the highest overall 3-model blend AUC (`0.8093` vs `0.8085`).
  - **Simulated 50%-churner test shift (20 reps x 3 dates):** applying the training prior (`train_prior`) beats fitting the prior on the shifted test cohort (`shifted_own_prior`) for both `LightGBM+RF` AUC (`0.8068` vs `0.8048`) and `LR+LightGBM+RF` BA@45% (`0.7403` vs `0.7373`).

## Dec 10: Memo 2 v2 (2-day checkpoints re-tested)

`../../Prospective Ideas - Maurice/Discrete-time survival - memo v2 (audit and staged plan).md` audits `q19.py` and `q22.py` (9 gaps) and defines a staged plan. Same protocol as above, on Dataset 4 + fatigue totals + the 5 ad-proneness columns (EB prior per cutoff fitted on the 85% development users only, H1 formula).

1. `q33_stage0.py <fold>` (one process per fold, then `q33_stage0.py report`): Stage 0, arms A (binary, balanced), A0 (unweighted), A0_wk (+ weekend count), B0 (checkpoints, same cutoffs), B (checkpoints + cutoffs up to 2 days before the validation date), LR + LightGBM, with one-hot `bin_idx` and `bin_weekend_frac`, plus a `colsample_bytree=1.0` parity check. The first run writes the ad-proneness cache `q33_prone_fixed_dev.parquet` (local, not in Git).
2. `q34_stage1_trees.py <fold | holdout>` (then `report`): Stage 1 trees subset, arms A, A0_wk and B with LR, LightGBM and RF, both submitted blends, per-row predictions saved locally.

| Contrast (LR + LightGBM, mean of 5 folds) | AUC | Folds won | BA45 |
|---|---|---|---|
| B (checkpoints + 8 fresh days) - A (current setup) | +0.44 pp (p 0.04) | 5 of 5 | -0.20 pp |
| B - A0_wk (calendar control) | +0.35 pp (p 0.04) | 4 of 5 | +0.02 pp |
| B - B0 (the 8 fresh days alone) | +0.32 pp (p 0.03) | 5 of 5 | -0.20 pp |
| B0 - A0_wk (exact timing alone) | +0.03 pp | 3 of 5 | +0.22 pp |
| A0_wk - A0 (weekend information) | -0.06 pp | 1 of 5 | -0.15 pp |
| LightGBM alone, B - A | +0.71 pp (p 0.02) | 4 of 5 | +0.33 pp |

--> Stage 0 passes its early-stop gate (B beats A and A0_wk in at least 4 of 5 folds). The gain comes from the 8 most recent days of training cutoffs, not from timing or calendar information, and it is a ranking gain that does not yet show in balanced accuracy at 45% for the LR + LightGBM blend.

Stage 1 (`q34_stage1_trees.py` in light mode, tables by `q34_tables.py`, memo Section 4.1b): LightGBM + RF +0.40 pp AUC (5 of 5 folds) but BA45 -0.25 pp (1 of 5); three models +0.37 pp AUC, BA45 -0.12 pp; on the 15% reserved users AUC +0.08 and -0.01 pp; public probes `v37` to `v40` within noise of `v30`/`v31` (`sub_v37_survival.py`). --> not kept; final picks stay `v30` + `v31`.

## Dec 10 analyses: persistence, autocorrelation, cancel tickets (Masson's questions)

Run from this folder. Raw logs in `../../baseline/` (or `RAW_DIR`), local tables in this folder (or `EXP_DIR`), outputs here (or `OUT_DIR`).

1. `acf_persist.py` (after `build_daily.py`): split-half persistence of 19 per-user rates (odd vs even calendar days), calendar day-parity effect, within-user autocorrelation by lag against a within-user shuffle, lag-1 cross-correlations.
2. `acf_midnight.py`, `acf_cutoff_spill.py`, then `acf_regime.py`: the autocorrelation with each song dated by its session start, sessions still running at a midnight cutoff, and recent windows against the lifetime pace (all users, then plan switchers apart).
3. `genre_ads.py` (needs the local Wikidata files in `genres/`), then `q35_tickets.py` (needs `ev.parquet` from `qa_weekend_habit.py` and the `q33_stage0.py` cache; about 50 min with 2 jobs): cancel-ticket proneness and genre shares against 2 placebos each. Without `genre_daily.parquet` the genre family is skipped.
4. `sub_v41_tickets.py`: the public probes `v41` (trees) and `v42` (three models) with the 5 ticket columns.

| Question | Script | Result |
|---|---|---|
| Which per-user rates are stable traits? | `acf_persist.py` | odd vs even days r: thumbs up per song 0.66, sessions per active day 0.62, songs per active day 0.55, thumbs down 0.52, ads per song 0.49 (free) and 0.40 (paid), paid Downgrade visits 0.26; friend adds, help, errors, about about 0. No calendar parity effect (largest z 1.7) |
| Do rates or activity carry over from one day to the next? | `acf_persist.py`, `acf_midnight.py` | rates per song: lags 1, 2 and 7 within 0.012 of the shuffle. Activity: lag 1 +0.14 above the shuffle, but -0.007 once each song is dated by its session start: the carry-over is the 19% of sessions that run past midnight (47% of events) |
| What does recency catch? | `acf_cutoff_spill.py` | 84% of users whose last event came under 1 hour before a midnight cutoff are mid-session and play 83 more songs after it (0% after a 1-hour gap); 1.9% of all next-10-day songs, in 4% of users |
| Do recent windows beat the lifetime pace? | `acf_cutoff_spill.py`, `acf_regime.py` | R2 for songs in new sessions over the next 10 days: lifetime 0.17, 20 days 0.25, 7 days 0.27. Never switched plan: 0.15 / 0.21 / 0.19; switchers: 0.07 / 0.16 / 0.24 |
| Are ads tied to an artist or a genre? | `genre_ads.py` | no: genre chi2 p 0.38 (free) and 0.93 (paid); top 100 artists p 0.14 and 0.20, smallest Holm-adjusted p 1.0 and 0.10. The logs have no album field |
| Cancel-ticket proneness (5 columns) | `q35_tickets.py` | over the placebo: LightGBM AUC +0.50 pp (3 of 5, p 0.057), BA45 +0.73 pp (4 of 5, p 0.041); LR + LightGBM AUC +0.23 pp (5 of 5, p 0.049), BA45 +0.37 pp (p 0.07). Genre shares: no signal |
| Public replication | `sub_v41_tickets.py` | `v41` 0.70508 vs `v30` 0.71004; `v42` 0.70147 vs `v31` 0.70552 |

--> Rates are personal traits without day-to-day memory, so lifetime shrunk averages (the ad proneness) are the right summary; activity drifts over weeks, so the 3 to 20-day windows stay; recency catches sessions still running at the midnight cutoff (report note 12). The cancel tickets passed the folds but failed the public replication, so they are not kept.
