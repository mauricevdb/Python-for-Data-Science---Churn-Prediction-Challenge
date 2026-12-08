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
