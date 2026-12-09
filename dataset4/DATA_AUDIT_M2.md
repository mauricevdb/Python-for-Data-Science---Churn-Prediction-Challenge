# Dataset 4 — Construction Data-Integrity Audit (M2)

This note records the real-data verification of four structural caveats identified during the repository audit of `Dataset 4 - Construction.ipynb` and `Dataset 4 - Modelling.ipynb`.

All checks below were executed directly on the local competition logs (`train.parquet`: 17,499,636 logged-in events across 19,140 users; `test.parquet`: 3,739,498 logged-in events kept out of 4,393,179) and on the resulting Dataset 4 exports (`dataset4_historical.parquet`: 325,018 rows × 146 cols; `dataset4_prediction.parquet`: 2,903 rows × 145 cols; `dataset4_train_nov20.parquet`: 14,869 rows × 145 cols).

## Verified Findings

| Audit item | Empirical finding on full logs & Dataset 4 exports | Practical impact | Handling decision |
|---|---|---|---|
| **1. `p_Cancellation_Confirmation_{3,7,14,20}d`** (4 columns) | Strictly `0` in **100%** of rows across `historical` (325,018), `prediction` (2,903), and `train_nov20` (14,869), because eligibility (`cd >= cutoff`) excludes already-cancelled users. | Constant zero; zero signal and zero leakage. | Preserve the 144-feature Construction schema for parity with existing notebooks; safe to drop downstream in new pipelines. |
| **2. `p_Cancel_{3,7,14,20}d`** (4 columns) | In `train.parquet`, all `4,271` `Cancel` events correspond 1-to-1 to all `4,271` `Cancellation Confirmation` events (`0` cancel-without-confirmation, `0` confirmation-without-cancel; median delay `33.0 s`, range `0–3,720 s`). Only `3` users straddle midnight, yielding **`2` eligible historical snapshots** (`2 / 325,018 = 0.0006%`) with `p_Cancel_* > 0` (both `y = 1.0`). In `prediction` and `train_nov20`, `0` rows are non-zero. | Strictly pre-cutoff (no future timestamp leak), but a near-target midnight-boundary artifact on 2 training rows and absent from `test`. Negligible model impact. | Preserve the 144-feature Construction schema for parity with existing notebooks; safe to exclude downstream alongside `p_Cancellation_Confirmation_*`. |
| **3. `.last()` / `.min()` profile aggregation** (`gender`, `userAgent`, `location`, `registration`) | Across every user in both `train.parquet` and logged-in `test.parquet`, `users_with_gt1_value == 0` and `null_events == 0` for all four columns. | Every profile attribute is 100% static per user in this dataset, so `.last()` / `.min()` introduces **zero empirical point-in-time leakage** despite lacking an explicit `< cutoff` guard. | Documented; no rebuild required for this dataset. New pipelines on dynamic logs should compute profile attributes strictly before `cutoff`. |
| **4. `add_totals()` cumulative reconstruction** (`life_p_*_per_day * np.ceil(days_since_first_seen).clip(lower=1)`) | Compared against exact pre-cutoff sums from `daily_train` / `daily_test`: `max_abs_err = 2.84e-14` (`ads`) and `7.11e-15` (`thumbs_down`) on `historical`, and `1.42e-14` / `7.11e-15` on `prediction` (`100%` exact within `1e-6`). | Exact to IEEE-754 floating-point precision on all midnight (`00:00:00`) cutoffs because `ceil((cutoff - first_seen) / 86400s) == (cutoff - floor(first_seen, 'D')).days`. | Verified exact for midnight cutoffs; keep `add_totals()` unchanged. Note that non-midnight cutoffs would require summing daily counts directly. |

## Downstream Clean Feature List

To maintain exact schema parity (`144` base predictors + `3` fatigue totals = `147` predictors) with `Dataset 4 - Modelling.ipynb` and `Dataset 4 - Validation and test-set audit.ipynb`, `Dataset 4 - Construction.ipynb` is intentionally left unmodified. New downstream modelling notebooks may optionally exclude these eight zero/boundary columns:

```python
M2_CONSTANT_OR_BOUNDARY_COLS = [
    'p_Cancellation_Confirmation_3d', 'p_Cancellation_Confirmation_7d',
    'p_Cancellation_Confirmation_14d', 'p_Cancellation_Confirmation_20d',
    'p_Cancel_3d', 'p_Cancel_7d', 'p_Cancel_14d', 'p_Cancel_20d',
]
```

## Paired Validation Check (`m2clean` Ablation)

To verify that keeping versus dropping `M2_CONSTANT_OR_BOUNDARY_COLS` has negligible impact on model performance, we ran a paired ablation on the exact 5-fold CV + 15% secondary replication holdout (Nov 3 / Nov 6 / Nov 10 cutoffs, on top of Dataset 4 + fatigue + ad proneness H1+H2):

| Split | Model | Full schema (152 cols) AUC / BA45 | Dropping 8 M2 cols (144 cols) AUC / BA45 | Delta AUC / BA45 |
|---|---|---|---|---|
| **5-fold CV** | LightGBM | `0.74623` / `0.67701` | `0.74623` / `0.67701` | `0.0000 pp` / `0.0000 pp` (exact tie on 5/5 folds) |
| **5-fold CV** | Logistic Regression | `0.73393` / `0.67011` | `0.73386` / `0.67071` | `-0.007 pp` / `+0.060 pp` |
| **5-fold CV** | LR + LightGBM blend | `0.74957` / `0.67872` | `0.74954` / `0.67872` | `-0.003 pp` / `0.0000 pp` (exact BA45 tie on 5/5 folds) |
| **15% replication** | LightGBM | `0.80339` / `0.70271` | `0.80339` / `0.70271` | `0.0000 pp` / `0.0000 pp` |
| **15% replication** | Logistic Regression | `0.79215` / `0.70684` | `0.79207` / `0.70684` | `-0.008 pp` / `0.0000 pp` |
| **15% replication** | LR + LightGBM blend | `0.80697` / `0.70369` | `0.80701` / `0.70369` | `+0.004 pp` / `0.0000 pp` |

LightGBM never splits on constant-zero or 2-row boundary columns (`min_child_samples=100`), producing bit-identical predictions across all splits. Logistic regression changes by less than 0.01 pp AUC. Preserving the 144-column Construction schema therefore carries no predictive penalty while keeping backward compatibility intact.
