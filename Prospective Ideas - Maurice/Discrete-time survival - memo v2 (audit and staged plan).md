# Memo 2 v2: Discrete-Time Survival (2-Day Checkpoints), Audit of the Dec 7 Test and Staged Plan

**Status (Dec 10, reviewed at `main` 7e91798):** the Dec 7 memo (`Discrete-time survival - memo and implementation plan.md`) was only partly tested on Dec 7 (`q19.py`, `q22.py`). This v2 audits that test, states what each arm can and cannot prove, and replaces the single comparison with a staged, pre-registered plan. **Stage 0 was run on Dec 10** (`dataset4/memo_tests/q33_stage0.py`, results in Section 4.1) and passed its gate, so the trees part of Stage 1 was run the same day (`q34_stage1_trees.py`, Section 4.1b): a ranking gain in the folds that does not replicate on the reserved users and does not move BA at 45%, so the survival framing is not kept. The rest of Stage 1, Stage 2 and Stage 3 are specified here and not run.

---

## 1. Executive summary and delta against the Dec 7 memo

**In one paragraph.** The Dec 7 test of 2-day checkpoints was a partial test: the checkpoint index was passed to logistic regression as a number, the tail arm (C) and the random forest were never run, the arm with the 8 fresh days had no unweighted or calendar control, the features predate ad proneness, and the verdict used the 0.5 pp gate that we have since dropped (Section 2 lists 9 gaps). We re-ran the decomposition properly on Dec 10 (Stage 0, REF+PRONE, LR + LightGBM, 5 folds x 3 dates). **It passes its pre-registered early-stop gate:** checkpoints with the 8-day unlock (Arm B) beat the current binary setup by **+0.44 pp AUC in 5 of 5 folds** (LightGBM alone +0.71 pp) and the calendar control by +0.35 pp (4 of 5). **The whole gain comes from the 8 fresh days** (B - B0 +0.32 pp, 5 of 5); exact timing (+0.03 pp) and weekend information (-0.06 pp) add nothing, and the gain is the same at Nov 3, 6 and 10, so it is about recency, not volume. It is a ranking gain: BA at 45% does not move for the LR + LightGBM blend (-0.20 pp, 3 of 5). **Stage 1 on the two blends we submitted (Section 4.1b) gives the same picture:** LightGBM + RF +0.40 pp AUC in 5 of 5 folds but BA45 -0.25 pp (1 of 5), no AUC gain on the 15% reserved users (+0.08 pp), and public probes within noise of the binary files (best hybrid 0.71046 vs 0.71004 for `v30`). The survival framing is not kept; the final picks stay binary (`v30` + `v31`).

**Also new in this memo:** under label shift the balanced-accuracy-optimal threshold is the training prior on calibrated probabilities (Section 3.4). Measured on our own files, it explains why the folds prefer flagging 25 to 40% while the leaderboard prefers 45%, and it gives a third, independent estimate of the share of churners in the test set: 0.40 to 0.55.

### State of the project at 7e91798

| Date | Step | Result |
|---|---|---|
| Dec 7 | Memo 2 proposes 2-day checkpoints (arms A, A0, B, C) | specification only |
| Dec 7 | `q19.py`: A, A0 and checkpoints without the 8 extra days (LR + LightGBM, 146 reference columns) | A0 +0.18 pp BA45 over A (3 of 5 folds); checkpoints -0.05 pp (1 of 5) |
| Dec 7 | `q22.py`: checkpoints with cutoffs up to 2 days before the validation date (memo Arm B, labelled "C" in the script) | +0.06 pp BA45, AUC +0.35 pp, 3 of 5 folds, 6 of 15 cells; judged against the 0.5 pp gate, not kept |
| Dec 8 | Placebo keep rule replaces the 0.5 pp gate (a 5-fold run cannot detect gains under about 0.7 pp) | ad proneness kept: 5 columns, public 0.69247 to **0.71004** (trees, `v30`) and 0.68666 to **0.70552** (three models, `v31`) |
| Dec 9 | PR #3 and PR #4: standalone ad-proneness notebook, EB variance fix (H1), train-only priors (H2), M1 hygiene, M2 data audit | LR +0.18 pp CV AUC (5 of 5), LightGBM -0.21 pp (0 of 5), three-model holdout AUC 0.8093 vs 0.8085; fixed-EB three-model file 0.69473 public |
| Dec 10 | Final Kaggle picks selected: `v30` and `v31` | private score pending |

The reference for any new idea is therefore no longer the 147-column Dataset 4 table but **Dataset 4 + fatigue totals + 5 ad-proneness columns** (REF+PRONE), and no longer LR + LightGBM alone but the two submitted blends (LightGBM + RF, and LR + LightGBM + RF).

### What changes from the Dec 7 memo

| Topic | Dec 7 memo | v2 |
|---|---|---|
| Arms | A, A0, B, C | A, A0, **A0_wk**, **B0**, B, C (+ optional D, CF-BCE) and column-sampling parity controls |
| Feature baseline | 147 Dataset 4 columns | REF+PRONE (146 memo-test reference columns + 5 ad-proneness columns; 152 in the notebook schema) |
| Checkpoint encoding | `bin_idx` one-hot (specified), but tested as a single numeric column | `bin_idx` one-hot, `log(bin_len)`, `bin_weekend_frac`; numeric `bin` forbidden for LR |
| Models | LR, LightGBM, RF in the spec; RF never run | LR, LightGBM, RF, trees blend, three-model blend; probability, rank and logit blending |
| Regularization | Dataset 4 hyperparameters on a table 5 to 7 times larger | default and row-expansion parity settings, both reported |
| Gate | +0.50 pp mean BA, 5 of 6 splits | pre-registered paired test: at least 4 of 5 folds, one-sided paired t p < 0.05 (Holm), BA@45% and Brier not degraded, positive replication |
| Thresholding | top 45% and BA@prior | same, plus the label-shift argument (Section 3.4) and a 50%-churner shift diagnostic |
| Refit | on `historical_ext`, Oct 21 to Nov 19 | unchanged, only after the gate, no automatic submission |

---

## 2. Forensic recap of the Dec 7 test (`q19.py`, `q22.py`)

Both scripts share `common_cv.py`: 15% of users held out (seed 2026), 5 folds by user on the other 85%, validation dates Nov 3, 6 and 10, LR + LightGBM averaged in probability space, 146 reference columns (`REF`, the Dataset 4 table without `paid_share_14d`, plus the 3 fatigue totals).

| # | Gap | Evidence in the code | Consequence | Fix in v2 |
|---|---|---|---|---|
| 1 | Checkpoint index passed as a number | `s['bin']=j` (`q19.py`, `q22.py`); `lr()` one-hot encodes only `gender`, `device`, `browser`, so `bin` goes through `StandardScaler` | LR is forced to a straight line in log-odds across checkpoints; it cannot learn a separate baseline hazard per checkpoint. LightGBM can split on it, so the LR half of the blend is the one handicapped | `bin_idx` as a categorical, one-hot in LR and LightGBM |
| 2 | Arm C (tail checkpoints 10 to 14 and 14 to 20 days) never run | `q22.py` labels its arm "C", but it is the memo's Arm B (5 bins + extra cutoffs) | The boundary-churner mechanism is untested. Note also that with cutoffs starting Oct 21, tail rows exist only for Nov 6 (3 cutoffs) and Nov 10 (7 cutoffs); at Nov 3 Arm C equals Arm B exactly (Section 3.2) | Arm C in Stage 1, with its CV blind spot stated |
| 3 | A against B is confounded | `q22.py` has no unweighted control: B changes class weights, target, rows and calendar information at once. `q19.py` showed A0 alone is +0.18 pp BA45 over A | The +0.06 pp (AUC +0.35 pp) of B over A may be mostly the removal of `class_weight='balanced'` | A0, A0_wk and B0 in every stage; contrasts in Section 3.1 |
| 4 | RF and the submitted blends omitted | only `lr()` and `gb()` are fitted | The result says nothing about LightGBM + RF (`v30`) or the three-model blend (`v31`), our two final picks | RF with row-expansion settings, both blends in Stage 1 |
| 5 | Old feature baseline | `REF` without the 5 ad-proneness columns | Ad proneness changed the champion (+0.5 to +0.8 pp CV AUC). Timing gains may overlap with it (both act through the per-click cancel lottery) | Every stage on REF+PRONE; REF kept as a secondary row in Stage 1 |
| 6 | Obsolete decision rule | judged against the +0.50 pp gate | Maurice confirmed (Dec 8) the 0.5 pp level was arbitrary; 5 folds with fold sd 0.5 pp cannot detect gains under about 0.7 pp, and adding columns shifts LightGBM's column sampling in every fold | Paired, placebo-aware gate in Section 4.4 |
| 7 | Row expansion changes regularization | same `min_child_samples=200`, `reg_lambda=5`, `C=0.1` on 5 to 7 times more rows, each snapshot repeated up to 5 times with identical features | In LightGBM a 200-row leaf now holds about 40 distinct snapshots; in LR the penalty weighs about 5 times less against the summed log-loss. Part of any difference is a regularization change, not survival | Stage 1 runs default and parity settings (Section 4.2) |
| 8 | No calendar control | B adds `bin_weekend_frac`; A has no calendar information | Weekend days carry 46% fewer cancels. B could win only because it is told how many weekend days its horizon contains | Arm A0_wk: A0 + number of Sat/Sun days in the 10-day horizon |
| 9 | Blending space and thresholding left implicit | probabilities of the two members averaged; BA always at top 45% | Unweighted hazards (mean about 5%) and balanced probabilities (mean about 35%) cannot be averaged across arms; a calibrated model has a principled threshold at the training prior (Menon et al., 2013) that the top-45% rule ignores | Blends only within an arm; probability, rank and logit averages reported; BA@prior and the shift diagnostic (Section 3.4) |

**Recap:** the Dec 7 test showed that checkpoints do not give a large gain with LR + LightGBM on the old features. It did not test the mechanism of the idea, the submitted models, or the current feature set.

---

## 3. Mechanisms, null hypothesis and the maths behind them

### 3.1 Four mechanisms and a null

| Mechanism | Why it could help | Contrast that isolates it | Prediction if it is real |
|---|---|---|---|
| **M1. Fresh data** (the 8-day unlock) | Checkpoints use cutoffs up to `vd - 2`, so the freshest 8 days (+72% to +201% snapshots in CV, +37% at the Nov 20 refit) enter training, closer to the prediction date | B - B0 | Positive, largest at Nov 3 (+201% rows), smallest at Nov 10 (+72%) |
| **M2. Exact timing** | A row per 2-day checkpoint uses when the user cancelled, not only whether, so each snapshot carries more information | B0 - A0_wk (same snapshots, same calendar information) | Small, AUC more than BA; for LR, only through better coefficient estimates (Section 3.3) |
| **M3. Boundary churners** (Arm C) | Users who cancel on days 10 to 20 are labelled 0 by the binary target although they are high-risk | C - B | Positive at Nov 6 and Nov 10 only (no tail rows at Nov 3); the main effect would come at the refit |
| **M4. Calendar de-confounding** | Cancels fall 46% at weekends; without calendar information the model attributes that drop to users | A0_wk - A0, and B - A0_wk against B - A0 | Small; acts only through training because the weekend count is constant within a validation date |
| **Nuisance factors** | class weighting (A0 - A), LightGBM column sampling (`B_cs1 - A0_cs1` against `B - A0`), row-expansion regularization (Stage 1 parity against default) | controls | Absorbed by the controls, not counted as a survival gain |
| **H0 (null)** | none of B0, B, C beats the best binary control (A, A0, A0_wk) beyond the fold noise measured for placebo columns (sd about 0.2 to 0.3 pp AUC) | | Expected from the Dec 7 run |

### 3.2 Checkpoint grid, censoring and the BINS_7 tail

For a snapshot `(user, cutoff c)` with time to cancellation `T` (days, `NaN` if no cancellation in the log) and a training wall `t_end`:

```text
BINS_5 = [0,2), [2,4), [4,6), [6,8), [8,10)
BINS_7 = BINS_5 + [10,14), [14,20)
row (c, j) exists      iff  c + a1_j <= t_end            (complete checkpoint)
                       and  (T is NaN or T >= a0_j)       (still at risk at the start of the checkpoint)
label y_cj             =    1[a0_j <= T < a1_j]
cancellations with c + T >= t_end are censored automatically: every complete checkpoint ends before them
```

The likelihood of one snapshot is the product over its rows of `h_j^y (1 - h_j)^(1-y)`, which is the right-censored discrete-time survival likelihood; an ordinary unweighted log-loss on the stacked table maximizes it (Efron, 1988; Singer and Willett, 1993). Scoring uses **only BINS_5**, even for a model trained on BINS_7:

```text
p10(x, c) = 1 - prod_{j=0..4} (1 - h_j(x, c))
```

`log(bin_len)` enters as a numeric column because the two tail checkpoints are 4 and 6 days long: for a roughly constant daily hazard `lambda`, `h_j ≈ 1 - exp(-lambda * len_j)`, so the log-odds grow with `log(len_j)`. It is constant (`log 2`) inside BINS_5 and only matters for Arm C.

**CV blind spot of Arm C.** Cutoffs start Oct 21. A `[10,14)` row needs `c <= t_end - 14` and a `[14,20)` row needs `c <= t_end - 20`:

| `t_end` | cutoffs with a `[10,14)` row | cutoffs with a `[14,20)` row |
|---|---|---|
| Nov 3 | none | none |
| Nov 6 | Oct 21 to 23 (3) | none |
| Nov 10 | Oct 21 to 27 (7) | Oct 21 (1) |
| Nov 20 (refit) | Oct 21 to Nov 6 (17) | Oct 21 to Oct 31 (11) |

So the 5-fold run can barely measure M3, while the refit would rely on it most. Stage 1 therefore reports Arm C per validation date and adds an optional variant `C_early` that extends snapshot cutoffs back to Oct 11 for tail rows only (with a flag column for the shorter visible history).

### 3.3 A0_wk and why calendar information acts only through training

```text
n_wk(c) = sum_{d=0..9} 1[weekday(c + d) in {Sat, Sun}]  in {2, 3, 4}
bin_weekend_frac(c, j) = (1 / len_j) * sum_{d=a0_j..a1_j-1} 1[weekday(c + d) in {Sat, Sun}]
```

At one validation date every user has the same `n_wk` and the same `bin_weekend_frac` per checkpoint. For LR, a date-level column adds the same constant to every user's log-odds, so the ranking at that date (AUC, BA@top45%) is unchanged. For the checkpoint LR, `h_j(x) = sigmoid(eta(x) + gamma_j + delta * w_j)` and `p10` is strictly increasing in `eta(x)`, so **the within-date ranking of a checkpoint LR is the ranking of its linear predictor `eta(x)`**, exactly as for a binary LR. Any LR difference between B and A0_wk therefore comes from how the coefficients of `eta` are estimated (more rows, timing, calendar de-confounding), not from the calendar columns at scoring time. Trees can still use calendar-by-feature interactions. For Kaggle, Nov 20 to 29 has `n_wk = 2` and `bin_weekend_frac = [0, 0, 1, 0, 0]`.

### 3.4 Thresholding under label shift (Menon et al., 2013)

Balanced accuracy is `BA = (TPR + TNR) / 2`. It depends only on the class-conditional distributions `p(x | y)`, not on the share of churners. Under **label shift** (`p(x | y)` the same in training and test, only the churner share `pi` changes):

1. A fixed rule has the same BA on training and on test.
2. The BA-optimal rule flags `x` when `p(x | 1) > p(x | 0)`, which is the same as `p_tr(1 | x) > pi_tr`: **threshold calibrated training probabilities at the training prior**, whatever the test prior. For a `class_weight='balanced'` model the reweighted prior is 0.5, so its rule is `p > 0.5`.
3. The flagged share on test then follows from the shift: `share_te = pi_te * TPR + (1 - pi_te) * FPR`.

**Measured on our own files** (out-of-fold predictions of the 5-fold audit with ad proneness, 39,322 validation rows, 4.6% churners; test members of `v30` and `v31`):

| Blend (balanced weights, threshold 0.5) | Validation share flagged | TPR | FPR | BA (top 45% for comparison) | Predicted test share if `pi_te` = 0.352 / 0.49 | Actual test share | Implied `pi_te` |
|---|---|---|---|---|---|---|---|
| LightGBM + RF (`v30` members) | 19.6% | 0.529 | 0.180 | 0.675 (0.680) | 30.3% / 35.1% | **32.4%** | 0.41 |
| LR + LightGBM + RF (`v31` members) | 25.3% | 0.616 | 0.236 | 0.690 (0.677) | 37.0% / 42.2% | **38.7%** | 0.40 |
| LightGBM alone | 25.2% | 0.595 | 0.235 | 0.680 (0.678) | 36.2% / 41.1% | **43.3%** | 0.55 |

So the same threshold flags 1.6 to 1.7 times more users on test than in validation, exactly what label shift predicts, and inverting the formula (adjusted classify-and-count, Forman 2008; Lipton et al., 2018) gives a test churner share of **0.40 to 0.55**, a third independent estimate next to the score arithmetic (at least 24%) and Maurice's Diophantine bound (at least 35.2%, median about 49%). It also explains why the folds prefer flagging 25 to 40% while the public leaderboard is flat between 35% and 45% and drops at 50%: the test set holds about 9 to 12 times more churners. The top-45% rule is a fixed-share approximation of the threshold rule. The caveat is that the test set is not pure label shift (test users are about 40% more active, although our churn score explains that difference almost entirely, AUC 0.615 against 0.614), which is why Stage 2 tests both rules on a resampled holdout where the shift is pure by construction.

**Blending space.** Members are averaged only within one arm. Probability averaging is the primary rule (as in `v30` and `v31`); rank averaging (scale-free) and logit averaging (geometric mean of odds) are reported. For hazard arms, each member's `p10` is computed first and then averaged; hazards are never averaged across checkpoints.

---

## 4. Staged design and pre-registered gate

### 4.1 Stage 0: fast decomposition (run Dec 10)

Script `dataset4/memo_tests/q33_stage0.py`, one process per fold. Same 15% holdout (unused here), 5 folds by user on 85%, validation dates Nov 3, 6, 10, LR and LightGBM with Dataset 4 hyperparameters (no RF), REF+PRONE columns (146 + 5; EB prior per cutoff fitted on the 85% development users only, with the H1 fix). Arms: A, A0, A0_wk, B0, B, plus `A0_cs1` and `B_cs1` (LightGBM with `colsample_bytree=1.0`). Checkpoint rows carry a one-hot `bin_idx` and `bin_weekend_frac`; every split asserts that no checkpoint crosses the validation date and that training and validation users are disjoint.

**Early-stop gate (written before the run):** Stage 1 is worth its compute only if B beats **both** A and A0_wk on the LR + LightGBM AUC in at least 4 of 5 folds with a positive mean. Otherwise the survival framing is not kept and Stage 1 stays on paper.

**Result: the gate is passed.** B beats A in 5 of 5 folds (+0.44 pp AUC) and A0_wk in 4 of 5 folds (+0.35 pp AUC) on the LR + LightGBM blend.

Mean of 5 folds (each fold = mean of Nov 3, 6 and 10), REF+PRONE:

| Arm | LR AUC | LightGBM AUC | LR + LightGBM AUC | LR + LightGBM BA45 | LR + LightGBM Brier |
|---|---|---|---|---|---|
| A (binary, balanced) | 0.7339 | 0.7469 | 0.7500 | 0.6791 | 0.1986 (not calibrated) |
| A0 (binary, unweighted) | 0.7366 | 0.7488 | 0.7515 | 0.6784 | 0.0418 |
| A0_wk (A0 + weekend count) | 0.7367 | 0.7479 | 0.7510 | 0.6770 | 0.0419 |
| B0 (checkpoints, same cutoffs as A) | 0.7368 | 0.7493 | 0.7513 | 0.6792 | 0.0418 |
| **B (checkpoints + 8 fresh days)** | **0.7407** | **0.7540** | **0.7545** | 0.6772 | **0.0415** |

Paired contrasts (difference of fold means in pp, folds won of 5, one-sided paired t p):

| Contrast | Isolates | LR + LightGBM AUC | LightGBM AUC | LR + LightGBM BA45 |
|---|---|---|---|---|
| A0 - A | class weights | +0.15 (4 of 5, p 0.04) | +0.19 (2 of 5, p 0.20) | -0.07 (3 of 5) |
| A0_wk - A0 | M4 calendar | -0.06 (1 of 5) | -0.09 (1 of 5) | -0.15 (2 of 5) |
| B0 - A0_wk | M2 exact timing | +0.03 (3 of 5, p 0.36) | +0.13 (3 of 5, p 0.26) | +0.22 (4 of 5, p 0.14) |
| **B - B0** | **M1 fresh days** | **+0.32 (5 of 5, p 0.03)** | **+0.47 (4 of 5, p 0.05)** | -0.20 (1 of 5) |
| B - A0_wk | B against its calendar control | +0.35 (4 of 5, p 0.04) | +0.60 (5 of 5, p 0.001) | +0.02 (2 of 5) |
| B - A | B against the current setup | +0.44 (5 of 5, p 0.04) | +0.71 (4 of 5, p 0.02) | -0.20 (3 of 5) |
| B_cs1 - A0_cs1 | column-sampling parity (LightGBM, `colsample_bytree=1.0`) | | +0.70 (5 of 5, p 0.009) | LightGBM BA45 +0.39 (4 of 5, p 0.04) |

Per validation date, B - B0 on the LR + LightGBM AUC is +0.31 pp (Nov 3), +0.36 pp (Nov 6) and +0.28 pp (Nov 10).

Diagnostics (mean over the 15 fold x date cells): B trains on 588,463 checkpoint rows (415,331 to 779,836) against 77,470 binary rows (7.6 times more), B0 on 379,189 (4.9 times). Positive rate per checkpoint row 1.04%. Mean `p10` of LightGBM 0.0512 against an observed 10-day churn rate of 0.0458 (12% too high). Mean predicted 2-day hazard 0.0091 on weekend checkpoints against 0.0123 on weekday checkpoints (-26%, the data show -46% cancels at weekends). LightGBM split share: `bin_idx` 0.8%, `bin_weekend_frac` 1.4%. All per-split assertions held.

**What Stage 0 says**

1. **The whole gain is M1, the 8 fresh days.** Exact timing on the same snapshots (B0 - A0_wk) and calendar information (A0_wk - A0) add nothing measurable. Removing the balanced class weights adds a little AUC (+0.15 pp).
2. **The gain does not scale with volume.** The unlock adds +201% rows at Nov 3 but +72% at Nov 10, yet B - B0 is the same at all three dates. The fresh rows help because they are the closest in time to the scoring date, not because there are more of them. This is the same lesson as the test-set audit (prediction users look like recent, active users) and it predicts a similar gain at the Nov 20 refit, which adds Nov 11 to 18.
3. **It is a ranking gain, strongest for LightGBM, and it does not reach BA at 45% for the LR + LightGBM blend.** LightGBM gains +0.6 to +0.7 pp AUC, robust to column-sampling parity; the blend gains +0.44 pp AUC but BA45 is flat (-0.20 pp, 3 of 5). The Dec 7 result (+0.06 pp BA, +0.35 pp AUC) was therefore not wrong; it was judged on BA45 against a 0.5 pp gate.
4. **Stage 1 must answer the practical question:** do the submitted blends (LightGBM + RF and the three-model blend, which both lean on trees) gain, and does the gain survive the row-expansion regularization check.

### 4.1b Stage 1, trees subset (run Dec 10, after Stage 0 passed)

Because Stage 0 passed and our two final submissions are tree blends, we ran the part of Stage 1 that answers the practical question first: arms A, A0_wk and B with LR, LightGBM and RF (RF on checkpoint rows with `class_weight=None` and `max_samples = 1/E`), default regularization, both submitted blends, same 5 folds and dates, plus the 15% secondary replication holdout. Script: `dataset4/memo_tests/q34_stage1_trees.py`.

**How it ran.** Fold 0 first ran as written, with the checkpoint RF. At Nov 3 and Nov 6 that forest trailed the binary RF (AUC 0.7603 vs 0.7806 and 0.7823 vs 0.7903, the event starvation explained in Section 4.2), and Nov 10 was killed for memory while the Nov 20 refit ran alongside. We then re-ran all five folds and the holdout in light mode (`LIGHT=1`, no checkpoint RF): arm B keeps its checkpoint LR and LightGBM, and its blends take the binary balanced RF of arm A. We call this hybrid **arm H**. It is exploratory (defined after fold 0). Every blend below is a rank average in every arm, so H and A are compared like for like (`q34_tables.py`). LR and LightGBM reproduce Stage 0 to the fourth decimal (same folds and seeds).

Mean of 5 folds (each fold = mean of Nov 3, 6 and 10), REF+PRONE:

| Model | A AUC | A0_wk AUC | H AUC | A BA45 | A0_wk BA45 | H BA45 |
|---|---|---|---|---|---|---|
| LR | 0.7339 | 0.7367 | 0.7407 | 0.6716 | 0.6700 | 0.6706 |
| LightGBM | 0.7469 | 0.7479 | 0.7540 | 0.6762 | 0.6765 | 0.6795 |
| LightGBM + RF (rank) | 0.7539 | 0.7543 | **0.7579** | **0.6825** | 0.6792 | 0.6800 |
| LR + LightGBM + RF (rank) | 0.7549 | 0.7560 | **0.7586** | 0.6822 | **0.6837** | 0.6810 |

Paired contrasts (difference of fold means in pp, folds won of 5, one-sided paired t p):

| Model | Contrast | AUC | BA45 |
|---|---|---|---|
| LR | H - A | +0.67 (4 of 5, p 0.09) | -0.10 (4 of 5, p 0.57) |
| LightGBM | H - A | +0.71 (4 of 5, p 0.02) | +0.33 (2 of 5, p 0.23) |
| LightGBM | H - A0_wk | +0.60 (5 of 5, p 0.00) | +0.30 (3 of 5, p 0.11) |
| **LightGBM + RF (rank)** | **H - A** | **+0.40 (5 of 5, p 0.01)** | **-0.25 (1 of 5, p 0.98)** |
| LightGBM + RF (rank) | H - A0_wk | +0.36 (4 of 5, p 0.03) | +0.08 (3 of 5, p 0.34) |
| LightGBM + RF (rank) | A0_wk - A | +0.04 (2 of 5, p 0.41) | -0.33 (0 of 5, p 0.97) |
| **LR + LightGBM + RF (rank)** | **H - A** | **+0.37 (5 of 5, p 0.03)** | **-0.12 (1 of 5, p 0.62)** |
| LR + LightGBM + RF (rank) | H - A0_wk | +0.27 (3 of 5, p 0.12) | -0.28 (1 of 5, p 0.75) |
| LR + LightGBM + RF (rank) | A0_wk - A | +0.11 (3 of 5, p 0.16) | +0.16 (3 of 5, p 0.11) |

Per validation date, H - A for LightGBM + RF is +0.31 pp (Nov 3), +0.39 pp (Nov 6) and +0.49 pp (Nov 10) of AUC.

15% reserved users (trained on all 85%, mean of 3 dates; 2,268 to 2,295 users and 92 to 114 churners per date, about one fold's size):

| Model | A AUC | A0_wk AUC | H AUC | A BA45 | A0_wk BA45 | H BA45 |
|---|---|---|---|---|---|---|
| LR | 0.7915 | 0.7954 | 0.7919 | 0.7050 | 0.6914 | 0.6910 |
| LightGBM | 0.8027 | 0.8066 | 0.8027 | 0.7031 | 0.7042 | 0.7049 |
| LightGBM + RF (rank) | 0.8061 | 0.8102 | 0.8069 | 0.7027 | 0.7059 | 0.7115 |
| LR + LightGBM + RF (rank) | 0.8086 | 0.8132 | 0.8085 | 0.7135 | 0.7117 | 0.7085 |

Public probes (Kaggle public score, 45% flagged; refit at Nov 20 on the same 152 columns as `v30`, legacy EB; `sub_v37_survival.py`):

| Submission | Arm | Public | Binary twin |
|---|---|---|---|
| `v40`: checkpoint LightGBM + binary RF (rank) | H | **0.71046** | `v30` 0.71004 (+0.04; 97.4% same labels) |
| `v38`: LR + LightGBM + RF, all on checkpoints | B | 0.70641 | `v31` 0.70552 (+0.09) |
| `v37`: LightGBM + RF, both on checkpoints | B | 0.70330 | `v30` 0.71004 (-0.67) |
| `v39`: LightGBM alone on checkpoints | B | 0.69967 | `v33` 0.70239 (-0.27) |

**What Stage 1 says**

1. **In the folds, the ranking gain carries over to the submitted blends:** LightGBM + RF +0.40 pp AUC (5 of 5, p 0.01), the three-model blend +0.37 pp (5 of 5, p 0.03), LightGBM alone +0.71 pp (4 of 5, p 0.02, identical to Stage 0).
2. **It does not reach the decision at 45%:** BA45 -0.25 pp for LightGBM + RF (1 of 5) and -0.12 pp for the three-model blend (1 of 5). LightGBM alone gains +0.33 pp BA45, in 2 of 5 folds only.
3. **It does not replicate on the reserved users:** AUC +0.00 pp (LightGBM), +0.08 pp (LightGBM + RF), -0.01 pp (three models). BA45 moves +0.88 and -0.50 pp for the two blends, in opposite directions. The calendar control A0_wk is the best arm there (+0.39 to +0.46 pp AUC over A), the reverse of the folds, so neither ordering is stable.
4. **The public probes agree:** the hybrid ties `v30` (+0.04 pp, 2.6% of labels changed), every probe is within 0.7 pp of its binary twin (public noise is about 1.3 pp, one standard deviation), and the one clear loss is the starved checkpoint RF (`v37`, -0.67 pp).

--> The survival framing gives a small ranking gain in cross-validation that neither replicates on the reserved users nor moves balanced accuracy at 45%, our metric. Not kept: the final picks selected on Dec 10 stay binary (`v30` + `v31`). If the work continues, the RF with event parity (Section 4.2) is the first run; Stage 2 and Stage 3 stay on paper.

### 4.2 Stage 1: factorial on REF+PRONE (only if Stage 0 passes)

| Factor | Levels |
|---|---|
| Arm | A, A0, A0_wk, B0, B, C (BINS_7, scored on BINS_5), optional `C_early`, optional D (CF-BCE) |
| Model | LR, LightGBM, RF; blends LightGBM + RF and LR + LightGBM + RF |
| Regularization | default (Dataset 4 values) and **parity**: with `E = rows_arm / rows_A` at the same validation date, LR `C = 0.1 / E` (equivalent to uniform row weights `1/E`, which leaves the unpenalized maximum likelihood unchanged), LightGBM `min_child_samples = 200 * E` and `reg_lambda = 5 * E`, RF `min_samples_leaf = 100 * E` and `max_samples = 1 / E` |
| Blending | probability (primary), rank, logit |
| Features | REF+PRONE (primary), REF (secondary, to see whether timing and ad proneness overlap) |

RF on the stacked table: the first plan (`class_weight=None`, `max_samples = 1/E`, so each tree sees as many rows as the binary RF) **starves the forest of events**. Each tree then sees about 4.5 times fewer churn events than the balanced binary RF and no class weighting, so most leaves hold no event. Fold 0 of the Stage 1 trees subset confirms it: checkpoint RF AUC 0.7603 vs 0.7806 for the binary RF at Nov 3, 0.7823 vs 0.7903 at Nov 6 (Section 4.1b). Use **event parity** instead: `max_samples = min(1, 4.5 / E)`, so each tree sees as many events as the binary RF (about 4.5 times the runtime of the row-parity forest), or balanced class weights with the prior correction `h = h_w / (h_w + k (1 - h_w))`, `k = w_pos / w_neg`, before the product `1 - prod(1 - h_j)`. The alternative, one RF per checkpoint (no `bin_idx`), is allowed if the stacked RF's hazards collapse to zero in many leaves.

**Arm D (optional, CF-BCE, Kim, Lai and Zhang, 2026).** One row per `(snapshot, horizon h)` for `h in {2, 4, 6, 8, 10}` (BINS_7 version adds 14 and 20), included only when `c + h <= t_end`; label `1[T < h]`; `h` as a numeric column with a LightGBM monotone constraint `+1`; score at `h = 10` directly.

### 4.3 Stage 2: replication and shift diagnostic

1. **15% secondary replication holdout:** refit each arm on all 85% development users with `t_end = vd` and score the holdout users at Nov 3, 6 and 10.
2. **50%-churner shift diagnostic:** for each validation date, 20 draws of the holdout users with churners resampled to 50% (all churners plus an equal number of non-churners drawn without replacement). Report the arm-minus-control delta (median and 10 to 90% range) on ROC-AUC, BA@top45%, BA@prior and the Brier score. Brier on the shifted draws uses prior-corrected probabilities `p' = (pi' p / pi) / (pi' p / pi + (1 - pi')(1 - p)/(1 - pi))` (Saerens et al., 2002).

### 4.4 Stage 3: pre-registered gate, then refit

**Primary metric:** 5-fold mean ROC-AUC of the trees blend and of the three-model blend, arm against the best binary control (the highest of A, A0, A0_wk on the same metric; choosing the best control makes the test conservative).

An arm passes only if **all** hold:

1. At least 4 of 5 folds positive and one-sided paired t-test p < 0.05 after Holm correction over the arms tested (B0, B, C, and D if run), under the parity regularization, with the same sign under the default setting.
2. BA@45% not below the control by more than 0.10 pp, and Brier score not worse than A0 (the calibrated control).
3. Replication: positive AUC delta on the 15% holdout and a positive median AUC delta in the shift diagnostic.

**If an arm passes:** build `historical_ext` (cutoffs Oct 21 to Nov 19, 460,753 snapshots), refit with `t_end = Nov 20` (complete checkpoints only, so BINS_5 rows reach cutoffs up to Nov 18), score the 2,903 prediction rows with BINS_5, write the CSV at 45% flagged and at BA@prior, report agreement with `v30` and `v31`, and **do not submit automatically**. The competition closes on Dec 10 at 23:59 CET, so a refit after that serves the report and the defense (or a late submission if Kaggle allows it).

**If no arm passes:** add one line to `IDEAS_NOT_KEPT.md` Part C with the Stage 0 numbers and close the idea.

---

## 5. Implementation blueprint and unit tests

**Notebook:** `dataset4/Dataset 4 - Discrete-Time Survival.ipynb`, same layout as `Dataset 4 - Ad proneness and final submissions.ipynb`.

| Cell | Content |
|---|---|
| 1 | Switches: `BUILD_DATA = False`, `RUN_EXPERIMENTS = False`, `REFIT_MODELS = False`; paths `../dataset4_historical.parquet`, `../baseline/train.parquet` |
| 2 | Imports, constants `BINS_5`, `BINS_7`, `VDS`, seeds (2026 holdout, 1 for KFold, 42 for models) |
| 3 | Functions: `weekend_frac`, `n_weekend_10d`, `expand_checkpoints(df, feat_cols, t_end, bins)` returning `(X, y, bin_end)`, `predict_p10(model, X, cutoffs)`, `blend(probs, how)` |
| 4 | The 6 unit tests below (always run, a few seconds) |
| 5 | `BUILD_DATA`: rebuild `historical_ext` with `time_to_churn_d` from the Construction functions, cast to float32, cache outside Git |
| 6 | `RUN_EXPERIMENTS`: Stage 0 to 2 loops, results written to a JSON outside Git |
| 7 | `SAVED_RESULTS`: the verified result tables embedded as a dict (as in the ad-proneness notebook), printed when the switches are off |
| 8 | `REFIT_MODELS`: Stage 3 refit, only if the gate passed |

**Six synthetic unit tests** (`t_end = 2018-11-10` unless stated):

1. **Early churner** (cutoff Oct 25, `T = 3.2`): rows for checkpoints 0 (`y = 0`) and 1 (`y = 1`) only.
2. **Partial-checkpoint guard** (cutoff Nov 5, `T = 4.5`): checkpoint 2 ends Nov 11 > Nov 10 and is excluded; rows 0 and 1, both `y = 0`.
3. **Censoring after the wall** (cutoff Nov 5, `T = 7.0`, i.e. Nov 12): rows 0 and 1, both `y = 0`.
4. **One day left** (cutoff Nov 9, `T = 0.5`): no row under BINS_5.
5. **Tail churner under BINS_7** (cutoff Oct 21, `t_end = Nov 20`, `T = 12`): checkpoints 0 to 4 with `y = 0`, checkpoint 5 (`[10,14)`) with `y = 1`, no checkpoint 6; `predict_p10` calls the model on BINS_5 only.
6. **Recombination and calendar:** a constant hazard 0.01 gives `p10 = 1 - 0.99**5 = 0.0490099501`; for cutoff 2018-11-20, `bin_weekend_frac = [0, 0, 1, 0, 0]` and `n_weekend_10d = 2`; for a fitted checkpoint LR, the within-date ranking of `p10` equals the ranking of `eta(x)` (Spearman 1.0).

**Assertions inside every fold and date:**

- `set(tr_u).isdisjoint(va_u)` and the 15% holdout users are absent from both;
- `bin_end.max() <= vd` for every checkpoint table;
- validation labels identical across arms (same users, same order, same hash);
- `time_to_churn_d`, `cutoff` and `y` never in `X`;
- per-checkpoint positive rate between 0.3% and 3%, and rows per checkpoint non-increasing for the same set of cutoffs;
- for unweighted arms, mean `p10` within a factor 2 of the validation churn rate.

---

## 6. Compute, RAM and hygiene

**Measured on Dec 10** (cloud container, 4 CPUs, 15 GB RAM, Python 3.12, scikit-learn and LightGBM as pinned in `dataset4/requirements.txt`):

| Job | Rows | Time | Peak memory |
|---|---|---|---|
| Stage 0, one fold (A, A0, A0_wk, B0, B with LR + LightGBM, 2 parity fits, 3 dates), 1 thread | up to 779,836 checkpoint rows at Nov 10 | 15 min (Nov 3 about 3 min, Nov 6 about 5 min, Nov 10 about 8 min) | two folds in parallel fit in 15 GB; a third 4-core job alongside was killed for memory |
| Stage 1 trees subset, one fold (A, A0_wk, B with LR + LightGBM + RF), 2 threads | as above | Nov 3 7 min, Nov 6 13 min | 4.5 GB at Nov 3, 5.8 GB at Nov 6; killed for memory at Nov 10 (7.3 GB) while the full refit ran alongside |
| Stage 1 trees subset, light mode (no checkpoint RF), 1 thread | as above | about 23 min per fold: 8 min of loading and ad-proneness columns, then 12 to 15 min for the three dates; holdout 30 min | 4.5 GB at Nov 3, 5.8 GB at Nov 6, 7.4 GB at Nov 10 (8.9 GB for the holdout, trained on all 85%) |
| Full refit of Arm B (Oct 21 to Nov 18 cutoffs, BINS_5, float32), 2 threads | 1,892,601 checkpoint rows (5.8 times the 325,018 binary rows), positive rate 0.98% | 44 min: ad-proneness columns 2 min, LightGBM 4.5 min, RF (`max_samples = 1/E`) 38 min, LR 2 min | 6.5 GB after LightGBM, 9.4 GB at the end |

The 1,892,601 checkpoint rows and the 135,735 extra snapshots for Nov 11 to 19 match the counts in the Dec 7 memo exactly.

**For a 16 GB Windows laptop:** run one fold at a time; cast the numeric columns to `float32` before the expansion; delete the raw event logs once the ad-proneness columns are built; `del` the list of per-checkpoint parts right after `pd.concat`; cap the random forest's rows per tree (`max_samples`, see Section 4.2 for the event-parity value); `n_jobs = 2` to 4; never run a full refit and a Stage 1 fold at the same time. With these settings the full refit peaks near 9.5 GB, so close other heavy applications first. Measured wall time on 4 cores: Stage 0 about 75 min (two folds at a time), Stage 1 trees subset about 40 min per fold with the checkpoint RF and about 20 min without it, full refit 44 min (of which 38 min for the checkpoint RF).

**Hygiene checklist**

- [ ] `Dataset 4 - Construction.ipynb` and `Dataset 4 - Modelling.ipynb` untouched.
- [ ] No parquet, CSV or result JSON committed; caches go next to the Dataset 4 exports. The repo has no `.gitignore`, so this relies on care at commit time; a 3-line `.gitignore` (`*.parquet`, `dataset4/*.csv`, `memo_tests/*.parquet`) would make it automatic.
- [ ] Notebook committed with outputs cleared and no local paths (README rule, M1).
- [ ] The 8 constant or boundary columns of `DATA_AUDIT_M2.md` may be dropped in the new notebook (no effect on any model, verified in M2).
- [ ] Every result line in the README and in `IDEAS_NOT_KEPT.md` names its script, its stage and its gate outcome.
- [ ] Anything submitted to Kaggle is logged with its version number and public score.

---

## Sources

- Efron, B. (1988). Logistic regression, survival analysis, and the Kaplan-Meier curve. *JASA* 83(402).
- Singer, J. D., and Willett, J. B. (1993). It's about time: using discrete-time survival analysis to study duration and the timing of events. *Journal of Educational Statistics* 18(2).
- Kvamme, H., and Borgan, Ø. (2021). Continuous and discrete-time survival prediction with neural networks. *Lifetime Data Analysis* 27.
- Menon, A. K., Narasimhan, H., Agarwal, S., and Chawla, S. (2013). On the statistical consistency of algorithms for binary classification under class imbalance. *ICML*.
- Forman, G. (2008). Quantifying counts and costs via classification. *Data Mining and Knowledge Discovery* 17(2).
- Lipton, Z. C., Wang, Y.-X., and Smola, A. J. (2018). Detecting and correcting for label shift with black box predictors. *ICML*.
- Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities. *Neural Computation* 14(1).
- Kim, D. I., Lai, W. S., and Zhang, K. W. (2026). Tabular foundation models can do survival analysis. arXiv:2601.22259.
- Dec 7 memo: `Discrete-time survival - memo and implementation plan.md`; scripts `dataset4/memo_tests/q19.py`, `q22.py`, `q33_stage0.py`; audit notes `dataset4/DATA_AUDIT_M2.md`.
