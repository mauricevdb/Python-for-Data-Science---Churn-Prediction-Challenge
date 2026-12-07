# Memo: Discrete-Time Survival (2-Day Checkpoints) on Top of Dataset 4

**Status:** Proposal and step-by-step implementation guide (no survival models have been trained or evaluated yet).

**Summary:** Dataset 4 currently trains on one all-or-nothing question (*"will this user cancel sometime in the next 10 days?"*). That forces us to discard the freshest 8–9 days of logs before every cutoff and labels day-11 churners as `0` alongside loyal users. By splitting the 10-day window into **five 2-day checkpoints** (discrete-time survival), we keep the exact same models (`logreg`, `lgbm`, `rf`) and all 147 Dataset 4 features, unlock the missing recent days cleanly without leakage, and turn the checkpoint scores back into an exact 10-day churn probability—without touching `Dataset 4 - Construction.ipynb` or `Dataset 4 - Modelling.ipynb`.

---

### In short

Instead of asking whether the user will cancel sometime in the next 10 days, we split those 10 days into **five 2-day checkpoints** and ask a sequence of smaller yes/no questions: "Will they cancel in days 0–2? If they are still active, what about days 2–4? Days 4–6? Days 6–8? Days 8–10?"

### Two concrete problems this fixes in our project

1. **We throw away the freshest days before every boundary.**  
   Our training log ends on **Nov 20**. To answer *"did this user cancel in the next 10 days?"* for a snapshot on **Nov 15**, we would need to see up to **Nov 25**—which does not exist. So Dataset 4 stops on **Nov 10** and throws **Nov 11–19** away.

| Regime (boundary `t_end`) | Binary cutoffs used | Binary snapshots | Extra cutoffs unlocked by 2-day checkpoints | Extra snapshots unlocked | Extra observed cancels before `t_end`‡ |
|---|---|---:|---|---:|---:|
| Val `Nov 03` (all users†) | `Oct 21 – Oct 24` (4d) | `61,978` | `Oct 25 – Nov 01` (+8d) | **`+124,473` (+200.8%)** | `+3,721` |
| Val `Nov 06` (all users†) | `Oct 21 – Oct 27` (7d) | `108,698` | `Oct 28 – Nov 04` (+8d) | **`+124,218` (+114.3%)** | `+3,200` |
| Val `Nov 10` (all users†) | `Oct 21 – Oct 31` (11d) | `170,910` | `Nov 01 – Nov 08` (+8d) | **`+123,543` (+72.3%)** | `+3,464` |
| **Full refit `Nov 20`** | `Oct 21 – Nov 10` (21d) | `325,018` | **`Nov 11 – Nov 18` (+8d)** | **`+120,826` (+37.2%)** | `+2,942` |

*†In Dataset 4's 70/30 validation splits (`tr_u`), row counts are ~70% of the full-population numbers above; the percentage gains are identical. `Nov 11 – Nov 18` gives 41–48 days of visible history—the closest match to Kaggle's `Nov 20` prediction table (`50` days of history) for cumulative features like `days_since_first_seen` and `cum_ads`. (2-day checkpoints leave out only `Nov 19`, since it has 1 day left before `Nov 20`; 1-day checkpoints would unlock `Nov 19` too, for `+135,735` snapshots / `+41.8%`.)*  
*‡Raw cancellations falling between the extra cutoff and `t_end`; under the strict complete-checkpoint rule below, full refit on `Nov 20` adds `+2,662` complete-bin cancellation events on top of the `15,905` binary positives.*

2. **The 10-day cliff sends noisy signals to the model.**  
   If a user (call it 'Alex') is unhappy and cancels **11 days** after cutoff `D`. On day `D`, Dataset 4 labels Alex **`0` ("did not churn")**—identical to a loyal user who never leaves. The very next day (`D + 1`), on ~95% identical features, Alex flips to **`1` ("churned")**.  
   In our actual `train.parquet` logs (on `Oct 21 – Oct 31`, where full 20-day follow-up exists), Dataset 4 labels `162,132` snapshots as `y = 0`, yet **`3,931` (`2.42%`) cancel in days 10–15** and **`7,822` (`4.82%`) cancel in days 10–20**—nearly as large as the `~5.1%` positive rate inside days 0–10.  
   With checkpoints, we can optionally include two extra training checkpoints for **days 10–14** and **days 14–20** so the model learns that users like Alex are high-risk, **while at prediction time we still only combine the first 10 days**. That solves the cliff without changing Kaggle's 10-day target (unlike the rejected 20-day binary label in `IDEAS_NOT_KEPT.md`).

---

### How checkpoints work: same models, reshaped table

We reuse `LogisticRegression`, `LGBMClassifier`, and `RandomForestClassifier`, and simply expand each `(userId, cutoff)` snapshot into one row per **fully observable** 2-day checkpoint, adding columns that tell the model *which* checkpoint that row represents.

Look at three users assuming the log ends on `Nov 20`:

| User & cutoff | What actually happened | Rows added to the checkpoint training table |
|---|---|---|
| **Sarah (`Oct 25`)** | Cancels on **day 3** | • `days 0–2` → `0` (still active)  <br>• `days 2–4` → `1` (cancelled here!)  <br>*(stop — she already left, so no rows for days 4–10)* |
| **Sam (`Nov 15`)** | Still active on `Nov 20` *(5 days left before log ends)* | • `days 0–2` (`Nov 15–16`) → `0`  <br>• `days 2–4` (`Nov 17–18`) → `0`  <br>*(stop — `Nov 19–20` is only 1 day, not a complete 2-day window)* |
| **Jordan (`Oct 25`)** | Still active past day 10 | • All 5 checkpoints (`0–2`, `2–4`, `4–6`, `6–8`, `8–10`) → `0` |

Notice **Sam**: Dataset 4 threw Sam away completely because `Nov 15` is only 5 days before `Nov 20`. Here, Sam still contributes two clean training rows.

> **Critical fairness rule — complete checkpoints only:**  
> Never include a half-finished checkpoint (like Sam's day 5 inside `[4, 6)`), even if someone *did* cancel on day 5. If you include the person who cancelled on day 5 (`y = 1`) while dropping Sam (`y = 0`, unknown on day 6), you artificially inflate the churn rate of that checkpoint. Only keep a checkpoint when its **entire 2-day window finishes on or before `t_end`**.

---

### Turning 5 checkpoint scores back into one 10-day churn score

When we score a user on `Nov 20`, we ask our trained model 5 times for that user—once per 2-day checkpoint (`0–2`, `2–4`, `4–6`, `6–8`, `8–10`).

Suppose the model predicts a **1% chance of cancelling** in each 2-day checkpoint:

1. That means a **99% chance of staying** through each checkpoint (`1 - 0.01 = 0.99`).
2. To make it through all 10 days without cancelling, the user has to stay through **all five checkpoints in a row**:  
   `0.99 × 0.99 × 0.99 × 0.99 × 0.99 = 0.9510` (**95.1%** chance of staying).
3. Flip it around: **`100% − 95.1% = 4.9%`** chance of cancelling within 10 days.

In general, if the model predicts checkpoint churn probabilities `h_0, h_1, h_2, h_3, h_4` for a user:

```text
P(cancel within 10 days) = 1 - (1 - h_0) * (1 - h_1) * (1 - h_2) * (1 - h_3) * (1 - h_4)
```

From that point on, everything works exactly like Dataset 4: average the 10-day probabilities across the 3 models, rank the users, and flag the top 45% (or test the probability-calibrated threshold).

> **Why standard binary classifiers work out of the box:**  
> In survival analysis, this setup is called **discrete-time Logistic-Hazard** (or *survival stacking*). It is a classic theorem (Efron, 1988; Singer & Willett, 1993; Zhong & Tibshirani, 2019; Kvamme & Borgan, 2021) that fitting a standard binary classifier with ordinary unweighted log-loss on this checkpoint table maximizes the exact right-censored survival likelihood. No custom survival loss or weighting is needed. *(Full equations and likelihood proof are saved in the companion technical note linked in Sources.)*

---

### Two project-specific guardrails (verified on `train.parquet`)

1. **Turn OFF `class_weight='balanced'` inside checkpoint models.**  
   In `train.parquet`, actual churn is roughly **`0.49%` per day**, or **`~0.98%` per 2-day checkpoint** (`1 - 0.9951^10 ≈ 4.8%` over 10 days). If you keep Dataset 4's `class_weight='balanced'`, the classifier gets pushed to predict roughly **50% risk per checkpoint**. Multiplying five 50% survival chances gives `1 - 0.5^5 = 96.9%` (and `99.9%` for 10 daily checkpoints), smashing almost every user up against `1.0` and distorting rankings.  
   **Rule:** Always train checkpoint models with **`class_weight=None`** so their probabilities reflect real risk, multiply them into a real 10-day probability, and apply Balanced Accuracy thresholding only *afterward*.
2. **Tell each checkpoint whether it hits a weekend (`bin_weekend_frac`).**  
   In `train.parquet`, cancellations drop by **46.1%** on weekends: weekdays average **`702.8` cancels/day** (`Mon 707, Tue 695, Wed 711, Thu 724, Fri 677`), while Saturday and Sunday average **`378.5` cancels/day** (`Sat 396, Sun 361`).  
   Because every checkpoint `[cutoff + a0, cutoff + a1)` lands on known calendar dates, we can compute the exact fraction of Saturday/Sunday days inside it—both in training and for `Nov 20–29` with zero leakage. For Kaggle's `Nov 20, 2018` (a Tuesday):

| Checkpoint | Calendar dates | `bin_weekend_frac` |
|---|---|---:|
| `0` (`days 0–2`) | Tue `Nov 20`, Wed `Nov 21` | `0.0` |
| `1` (`days 2–4`) | Thu `Nov 22`, Fri `Nov 23` | `0.0` |
| `2` (`days 4–6`) | **Sat `Nov 24`, Sun `Nov 25`** | **`1.0`** |
| `3` (`days 6–8`) | Mon `Nov 26`, Tue `Nov 27` | `0.0` |
| `4` (`days 8–10`) | Wed `Nov 28`, Thu `Nov 29` | `0.0` |

Passing `bin_weekend_frac` prevents the model from confusing a quiet weekend with a loyal user.

---

## 2. Why We Need a Controlled Multi-Arm Test (A vs. A0 vs. B vs. C)

Because checkpoints require turning off `class_weight='balanced'`, comparing Dataset 4 (`balanced`) directly against checkpoints (`unweighted`) would mix **two** changes at once. To know for sure what drove any lift, we run four arms on the exact same users, validation dates, 147 features, and evaluation labels:

| Arm | Training cutoffs | Target & class weights | What it isolates |
|---|---|---|---|
| **A — Reference** | `Oct 21 .. vd - 10d` | Binary 10d, `class_weight='balanced'` | Current Dataset 4 + `add_totals()` 3-model benchmark (`68.91%` BA45) |
| **A0 — Unweighted control** | `Oct 21 .. vd - 10d` | Binary 10d, **`class_weight=None`** | Effect of removing `class_weight` distortion alone |
| **B — `5×2d` checkpoints** | `Oct 21 .. vd - 2d` | Checkpoints `[0,2)..[8,10)`, `class_weight=None` | Effect of exact timing + 8 extra fresh right-censored days |
| **C — `7-bin` checkpoints** | `Oct 21 .. vd - 2d` | Checkpoints `[0..10)` **+ `[10,14), [14,20)`**, scored only on `[0..10)` | Effect of learning from day-11–19 boundary churners |

- **A0 vs. A** checks whether removing `class_weight='balanced'` helps or hurts on its own.
- **B vs. A0** isolates the pure gain of **2-day checkpoints + unlocking 8 fresh recent days**.
- **C vs. B** checks whether adding **tail checkpoints (`10–14`, `14–20`)** reduces boundary noise further.
- **Keep the comparison clean:** do not mix this test with Markov user types, recency/persistence features, or weekly trends. Leave Dataset 4's inherited `.last()` profile columns (`gender`, `userAgent`, `location`) untouched across all arms so the comparison stays strictly paired, and report that point-in-time caveat separately.

---

## 3. Where This Plugs Into the Dataset 4 Notebooks

Two structural facts about Dataset 4 make this clean to implement:

1. **We do NOT need new feature engineering.**  
   In `Dataset 4 - Construction.ipynb` (Cells 3, 6, 8), `daily()`, `window_feats()`, `snapshot()`, `lifetime_feats()`, and `build_life()` already build all 144 base features from `daily_train`, and `add_totals()` in `Dataset 4 - Modelling.ipynb` (Cell 12) adds the 3 fatigue totals (`147` features total). All we need from the construction stage is to **extend the historical cutoff dates from `Nov 10` to `Nov 19`** and store one extra metadata column: **`time_to_churn_d`** (exact days from `cutoff` to cancellation, or `NaN` if the user never cancelled).
2. **We MUST expand checkpoints inside the validation loop (not during construction).**  
   Each validation date `vd` (`Nov 3`, `Nov 6`, `Nov 10`) acts as a strict wall in time (`t_end = vd`). Expanding before splitting would risk leaking cancellations after `vd` or leaking validation users (`va_u`) into training.

**Clean two-stage flow** (in a standalone companion notebook `dataset4/Dataset 4 - Discrete-Time Survival.ipynb`, leaving `Dataset 4 - Construction.ipynb` and `Dataset 4 - Modelling.ipynb` untouched):

```text
Raw logs (../baseline/train.parquet)                 ../baseline/test.parquet
   │  [Stage 1: reuse daily() + build_life()             │  [Unchanged Nov 20 build]
   │   cutoffs Oct 21..Nov 19 + add_totals()             │   + add_totals()
   │   keep time_to_churn_d, y, cutoff]                  │
   ▼                                                     ▼
Extended historical table (460,753 rows)            prediction_f (2,903 rows)
   │
   ▼
Inside EACH outer (seed, vd) split (Modelling Cell 6):
  1. Split users 70/30 into tr_u / va_u (identical to Dataset 4)
  2. Mask any cancel >= vd as censored; expand tr_u into complete pre-vd checkpoints
  3. Fit unweighted logreg + lgbm + rf on the checkpoint table
  4. Score va_u across the 5 checkpoints [0..10) -> p_10d = 1 - prod(1 - h_j)
  5. Compare against identical va_u binary y_10 (BA@top45%, BA@prior, AUC, Brier)
```

**Zero new packages & practical RAM sizing (`float32`, 147 features):**  
Our local Python 3.12 environment already has `pandas`, `numpy`, `pyarrow`, `scikit-learn`, and `lightgbm`—nothing extra to install. Expanding to 2-day checkpoints stays well inside normal laptop memory:

| Checkpoint grid | Val `Nov 03` (`tr_u`) | Val `Nov 06` (`tr_u`) | Val `Nov 10` (`tr_u`) | Full refit `Nov 20` (100%) | Positive rate | Est. RAM (`float32`) |
|---|---:|---:|---:|---:|---:|---:|
| **`5×2d [0..10)` (Arm B)** | `427,925` | `587,685` | `800,206` | `1,892,601` | `0.98%` | `0.24 – 1.06 GB` |
| **`7-bin [0..20)` (Arm C)** | `427,925` | `618,451` | `882,396` | `2,302,216` | `1.22%` | `0.24 – 1.29 GB` |
| *10×1d `[0..10)` (reference)* | *`906,875`* | *`1,225,631`* | *`1,649,020`* | *`3,849,968`* | *`0.49%`* | *`0.51 – 2.15 GB`* |

Starting with 2-day checkpoints (`5×2d` and `7-bin`) uses half the RAM of 1-day bins and doubles the positive rate per bin (`~1.0%` vs `~0.5%`), making tree splits more stable.

---

## 4. Step-by-Step Implementation Guide

### Step 1 — Extend Dataset 4's historical table to `Nov 19` and store `time_to_churn_d`

Copy `daily()`, `window_feats()`, `snapshot()`, `build()`, `lifetime_feats()`, `build_life()` from `Dataset 4 - Construction.ipynb` (Cells 3 and 6) and `add_totals()` from `Dataset 4 - Modelling.ipynb` (Cell 12) into the companion notebook, with **two small changes** to `build()` and Cell 8:

1. **Store exact residual time-to-churn inside `build()`:**  
   Right next to `f['y'] = ((cd >= t) & (cd < t + H)).astype(int).values`, add:
   ```python
   f['time_to_churn_d'] = ((cd - t).dt.total_seconds() / 86400.0).values
   ```
   *(We verified on `train.parquet` that Construction Cell 8's `churn = daily_train[daily_train.p_Cancellation_Confirmation > 0].groupby('userId').last_time.min()` matches exact `Cancellation Confirmation` timestamps to `0.0` seconds for all `4,271` cancelling users.)*
2. **Extend the historical cutoff range in Cell 8** from `2018-10-21..2018-11-10` to **`2018-10-21..2018-11-19`**:
   ```python
   historical_ext = build_life(
       daily_train,
       users_train,
       churn,
       pd.date_range('2018-10-21', '2018-11-19', freq='1D'),
       [3, 7, 14, 20],
   )
   historical_ext = add_totals(historical_ext)
   ```
3. **Cast numeric feature columns to `float32`** (keeping `cutoff`, `y`, `time_to_churn_d`, and categoricals `gender`, `device`, `browser` as-is) to halve memory usage.
4. **Sanity assertions before moving on:**
   - `len(historical_ext) == 460_753` total snapshots (`325,018` on `Oct 21 – Nov 10` matching Dataset 4 row-for-row, plus `135,735` on `Nov 11 – Nov 19`).
   - Every row with `y == 1` has `0.0 <= time_to_churn_d < 10.0`.
   - Define `META_COLS = ['y', 'cutoff', 'time_to_churn_d']` and `FEAT_COLS = [c for c in historical_ext.columns if c not in META_COLS]` (`len(FEAT_COLS) == 147`). **Never pass `time_to_churn_d` or `cutoff` into `X`.**

---

### Step 2 — Write the checkpoint expansion function (`expand_checkpoints`)

This ~25-line function converts any pre-`t_end` snapshot table into the stacked checkpoint training table while strictly enforcing censoring at `t_end` and the complete-checkpoint rule:

```python
BINS_5 = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
BINS_7 = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 14), (14, 20)]

def bin_weekend_fraction(cutoffs, a0, a1):
    """Fraction of Sat/Sun calendar days inside [cutoff + a0, cutoff + a1)."""
    days = [
        ((cutoffs + np.timedelta64(d, 'D')).dt.dayofweek >= 5).astype(np.float32).to_numpy()
        for d in range(a0, a1)
    ]
    return np.mean(days, axis=0).astype(np.float32)

def expand_checkpoints(df, feat_cols, t_end, bins):
    """Turn snapshots into strictly observable checkpoint rows ending on or before t_end."""
    t_end = pd.Timestamp(t_end)
    df = df.loc[df['cutoff'] < t_end]
    c_days = (t_end - df['cutoff']).dt.total_seconds() / 86400.0
    # Hide any cancellation happening at or after t_end (zero look-ahead)
    t_obs = df['time_to_churn_d'].where(df['time_to_churn_d'] < c_days, np.nan)

    X_parts, y_parts, bin_end_parts = [], [], []
    for j, (a0, a1) in enumerate(bins):
        # Keep row ONLY if: (1) full checkpoint finishes by t_end, AND (2) user still active at a0
        valid = (c_days >= a1) & (t_obs.isna() | (t_obs >= a0))
        if not valid.any():
            continue
        sub = df.loc[valid, feat_cols].copy()
        sub['bin_idx'] = np.int8(j)
        sub['bin_len'] = np.float32(a1 - a0)
        sub['bin_weekend_frac'] = bin_weekend_fraction(df.loc[valid, 'cutoff'], a0, a1)
        X_parts.append(sub)
        y_parts.append(((t_obs.loc[valid] >= a0) & (t_obs.loc[valid] < a1)).astype(np.int8).to_numpy())
        bin_end_parts.append(df.loc[valid, 'cutoff'] + np.timedelta64(a1, 'D'))

    return (
        pd.concat(X_parts, axis=0, ignore_index=True),
        np.concatenate(y_parts),
        pd.concat(bin_end_parts, ignore_index=True),
    )
```

Notice why we return `bin_end_parts`: it gives us a one-line leakage assertion inside every validation split (`assert bin_ends.max() <= vd`).

---

### Step 3 — Pass a 5-case synthetic unit test before fitting on real data

Following the same practice as `Dataset 4 - Recency and persistence.ipynb`, write a fast `survival_fixture_test()` on 5 hand-crafted snapshots tested against `t_end = '2018-11-10'` with `BINS_5`, and run it before touching real models:

1. **Early churner (`cutoff = Oct 25`, cancels at `T = 3.2` days):** emits checkpoint `0 (y=0)` and checkpoint `1 (y=1)` only—exits the risk set for checkpoints `2, 3, 4`.
2. **Partial-checkpoint guard (`cutoff = Nov 05`, `5` days left, cancels at `T = 4.5` days):** checkpoint `2 ([4, 6))` ends on `Nov 11 > Nov 10`, so it is **excluded**; emits only checkpoints `0 (y=0)` and `1 (y=0)`.
3. **Post-boundary censoring (`cutoff = Nov 05`, cancels at `T = 7.0` days = `Nov 12 >= t_end`):** masked as censored; emits checkpoints `0 (y=0)` and `1 (y=0)`.
4. **1-day-left snapshot (`cutoff = Nov 09`, cancels at `T = 0.5` days):** `1 < 2`, so it emits `0` rows under `BINS_5` (no asymmetric positive inclusion).
5. **Probability recombination check:** a dummy model predicting a constant `0.01` risk on every checkpoint must return `1 - 0.99**5 = 0.0490099501` via `predict_10d_churn()` below.

---

### Step 4 — Adapt Dataset 4's three models cleanly (unweighted + `bin_idx`)

Reuse the exact hyperparameters from `Dataset 4 - Modelling.ipynb` (Cells 4 and 15), with **three targeted adjustments**:

1. **Add `bin_idx` to the categorical columns:**  
   `CAT_SURV = ['gender', 'device', 'browser', 'bin_idx']` (while keeping `bin_len` and `bin_weekend_frac` numeric).  
   *Why?* One-hot encoding `bin_idx` lets `LogisticRegression` learn a separate baseline risk for each checkpoint instead of forcing a straight line across checkpoints, and handles both `BINS_5` and `BINS_7` seamlessly.
2. **Set `class_weight=None` on all three models** (for Arms A0, B, and C):
   - `LogisticRegression(class_weight=None, max_iter=3000, C=0.1)`
   - `LGBMClassifier(..., class_weight=None, random_state=42, verbosity=-1)` (all other hyperparameters identical to Modelling Cell 4)
   - `RandomForestClassifier(..., class_weight=None, n_jobs=-1, random_state=42)` (all other hyperparameters identical to Modelling Cell 15)
3. **Keep `RandomForestClassifier` fast and within RAM:**  
   Because the stacked table has ~5× as many rows as a single binary table, fitting 300 full-bootstrap RF trees on `800k–2.3M` rows can be slow. Choose one clean option (and document it):
   - **Option 1 (simplest):** keep one stacked RF and pass **`max_samples=0.25`** (each tree sees ~200k–575k rows, similar to Dataset 4's existing RF).
   - **Option 2 (zero row expansion for RF):** fit `K` separate RFs (one per checkpoint `j`, each on ~160k–430k rows with no `bin_idx` column needed) and score each checkpoint with its matching RF.

---

### Step 5 — Combine checkpoint scores into one 10-day churn probability

At prediction time on any cutoff table `Xva` (validation `va_u` or Kaggle's `prediction_f`), loop over **only the 10-day checkpoints (`BINS_5`)**—even if the model was trained on `BINS_7`!

```python
def predict_10d_churn(fitted, Xva, cutoff_series, bins_10d=BINS_5):
    """Score P(cancel within 10 days) = 1 - prod_{j in 0..4}(1 - h_j)."""
    surv = np.ones(len(Xva), dtype=np.float64)
    for j, (a0, a1) in enumerate(bins_10d):
        Xb = Xva.copy()
        Xb['bin_idx'] = np.int8(j)
        Xb['bin_len'] = np.float32(a1 - a0)
        Xb['bin_weekend_frac'] = bin_weekend_fraction(cutoff_series, a0, a1)
        h_j = fitted.predict_proba(Xb)[:, 1]
        surv *= (1.0 - h_j)
    return 1.0 - surv
```

- **Blending the 3 models:** Compute the equal-weight average `p_blend = (p_logreg + p_lgbm + p_rf) / 3` (matching Dataset 4's final blend). As a quick diagnostic, also check **rank-averaging** the 3 models' 10-day scores to confirm no single model's probability scale dominates.

---

### Step 6 — Hook into Dataset 4's validation loop (`Modelling Cell 6`) with zero leakage

Keep Dataset 4's exact 6 paired evaluations (`seed in (0, 1)`, 70/30 `train_test_split` on `sorted(users)`, `val_dates = pd.to_datetime(['2018-11-03', '2018-11-06', '2018-11-10'])`):

- **Validation slice (100% identical across all arms):**
  - `vam = historical_ext.index.isin(va_u) & (historical_ext['cutoff'] == vd)`
  - `Xva = historical_ext.loc[vam, FEAT_COLS]`, `yva = historical_ext.loc[vam, 'y'].to_numpy()`, `cva = historical_ext.loc[vam, 'cutoff']`.
- **Training slices:**
  - **Arms A & A0:** `trm = historical_ext.index.isin(tr_u) & (historical_ext['cutoff'] + np.timedelta64(10, 'D') <= vd)` (exact same training rows as Dataset 4).
  - **Arms B & C:** pass `historical_ext.loc[historical_ext.index.isin(tr_u)]` into `expand_checkpoints(..., t_end=vd, bins=BINS_5 or BINS_7)`.
- **Per-split leakage assertions (mandatory inside every fold):**
  - `assert set(tr_u).isdisjoint(va_u)`
  - `assert bin_ends.max() <= vd` (no checkpoint crosses `vd`)
  - `assert yva` and `len(yva)` match Arm A identically.
- **Metrics to log per `(seed, vd)` and arm:**
  1. **`BA@top45%` (primary apples-to-apples):** balanced accuracy flagging `p_blend >= np.quantile(p_blend, 0.55)` (Dataset 4's exact final rule).
  2. **`BA@prior` (Bayes-optimal check for calibrated models):** balanced accuracy flagging `p_blend >= p_blend.mean()` (Menon et al., 2013: for well-calibrated probabilities, thresholding at the class prior maximizes Balanced Accuracy without guessing a fixed 45% share).
  3. **`ROC-AUC`:** threshold-free ranking quality.
  4. **`Brier score` + mean predicted probability vs. `yva.mean()`:** checks whether the 10-day survival probabilities are genuinely well-calibrated.

---

### Step 7 — Sanity-check the learned checkpoint risks before trusting any score

Before looking at the leaderboard table, inspect one split's fitted Arm B / Arm C predictions to confirm the survival mechanics behaved sensibly:

- **Calibration check:** Does the average predicted 2-day risk sit near `~1.0%`, and does the average combined 10-day probability `p_blend.mean()` sit close to the real validation churn rate (`~4.4% – 4.9%`)? If it is way off (e.g., `> 15%`), check that `class_weight=None` was actually applied.
- **Weekend sanity check:** On `va_u`, compare the average predicted hazard `h_j` on weekend checkpoints (`bin_weekend_frac == 1.0`) vs. weekday checkpoints (`0.0`). Weekend risk should be noticeably lower.
- **Feature-time interaction check (LightGBM):** Verify that `bin_idx` and `bin_weekend_frac` receive non-zero split importance (confirming trees use checkpoint timing rather than ignoring it).

---

### Step 8 — Decision gate & refit on `Nov 20` (only if it clears the bar)

Lock the promotion rule **before** running on real data:

1. **Beat BOTH Arm A and Arm A0** on the 3-model blend by at least **`+0.50` percentage points** mean Balanced Accuracy across the 6 evaluations.
2. **Consistency:** win on at least **5 of 6 splits** (or **4 of 6** if mean `ROC-AUC` improves by at least **`+0.30 pp`**).
3. **Calibration & ranking intact:** no degradation (`>= 0.00 pp`) in mean `ROC-AUC` or `Brier score` relative to Arm A0.

Even a passing run is a **local development result**, not a proven Kaggle public/private leaderboard gain.

**Only if Arm B or Arm C clears the gate and we decide to produce a candidate submission:**
- Refit the winning arm on **100% of historical users** (`historical_ext`) with `t_end = pd.Timestamp('2018-11-20')`—this finally trains on **`Nov 11 – Nov 18`** (`+120,826` fresh snapshots).
- Score `prediction_f` (`2,903` rows, `cutoff = 2018-11-20`) with `predict_10d_churn(..., bins_10d=BINS_5)` (using the exact `Nov 20–29` weekend fractions from Section 1).
- Compare flagged share and label agreement against `submission_dataset4_rf.csv`, preserve `.fillna(1)` for the one prediction user who only has logged-out events (matching Modelling Cell 15), and submit only after manual review.

---

## 5. Optional Variant to Test Later: Direct Multi-Horizon Prediction (`CF-BCE`)

Instead of multiplying five 2-day probabilities, a recent classification reduction (Kim, Lai & Zhang, 2026) trains one model to predict **`P(cancel within h days)` directly** across horizons `h in {2, 4, 6, 8, 10, 14}`, passing `horizon` as an input column:

- **Pros:** predicts the 10-day probability in a single pass (no multiplying 5 predictions), and in LightGBM setting `monotone_constraints` to `+1` on `horizon` guarantees that 10-day risk is always `>=` 8-day risk.
- **Must-have fairness rule:** include snapshot `(user, cutoff)` at horizon `h` **only when `cutoff + h <= t_end`**. Keeping someone who cancelled early when `cutoff + h > t_end` while dropping survivors whose outcome at `h` isn't known yet creates a documented upward bias (Kvamme & Borgan, 2023).
- **Why we test checkpoints first:** `Nov 11–18` only provide horizons `h <= 8` in `CF-BCE` (so the model must extrapolate to `h = 10`), whereas 2-day checkpoints plug `Nov 11–18` directly into the exact checkpoint risks `h_0..h_3` that compose the 10-day score.

---

## 6. Repo Hygiene Checklist

- Leave `dataset4/Dataset 4 - Construction.ipynb` and `dataset4/Dataset 4 - Modelling.ipynb` untouched during evaluation.
- Put the experiment in a standalone notebook (`dataset4/Dataset 4 - Discrete-Time Survival.ipynb`) with `BUILD_DATA = False` and `REFIT_MODELS = False` switches at the top, mirroring `Dataset 4 - Recency and persistence.ipynb`.
- Keep any locally cached `dataset4_historical_ext.parquet` out of Git (never commit parquet data or large artifacts), and clear all notebook cell outputs before opening a PR.

---

## Sources

- Efron, B. (1988), *Logistic regression, survival analysis, and the Kaplan-Meier curve*, JASA.
- Singer, J. D., & Willett, J. B. (1993), *It's about time: Using discrete-time survival analysis to study duration and the timing of events*, Journal of Educational Statistics.
- Zhong, C., & Tibshirani, R. (2019), *Survival analysis as a classification problem*, [arXiv:1909.11171](https://arxiv.org/abs/1909.11171).
- Kvamme, H., & Borgan, Ø. (2021), *Continuous and Discrete-Time Survival Prediction with Neural Networks*, Lifetime Data Analysis; and (2023), *The Brier Score under Administrative Censoring: Problems and a Solution*, [JMLR](https://jmlr.org/papers/volume24/19-1030/19-1030.pdf).
- Kim, D. I., Lai, W. S., & Zhang, K. W. (2026), *Tabular Foundation Models Can Do Survival Analysis*, [arXiv:2601.22259](https://arxiv.org/abs/2601.22259).
- Menon, A. K., et al. (2013), *On the Statistical Consistency of Algorithms for Binary Classification under Class Imbalance*, ICML (Bayes-optimal thresholding for Balanced Accuracy).
- Companion files: [full mathematical specification](../../../../Research/Python-Data-Science/Discrete-time%20survival%20-%20theory%20and%20Dataset%204%20implementation.md), [Dataset 4 README at reviewed commit](https://raw.githubusercontent.com/mauricevdb/Python-for-Data-Science---Churn-Prediction-Challenge/e8d8e776a3cbae263e343c381b99b4e63609a8b1/dataset4/README.md), [Dataset 4 review memo](Dataset%204%20-%20Review%20and%20follow-up%20memo.md), and [saved baseline evaluations](results.json).
