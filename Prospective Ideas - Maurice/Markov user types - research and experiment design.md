# Memo: Markov-Chain User Types on Top of Dataset 4

**To:** Teammate (Dataset 4 author)  
**Status:** Proposal and step-by-step implementation guide. **No log audit, clustering, model fitting, or Kaggle submission has been run yet.** The improvement reported by classmates is a lead to test, not proven evidence on Dataset 4.

**Bottom line:** Dataset 4 already captures *how often* a user visits each page across 3/7/14/20-day and lifetime windows, but not *in what order* pages happen within a session. We can test whether **Markov-chain user types** add real churn signal by running a clean, leak-free **A / B / C ablation** on top of Dataset 4 without touching `Dataset 4 - Construction.ipynb` or `Dataset 4 - Modelling.ipynb`.

---

## 1. The Intuitive Idea

### What Dataset 4 currently misses

Look at two users who have the **exact same page counts** in a session (two songs, one ad, one `Help` visit):

- **User A:** `NextSong → Roll Advert → NextSong → Help`
- **User B:** `NextSong → NextSong → Roll Advert → Help`

In `dataset4_historical.parquet`, both users get identical `p_NextSong`, `p_Roll_Advert`, and `p_Help` counts. Yet their paths tell different stories: after seeing an ad, User A goes back to listening, while User B immediately heads to `Help`.

A **first-order Markov chain** captures this step-by-step order using a transition table: *"Given the user is on page `i`, what is the probability their very next click in the same session is page `j`?"* It looks only one click ahead—it does not model elapsed time between clicks or longer multi-step motifs. Clickstream research also cautions that first-order memory can miss longer browsing patterns (Montgomery et al., 2004), which is why we start simple and validate directly on our churn task rather than assuming a gain.

### How transitions become "user types" (3 steps)

1. **Learn a few typical navigation profiles (unsupervised).** From training users' sessions alone—**without looking at churn labels**—we learn `K = 3` typical transition tables (a *mixture of Markov chains*, following Cadez et al., 2003). Each profile represents a distinct browsing habit (for example, passive listening vs. active playlist/social use vs. friction-heavy navigation—though we only name profiles *after* inspecting the learned tables).
2. **Score each user at each cutoff `D`.** Looking at a user's sessions in the 20 days strictly before `D`, we calculate how closely their transitions match each of the 3 profiles. Instead of assigning a single arbitrary integer (`type = 1, 2, 3`), we output **soft membership probabilities**, e.g. `(0.70, 0.25, 0.05)`:
   - These numbers express **how strongly the user's recent navigation resembles each profile**, *not* a 70% probability of churning.
   - A user's inferred profile is **as of cutoff `D`**—it is not a permanent identity and can shift over time as their behavior changes.
   - If a user has no valid transitions in the window, we keep them in the table with missing (`NaN`) memberships rather than dropping them.
3. **Feed those profiles into Dataset 4's churn blend.** We append the membership columns to the existing Dataset 4 fatigue table (`add_totals`) and let `logreg + lgbm + rf` learn whether navigation profiles add predictive signal for 10-day churn.

> **Important nuance — unsupervised profiles vs. supervised sequence risk scores:**  
> What classmates described could mean one of two things:
> 1. **Unsupervised navigation profiles** (main guide below): profiles are learned purely from browsing sequences (Cadez et al., 2003).
> 2. **Supervised sequence model** (e.g., fitting one Markov chain on churners and one on non-churners, like Bertsimas et al. for purchase prediction, or replacing clusters with historical churn rates). That produces a **sequence risk score**, not a pure behavioral type. It is valid to test later, *only* if training predictions are generated strictly **out-of-fold** across disjoint user groups (see Section 5).

---

## 2. Why We Need a Three-Arm Test (A vs. B vs. C)

If we only compare "Dataset 4" against "Dataset 4 + Markov types" and see a lift, we won't know whether the gain came from **click order**, from **compressing page frequencies into clusters**, or simply from **knowing how many intra-session transitions occurred**. To separate those effects, we compare three arms on the exact same folds, users, models, and decision rule:

| Arm | Features fed to Dataset 4's 3-model blend | What it tests |
|---|---|---|
| **A — Reference** | Dataset 4 + Section 4 fatigue totals (`add_totals`) | Unchanged benchmark |
| **B — Orderless types** | A + coverage/volume diagnostics + `K = 3` soft types learned **without order** | Does summarizing page usage into clusters help? |
| **C — Markov types** | A + the **same** diagnostics + `K = 3` soft Markov types | Does **page order** add value beyond B? |

- **C vs. A** tells us whether the new feature block improves churn prediction.
- **C vs. B** tells us whether **conditioning on the previous page** actually matters. Arm B must use the **exact same destination events** as Arm C (simply replacing `P_k(i, j)` with `q_k(j)`—the probability of landing on page `j` regardless of `i`) and the same coverage/volume diagnostics (`has_transitions`, `log_n_transitions`).
- If **both B and C** beat A, add a quick **diagnostics-only** arm (`A + has_transitions + log_n_transitions`) to verify that the lift comes from the profiles rather than just transition volume.
- **Keep the comparison clean:** do not combine this test with recency/persistence features, weekly trends, or a new threshold. Leave Dataset 4's inherited `.last()` profile columns (`gender`, `userAgent`, `location`) untouched across all arms so the comparison stays strictly paired, and report that point-in-time caveat separately.

---

## 3. Where This Plugs Into the Dataset 4 Notebooks

Before touching any code, two structural facts about Dataset 4 shape the implementation:

1. **We cannot build transitions from `daily_train` or `dataset4_historical.parquet`.**  
   In `Dataset 4 - Construction.ipynb` (Cell 3), `daily()` aggregates `../baseline/train.parquet` into one row per `(userId, day)` and drops `itemInSession` and event order. Once events are collapsed by day, sequence order is gone. We must read the raw parquet log directly—only 6 columns are needed (`userId`, `sessionId`, `itemInSession`, `time`, `page`, `auth`).
2. **We must NOT fit the Markov profiles inside `Dataset 4 - Construction.ipynb`.**  
   The construction notebook runs over all users and cutoffs before any train/validation split. Fitting clusters there would leak held-out validation users (`va_u`) and future browsing patterns into training features.

**Clean two-stage split** (in a standalone companion notebook, e.g. `dataset4/Dataset 4 - Markov user types.ipynb`, leaving `Dataset 4 - Construction.ipynb` and `Dataset 4 - Modelling.ipynb` unchanged):

```text
Raw logs (../baseline/train.parquet)               dataset4_historical.parquet
   │  [Stage 1: deterministic counting,               │  + add_totals() (Modelling Cell 12)
   │   NO model fitting]                              │
   ▼                                                  │
Per-(userId, cutoff) transition counts N_uD(i, j)     │
   │                                                  │
   └──────────────────────┬───────────────────────────┘
                          ▼
        Inside EACH outer (seed, val_date) split (Modelling Cell 6):
          1. Fit K=3 encoder ONLY on training users (tr_u), pre-cutoff
          2. Transform trm and vam into soft memberships (no refitting)
          3. Append to Xtr / Xva -> fit logreg + lgbm + rf -> score top-45%
```

---

## 4. Step-by-Step Implementation Guide

### Step 0 — Run a lightweight log audit first (before writing EM code)

Read the 6 needed columns from `../baseline/train.parquet` (`userId`, `sessionId`, `itemInSession`, `time`, `page`, `auth` — all verified present in the raw parquet schema) and check five things before investing in training:

1. **Ordering key reliability:** Verify whether `(userId, sessionId, itemInSession)` uniquely and monotonically orders events within each session, and check how often `time` ties occur.
2. **Session integrity:** Check missing `sessionId` rates and whether any `sessionId` is shared across different `userId`s (always group by `(userId, sessionId)`, never `sessionId` alone).
3. **Coverage across cutoffs:** For `(userId, cutoff)` rows matching `dataset4_historical.parquet`, check what fraction has `>= 1`, `>= 5`, and `>= 20` valid transitions in `[D - 20 days, D)`—especially at early cutoffs like `2018-10-21` (which also tells us whether a single early-cutoff calibration window has enough support).
4. **Self-loop dominance:** Measure what share of all transitions is `NextSong → NextSong`. Keep repetitions in the main test (do not silently collapse runs), but report this share; if `NextSong → NextSong` dominates heavily, plan a separate sensitivity test (e.g., run-length collapsed sequences) rather than hiding it.
5. **Rare pages & time gaps:** Inspect transition frequencies across the 17 kept pages (to see whether ultra-rare pages need an `Other` bucket, fitted on calibration data only) and check the distribution of intra-session time gaps. If an optional gap cap is added to break stale sessions, choose it without consulting `y` and apply it identically to Arms B and C.

---

### Step 1 — Filter raw logs and freeze the page vocabulary (matching Construction Cell 3)

Mirror `daily()` in `Dataset 4 - Construction.ipynb` (Cell 3), with one deliberate safety rule for target separation:

- Load only `['userId', 'sessionId', 'itemInSession', 'time', 'page', 'auth']`.
- Apply the exact Dataset 4 authentication filter: `d = d[d['auth'].isin(['Logged In', 'Cancelled'])]`.
- Start from the 19 `PAGES` defined in Construction Cell 3, and **exclude `Cancel` and `Cancellation Confirmation`** from the Markov vocabulary for the first experiment, leaving **17 valid pages** (`V = 17`):
  `About`, `Add Friend`, `Add to Playlist`, `Downgrade`, `Error`, `Help`, `Home`, `Logout`, `NextSong`, `Roll Advert`, `Save Settings`, `Settings`, `Submit Downgrade`, `Submit Upgrade`, `Thumbs Down`, `Thumbs Up`, `Upgrade` (plus an optional `Other` bin if needed for unseen/rare pages).
- **Why exclude `Cancel` here?** This is a conservative choice to keep target-defining pages completely separate from the unsupervised profile block in v1 (not a claim that every pre-cutoff `Cancel` is leakage).
- **Critical rule — break, do not stitch:** Do **not** filter out excluded pages or missing `sessionId` rows *before* shifting to form adjacent pairs! If a session went `Settings → Cancel → Home`, deleting `Cancel` first would fabricate a fake `Settings → Home` transition. Instead, mark excluded/invalid rows with a boolean `valid_page` flag and only keep pairs where **both** row `t` and row `t + 1` are valid.

---

### Step 2 — Extract true intra-session transitions `(i → j)`

1. Sort by `['userId', 'sessionId', 'itemInSession', 'time']` (assuming Step 0 confirms `itemInSession` is trustworthy; if any session still has unresolved timestamp/sequence ties, break the chain across tied groups instead of breaking ties alphabetically by `page`).
2. Compute shifted columns (`next_userId`, `next_sessionId`, `next_page`, `next_time`, `next_valid`, and `next_itemInSession`).
3. Keep a row as a valid transition `(src = page, dst = next_page, src_time = time, dst_time = next_time)` **only when**:
   - `userId == next_userId` and `sessionId == next_sessionId` (never bridge across sessions or users),
   - `sessionId` is non-null,
   - both `valid_page` and `next_valid` are `True` (no excluded page bridged),
   - (if Step 0 shows `itemInSession` increments cleanly by 1 with no broken middle rows) `next_itemInSession == itemInSession + 1` or consecutive valid rows with no excluded row between them.
4. **Do not invent `START` or `END`/`Logout` states in v1:** We already know from `IDEAS_NOT_KEPT.md` that most sessions lack an explicit `Logout`, and adding an end state at cutoff `D` would fabricate artificial session endings caused by the window boundary rather than user behavior.

---

### Step 3 — Build per-`(userId, cutoff)` transition count matrices aligned to `dataset4_historical.parquet`

This step is purely deterministic counting—no clustering happens here, so the result can be cached locally once and reused across all splits.

1. Load `dataset4_historical.parquet` (from Construction Cell 9) and apply `add_totals()` (from Modelling Cell 12) to build the exact Arm A reference table `historical_f` (rows indexed by `userId`, column `cutoff` running daily from `2018-10-21` to `2018-11-10`, label `y`).
2. Map each of the `V` pages to an integer index `0 .. V-1`. With `V = 17`, a full transition table has only `17 × 17 = 289` cells—small enough to store as a single 2D NumPy matrix `N` of shape `(n_rows, V * V)` (or a `scipy.sparse.csr_matrix`) aligned row-for-row with `historical_f`.
3. For each cutoff `D` in `historical_f['cutoff'].drop_duplicates()`:
   - Select the eligible `ids = historical_f.index[historical_f['cutoff'].eq(D)]` (the exact same roster as Dataset 4).
   - Filter transitions to those **strictly inside the 20-day pre-cutoff window**:
     `src_time >= D - 20 * pd.Timedelta('1D')` **and** `dst_time < D`
     (requiring both endpoints in `[D - 20d, D)` ensures neither the origin nor the destination crosses the cutoff boundary).
   - Count occurrences of `(userId, src_id, dst_id)` to form `N_{u,D}(i, j)` for each user in `ids`.
4. Derive the Arm B counts and shared diagnostics directly from `N` so Arms B and C are guaranteed to use the **exact same events**:
   - **Arm B destination counts:** reshape `N` to `(n_rows, V, V)` and sum over origin `i` → `M_{u,D}(j) = sum_i N_{u,D}(i, j)` (shape `(n_rows, V)`).
   - **Shared diagnostics:** `n_transitions = N.sum(axis=1)`, `has_transitions = (n_transitions > 0).astype(int)`, `log_n_transitions = np.log1p(n_transitions)`.
5. **Sanity assertions:** Confirm `N.shape[0] == len(historical_f)`, row order matches `historical_f` identically, and `historical_f['y']` is untouched.

---

### Step 4 — Pass a synthetic boundary test before fitting on real data

Following the same practice as `Dataset 4 - Recency and persistence.ipynb`, write a small `markov_fixture_test()` on a hand-crafted 4-user synthetic log and run it before any real training. Verify all five edge cases:

1. **Strict cutoff exclusion:** Adding events at `time == D` or `time > D` produces zero change in `N_{u,D}`.
2. **Session boundary isolation:** Last event of session 1 and first event of session 2 for the same user produce **zero** cross-session transitions.
3. **Excluded-page break:** `Settings → Cancel → Home` produces **zero** transitions (specifically no fabricated `Settings → Home`).
4. **Tie handling:** Two events at the same `time` with `itemInSession = 0, 1` follow `itemInSession` order (not alphabetical `page` order).
5. **Zero-transition user:** A user with 0 events (or only 1 single event) stays in the table with `has_transitions = 0`, `log_n_transitions = 0.0`, and `NaN` membership probabilities after transform.

---

### Step 5 — Implement the `K = 3` mixture models (Arm C Markov & Arm B orderless)

Both models use the same ~40-line Expectation-Maximization (EM) loop in NumPy. Conditioned on a user's type `k`, this is a first-order chain—the type stays fixed across a user's window rather than switching at every click (unlike a Hidden Markov Model).

#### Arm C: Mixture of first-order Markov chains

Given calibration count matrices `N_cal` of shape `(n_cal, V, V)` (filtered to calibration users with `n_transitions > 0`), fixed `K = 3`, and pilot shrinkage `λ = 10`:

1. **Precompute the pooled transition prior `g_i(j)`** on `N_cal` alone:
   - `pooled(i, j) = sum_u N_cal(u, i, j) + 1.0` (one pseudocount per destination so no transition has zero probability).
   - Normalize each row: `g_i(j) = pooled(i, j) / sum_j pooled(i, j)`.
2. **Initialize** `π_k = 1 / K` and soft responsibilities `r_{u, k}` randomly (Dirichlet or random softmax with a fixed RNG seed), then run one initial M-step.
3. **Iterate E-step and M-step until convergence** (e.g., change in penalized log-likelihood `< 1e-5` or max 100 iterations):
   - **E-step (score every user against each profile in log-space):**
     ```text
     s_k(u) = log(π_k) + sum_{i,j} N_u(i, j) * log(P_k(i, j))
     r_k(u) = exp(s_k(u) - logsumexp_h(s_h(u)))
     ```
     *(In NumPy, `sum_{i,j} N_u(i,j) * log(P_k(i,j))` is a single fast matrix multiply: `N_flat @ log_P_flat.T`!)*
   - **M-step (update each profile's transition table with shrinkage toward the pooled row `g_i`):**
     ```text
     W_k(i, j) = sum_u r_k(u) * N_u(i, j)
     P_k(i, j) = (W_k(i, j) + λ * g_i(j)) / (sum_j W_k(i, j) + λ)
     π_k       = (sum_u r_k(u) + 1.0) / (n_cal + K)
     ```
     Here `λ = 10` acts like adding ten pooled pseudotransitions to every source-page row—it is a practical regularization choice (not a literature-derived optimum) that prevents rare pages like `Save Settings` from getting degenerate 0/1 probabilities.
4. **Multiple restarts:** Run 5–10 fixed random seeds and keep the restart with the highest **penalized unsupervised objective** (data log-likelihood plus the Dirichlet prior term from `λ * g_i`). Never choose `K` or restarts based on validation churn scores.
5. **Transform (scoring new snapshots without refitting):**
   - For any row `(u, D)` with `n_transitions > 0`, run the E-step once with frozen `(π_k, P_k)` to produce `markov_p0`, `markov_p1`, `markov_p2` (summing to 1).
   - For rows with `n_transitions == 0`, set `markov_p0`, `markov_p1`, `markov_p2` to `np.nan`.
   - **Pipeline compatibility check:** Dataset 4's `models()` (Modelling Cell 4) already applies `SimpleImputer(strategy='median', add_indicator=True)` + `StandardScaler()` for `logreg`, passes `NaN` natively to `lgbm`, and uses `SimpleImputer(strategy='median')` in `rf` (Modelling Cell 15). So `NaN` memberships plug straight into all three models without rewriting any pipeline. (A one-hot winning type is an optional later ablation.)

#### Arm B: Orderless mixture (zero-order comparator)

Use the **exact same EM loop**, replacing:
- `N_u(i, j)` (shape `V × V`) with `M_u(j) = sum_i N_u(i, j)` (shape `V`),
- `P_k(i, j)` with destination-only probabilities `q_k(j)` (shape `K × V`),
- `g_i(j)` with the pooled destination distribution `g(j) = (sum_u M_cal(u, j) + 1) / (sum_{u,j} M_cal(u, j) + V)`,
- with the same `K = 3`, `λ = 10`, restarts, and `NaN` handling → outputs `orderless_p0`, `orderless_p1`, `orderless_p2`.

---

### Step 6 — Hook into Dataset 4's validation loop (leak-free!)

Reuse the exact evaluation loop from `Dataset 4 - Modelling.ipynb` (Cell 6) plus Sections 4–5 (`add_totals` + `rf` + top-45% alert rule):

- **Splits:** `seed in (0, 1)`, 70/30 disjoint user split `tr_u, va_u = train_test_split(users, test_size=0.3, random_state=seed)`, and `val_dates = pd.to_datetime(['2018-11-03', '2018-11-06', '2018-11-10'])` (6 paired evaluations total).
- **Masks:**
  - `trm = historical_f.index.isin(tr_u) & (historical_f['cutoff'] + H <= vd)`
  - `vam = historical_f.index.isin(va_u) & (historical_f['cutoff'] == vd)`
- **How to choose the calibration rows for fitting the EM encoder (critical!):**
  - **Never** include validation users (`va_u`), test logs, or snapshots after `vd`.
  - **Use one window per eligible training user** during EM fitting (not all 21 overlapping daily snapshots per user, which would double-count the same clicks up to 20 times and overweight long-tenured users).
  - **Conservative point-in-time option (try first):** Fit one frozen encoder per user split `seed` using one 20-day window per eligible training user ending no later than that user's earliest training cutoff. First verify from Step 0 that this early anchor has enough active users and transitions. If coverage is too sparse there, switch explicitly to an **as-of-evaluation calibration per `(seed, vd)`**: take each eligible `tr_u` user's latest mature training cutoff (`cutoff <= vd - 10 days`), fit the encoder on those training-only pre-`vd` windows, and document the choice transparently.
  - Transform both `trm` and `vam` with the frozen encoder (no refitting!).
- **Per-split leakage assertions (print/assert every fold):**
  - `set(cal_users).issubset(set(tr_u))` and `set(tr_u).isdisjoint(set(va_u))`,
  - `max(cal_cutoffs) <= vd - H` (for mature training calibration) and every counted transition has `dst_time < cutoff`,
  - exact same `len(yt)`, `len(yv)`, and `yv` values across Arms A, B, and C.
- **Models & metrics:** On each `(seed, vd)` and each arm (A, B, C), fit `logreg`, `lgbm`, and `rf` (exact hyperparameters from Modelling Cells 4 and 15), compute the equal-weight 3-model average `prob = (p_logreg + p_lgbm + p_rf) / 3`, and record:
  - **Primary:** balanced accuracy at the top-45% alert rule (`prob >= np.quantile(prob, 0.55)`).
  - **Secondary:** ROC-AUC, balanced accuracy at the fixed `0.52` threshold, and **both class recalls** (churn recall & non-churn recall).
  - **Paired deltas** per evaluation: `C - A` and `C - B` (in percentage points).

---

### Step 7 — Inspect the learned profiles before trusting any metric

Even before looking at churn scores, inspect one training split's fitted Arm C profiles to verify they are meaningful and stable:

- **Component balance:** Print `π_k` and average membership share per type. Did all 3 types capture real user groups, or did one collapse to ~1% of users?
- **Distinctive transitions:** For each type `k`, print the top 5–8 transitions with the largest lift `P_k(i, j) - g_i(j)` (and ratio `P_k(i, j) / g_i(j)` for frequent source pages).
- **Relation to existing Dataset 4 signals:** Check how `markov_p0..p2` correlate with `life_paid_share`, `events_20d`, `ads_per_song_20d`, and `log_n_transitions` (sequence length sensitivity).
- **Fallback if clustering is noisy:** If EM profiles vary wildly across restarts or collapse onto mere sequence length, test a simpler comparator instead: append a small, predeclared block of smoothed transition rates (e.g., `P(Help | Roll Advert)`, `P(NextSong | Roll Advert)`, `P(Thumbs Down | NextSong)`) directly, without clustering.

---

### Step 8 — Decision gate & wiring into `dataset4_prediction.parquet` (only if it passes)

Lock the promotion bar **before** running the experiment (matching the bar we used for weekly trends):

1. **C vs. A (total gain):** At least **+0.50 percentage points** mean balanced accuracy under the top-45% rule (3-model blend), improvement on **at least 4 of 6** evaluations, and ROC-AUC drop **no worse than 0.10 pp**.
2. **C vs. B (proof that order matters):** C must clearly beat B. If only B improves over A (or C ≈ B), there is no evidence to justify Markov transition complexity.

Even a passing run is a **local development result**, not an independent test or a proven Kaggle gain.

**Only if Arm C clears both gates and we decide to produce a candidate submission:**
- Refit the Arm C encoder once on all historical training users (same one-window-per-user rule, `y` unused).
- Extract transitions from `../baseline/test.parquet` using the exact same filter (`auth.isin(['Logged In', 'Cancelled'])`), vocabulary, and `[2018-11-20 - 20 days, 2018-11-20)` window.
- **Transform `prediction` without refitting on test data.**
- Append the membership and diagnostic columns to `historical_f` and `prediction_f`, refit the Section 5 three-model blend (`logreg + lgbm + rf`), apply `np.quantile(blend_rf, 0.55)`, and preserve `.fillna(1)` for the one prediction user who only has logged-out events.

---

## 5. Note: What If We Want to Test the Supervised Variant Later?

If we learn from classmates that they actually trained **outcome-conditioned** Markov chains (e.g., fitting one transition matrix on churners `y = 1` and another on non-churners `y = 0` to score a log-likelihood ratio, as in Bertsimas et al., or replacing cluster probabilities with per-cluster churn rates), we must **not** fit that encoder once on `tr_u` and score `tr_u` in-sample—otherwise the downstream churn blend will overfit to an overly optimistic training-fold feature.

To test a supervised sequence score cleanly inside each outer `(seed, vd)` split:
- Run an **inner out-of-fold loop** over `tr_u` (e.g., 5-fold `GroupKFold` grouped by `userId`, enforcing `cutoff + H <= vd` on inner training folds) so every training snapshot's Markov risk score is predicted by a sequence model that never saw that user's churn label.
- Fit the supervised Markov model on all `tr_u` (mature cutoffs `<= vd - H`) only to score the outer validation users `va_u`.

---

## 6. Repo Hygiene Checklist

- Leave `dataset4/Dataset 4 - Construction.ipynb` and `dataset4/Dataset 4 - Modelling.ipynb` untouched during evaluation.
- Put the experiment in a standalone notebook (e.g., `dataset4/Dataset 4 - Markov user types.ipynb`) with `BUILD_TRANSITIONS = False` / `REFIT_MODELS = False` switches once results exist, mirroring `Dataset 4 - Recency and persistence.ipynb`.
- Cache only compact local transition count summaries outside Git (never commit raw parquet logs or large artifacts), and clear notebook cell outputs before opening a PR.

---

## Sources

- Cadez et al. (2003), [Model-Based Clustering and Visualization of Navigation Patterns on a Web Site](https://www.microsoft.com/en-us/research/publication/model-based-clustering-and-visualization-of-navigation-patterns-on-a-web-site/), especially [sections 2.1–2.3 of the paper](https://heckerman.com/david/chmpw03kdd.pdf).
- Bertsimas et al., [Dynamic Classification of Online Customers](https://www.mit.edu/~dbertsim/papers/Stochastic%20Networks/Dynamic%20Classification%20of%20Online%20Customers.pdf), section 2: outcome-conditioned models applied to purchase visits.
- Montgomery et al. (2004), [Modeling Online Browsing and Path Analysis Using Clickstream Data](https://pubsonline.informs.org/doi/10.1287/mksc.1040.0073): counterexample to treating first-order Markov chains as universally adequate.
- scikit-learn, [data leakage and preprocessing](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) and [stacked classification](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).
- [Dataset 4 README at the reviewed commit](https://raw.githubusercontent.com/mauricevdb/Python-for-Data-Science---Churn-Prediction-Challenge/e8d8e776a3cbae263e343c381b99b4e63609a8b1/dataset4/README.md), [prior review memo](Dataset%204%20-%20Review%20and%20follow-up%20memo.md), and [saved baseline evaluations](results.json).
