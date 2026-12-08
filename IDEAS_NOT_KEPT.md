# Ideas not kept (mini post-mortems)

Every idea we tried or considered and did not keep, with the reason. Validation = users split 70/30 (2 seeds), validation dates Nov 3, 6, 10, balanced accuracy (BA) of the logistic regression + LightGBM blend unless stated. Public = Kaggle public leaderboard (about 51% of test users). Its noise is about +-0.013 (one standard deviation), not the +-0.03 we first wrote: the prediction set holds far more churners than we assumed (see `dataset4/Dataset 4 - Validation and test-set audit.ipynb`).

## Part A. Maurice's ideas (Dataset 3 memo). Maurice: please confirm or correct the "why" column.

| Idea | What it is | Our reading of why it was not kept | Maurice's comment |
|---|---|---|---|
| Poisson ad adjustment | Model the expected number of ads from listening time and level (Poisson GLM with log-hours offset, as in EDA.ipynb), use actual minus expected as a feature | Ads are almost a fixed rate per song for free users (8.96 per 100 songs) and near zero for paid (0.13), so actual minus expected is mostly noise once level is in the model | |
| Daily activity shape or density | When in the day a user listens (night vs day, bursty vs spread) | Time of day follows one global night-time slowdown for everyone in this data, so it does not separate users | |
| Logout-based duration | Session length measured from Logout events | Most sessions end without a Logout event, so the duration would be missing or biased for most sessions | |
| Nominal track lengths instead of observed spans | Replace observed platform time with track durations | Slightly higher (0.66933 vs 0.66926) but no clear gain, so Dataset 2 spans were kept | (from Maurice's own conclusion) |

## Part B. Our ideas not kept

| Idea | Rationale | Result | Why not kept |
|---|---|---|---|
| Decision share 30% / 60% instead of 45% | probe how many users to flag | public 0.670 / 0.656 vs 0.675 | 45% is best |
| 20-day labels instead of 10 | more positives to learn from | public 0.666 vs 0.675 | horizon must match the 10-day target |
| 21 user-story features (plan change recency, Downgrade-page rate per session, binge, silence gaps, 7d vs lifetime frustration rates, level interactions) | stories of churners | BA 0.682 vs 0.685 | patterns real but already captured by window and lifetime counts |
| Lottery score (simulator cancel probabilities x click rates) | eventsim mechanics | AUC 0.73 alone; BA 0.683 in model; public 0.644 alone, 0.675 blended | kept as internal baseline, not as feature |
| Adversarial reweighting to match test users | test users 2x more active | public 0.675 (same) | no change |
| Artist diversity | taste breadth | BA 0.682 | no signal |
| Operating system | income proxy | BA 0.686 (noise) | no signal |
| State; census region | geography | BA 0.683; churn 21-23% in every region | no signal |
| Status codes | web error signal | fully determined by page | redundant |
| Payment anniversary | cancel before next payment | cancel rate flat 20-27 per 1000 paid days, days 0-29 | no billing cycle in simulator |
| Squared Help visits | weigh repeated help more | AUC identical (0.652) | monotone transform, no effect on ranking |
| Optuna-tuned LightGBM | stronger model | BA 0.690 vs 0.685; public 0.662 | small gain, less explainable; tested, see final choice |
| More training snapshots (from Oct 8) + tuned LightGBM | more examples | BA 0.692 vs 0.685; public 0.666 | gain smaller than 5-fold spread (+-0.018) |
| Lean model (drop 20 no-signal columns) | simplicity | BA 0.689; public 0.667 | candidate for final explainable model |
| Downgrade then re-upgrade flag | hesitation resolved = loyal | churn 26.8% vs 24.1% other plan changers | opposite of hypothesis |
| Account age over 50 days | tenure threshold | account age AUC 0.505 in snapshots | no signal (raw "age at end" is biased: churners stop ageing) |

## Part C. Ideas tested after the joint review (Dec 7)

Validation = 15% of users reserved, 5 folds by user on the other 85%, validation dates Nov 3, 6, 10. Reference = logistic regression + LightGBM with the fatigue totals: BA 0.6764 with 45% flagged, AUC 0.7439. Rule for keeping a change: at least +0.50 pp. Scripts in `dataset4/memo_tests/` unless a notebook is named.

| Idea | Rationale | Result | Why not kept |
|---|---|---|---|
| Recency and persistence of ads and thumbs down (Maurice, `Dataset 4 - Recency and persistence.ipynb`) | a recent bad moment should weigh more | +0.17 pp on Maurice's split, +0.07 pp on 5 folds (3 of 5) | below the rule on both setups |
| Same for Downgrade and Settings, with their totals | extend it to the other two gateway pages | +0.08 pp | noise |
| Current plan and days since the last plan change | plan changes double the risk in the raw data | -0.10 pp | already carried by the paid share columns |
| Markov user types (memo 1) | navigation style as a hidden type | -0.07 pp (1 of 5); types cancel at 2.2%, 5.6%, 9.7% | real pattern, but ads and plan already carry it |
| Transition rates out of the four gateway pages | direct version of the same idea | -0.21 pp (1 of 5) | noise |
| 2-day checkpoints (memo 2), same training cutoffs | finer label, weekend effect | -0.05 pp (1 of 5) | no gain |
| 2-day checkpoints with cutoffs up to 2 days before validation | train on 8 more recent days | +0.06 pp, AUC +0.35 pp (3 of 5) | below the rule |
| All extra features together (15 columns + user types) | small gains might add up | -0.39 pp, AUC -0.36 pp (1 of 5) | they do not add up, they add noise |
| Train only on users who stay active (next 3, 5, 10 days) | make training users look like prediction users | AUC on active users 0.690 to 0.704, against 0.691 to 0.703 | no gain |
| Logistic regression standardised within each date (audit notebook) | its scores drift upward with the calendar | 5-fold equal; public 0.66151 alone (0.65972 before), 0.68843 in the blend (0.68666 before) | drift removed, no clear gain |
| Gender interactions; errors by device or browser | hidden segments | errors: 1 per 1,000 clicks everywhere (p = 0.58); interactions p = 0.35 to 0.67 | no signal |

What we did keep from this round: the prediction set is not like the historical users (at least 24% churners against 4.9%), the share to flag is 45% and not the 30% to 40% that cross-validation prefers, and on the prediction set the two tree models beat any blend with the logistic regression (public 0.69247 against 0.68666). Details in the audit notebook.
