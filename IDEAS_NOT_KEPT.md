# Ideas not kept (mini post-mortems)

Every idea we tried or considered and did not keep, with the reason. Validation = users split 70/30 (2 seeds), validation dates Nov 3, 6, 10, balanced accuracy (BA) of the logistic regression + LightGBM blend unless stated. Public = Kaggle public leaderboard (about 51% of test users, noise about +-0.03).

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
