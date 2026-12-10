# Survival (2-day checkpoint) versions of v30 and v31, Memo 2 v2 Arm B: same 152 columns as v30/v31 (Dataset 4 +
# fatigue totals + 5 ad-proneness columns, legacy EB as in v30 so the only change is the framing), 5 x 2-day checkpoints,
# class_weight=None, one-hot bin_idx + bin_weekend_frac, trained with t_end = Nov 20 on cutoffs Oct 21 .. Nov 18
# (complete checkpoints only: 1,892,601 rows), scored on the Nov 20 prediction table with p10 = 1 - prod(1 - h_j).
# Run from this folder after build_daily.py (daily_train.parquet, users_train.parquet) and the Construction notebook.
# Writes ../submission_dataset4_trees_survB.csv (v37), ../submission_dataset4_blend3_survB.csv (v38),
# ../submission_dataset4_lgbm_survB.csv (v39) and the member predictions ../p_members_survB.parquet. v40 (public 0.71046)
# is the hybrid H of memo Section 4.1b: rank(survival LightGBM p10) + rank(binary balanced RF of v30), 45% flagged.
import sys, time, gc, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from pathlib import Path
import numpy as np, pandas as pd
from features import load as load_daily, build_life
from m_feats import load, prone, PRONE
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

t0 = time.time()
TEND = pd.Timestamp('2018-11-20'); BINS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
d, u = load_daily('train')
churn = d[d.p_Cancellation_Confirmation > 0].groupby('userId').last_time.min()
ext = build_life(d, u, churn, pd.date_range('2018-11-11', '2018-11-19', freq='1D'), [3, 7, 14, 20])   # 135,735 snapshots
tab = pd.concat([pd.read_parquet('../dataset4_historical.parquet'), ext])
test = pd.read_parquet('../dataset4_prediction.parquet')
for df in (tab, test):
    span = np.ceil(df.days_since_first_seen).clip(lower=1)
    df['cum_ads'] = df.life_p_Roll_Advert_per_day * span
    df['cum_thumbs_down'] = df.life_p_Thumbs_Down_per_day * span
    df['log_cum_ads'] = np.log1p(df.cum_ads)
dtr = load('../../baseline/train.parquet'); dte = load('../../baseline/test.parquet')
F = np.full((len(tab), len(PRONE)), np.nan)
for c, g in tab.groupby('cutoff', sort=False):
    F[(tab.cutoff == c).values] = prone(dtr, g.index, c, legacy_eb=True)[PRONE].values      # as v30
for j, c in enumerate(PRONE):
    tab[c] = F[:, j]
ft = prone(dte, test.index, '2018-11-20', legacy_eb=True)
for c in PRONE:
    test[c] = ft[c].values
del dtr, dte, d; gc.collect()

FEAT = [c for c in tab.columns if c not in ('y', 'cutoff')]
assert len(FEAT) == 152
NUM = [c for c in FEAT if c not in ('gender', 'device', 'browser')]
tab[NUM] = tab[NUM].astype(np.float32); test[NUM] = test[NUM].astype(np.float32)
tab['_t2c'] = ((tab.index.map(churn) - tab.cutoff.values) / pd.Timedelta('1D')).values.astype(float)


def wk(cut, a0, a1):
    cut = pd.to_datetime(np.asarray(cut))
    return np.mean([((cut + pd.Timedelta(days=k)).dayofweek >= 5).astype(float) for k in range(a0, a1)], axis=0)


parts, ys = [], []
for j, (a0, a1) in enumerate(BINS):
    ok = ((tab.cutoff + pd.Timedelta(days=a1)) <= TEND).values & (np.isnan(tab._t2c.values) | (tab._t2c.values >= a0))
    s = tab.loc[ok, FEAT].copy(); s['bin_idx'] = str(j); s['bin_weekend_frac'] = wk(tab.cutoff.values[ok], a0, a1).astype(np.float32)
    tt = tab._t2c.values[ok]; ys.append(((tt >= a0) & (tt < a1)).astype(int)); parts.append(s)
XE = pd.concat(parts); yE = np.concatenate(ys); del parts; gc.collect()
n_binary = int(((tab.cutoff + pd.Timedelta('10D')) <= TEND).sum()); del tab; gc.collect()
E = len(XE) / n_binary
assert len(XE) == 1_892_601, len(XE)
print('checkpoint rows', len(XE), 'positive rate %.4f' % yE.mean(), 'E %.2f' % E, flush=True)

C4 = ['gender', 'device', 'browser', 'bin_idx']; num = [c for c in XE.columns if c not in C4]
gb = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C4), remainder='passthrough'),
                   LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.7, reg_lambda=5, class_weight=None, random_state=42, verbosity=-1, n_jobs=2))
rf = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C4), remainder=SimpleImputer(strategy='median')),
                   RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features=0.3, max_samples=1.0 / E,
                                          class_weight=None, n_jobs=2, random_state=42))
lr = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C4),
                   (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num)),
                   LogisticRegression(class_weight=None, max_iter=3000, C=0.1))


def p10(model, X):
    surv = np.ones(len(X))
    for j, (a0, a1) in enumerate(BINS):
        Z = X[FEAT].copy(); Z['bin_idx'] = str(j)
        Z['bin_weekend_frac'] = np.float32(wk(np.repeat(TEND.to_datetime64(), len(X)), a0, a1))
        surv *= 1 - model.predict_proba(Z)[:, 1]
    return 1 - surv


P = pd.DataFrame(index=test.index.astype(str))
P['gb'] = p10(gb.fit(XE, yE), test); print('LightGBM', f'{time.time() - t0:.0f}s', flush=True)
P['rf'] = p10(rf.fit(XE, yE), test); print('RF', f'{time.time() - t0:.0f}s', flush=True)
P['lr'] = p10(lr.fit(XE, yE), test); print('LR', f'{time.time() - t0:.0f}s', flush=True)


def write_sub(scores, out_path, share=0.45):
    sub = pd.read_csv('../../baseline/example_submission.csv')[['id']]
    flag = (scores >= scores.quantile(1.0 - share)).astype(int)
    sub['target'] = sub['id'].astype(str).map(flag).fillna(1).astype(int)       # the one user with no logged-in events
    sub.to_csv(out_path, index=False)
    return sub


s1 = write_sub((P.gb + P.rf) / 2, Path('../submission_dataset4_trees_survB.csv'))
s2 = write_sub((P.lr + P.gb + P.rf) / 3, Path('../submission_dataset4_blend3_survB.csv'))
write_sub(P.gb, Path('../submission_dataset4_lgbm_survB.csv'))
P.to_parquet('../p_members_survB.parquet')
print('Done: mean p10 LightGBM %.4f RF %.4f LR %.4f; flagged shares %.4f / %.4f' % (P.gb.mean(), P.rf.mean(), P.lr.mean(), s1.target.mean(), s2.target.mean()))
