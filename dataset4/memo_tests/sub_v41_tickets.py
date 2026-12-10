# v41/v42 (Dec 10 public probes, not kept): the v30/v31 pipeline of sub_v30.py --mode legacy_v30 (REF + legacy ad proneness,
# balanced LightGBM + RF [+ LR], 45% flagged) plus the 5 cancel-ticket columns of q35_tickets.py (fixed EB; priors fit on
# training users only: per cutoff for training rows, at Nov 20 for the test snapshot). Public: v41 0.70508 (v30 0.71004),
# v42 0.70147 (v31 0.70552). Run from this folder after build_daily.py (train and test) and qa_weekend_habit.py (ev.parquet).
# On Dec 10 the LightGBM on the 152 v30 columns reproduced the v30 member exactly (max |diff| 0).
# Writes ../submission_dataset4_trees_tickets.csv (v41) and ../submission_dataset4_blend3_tickets.csv (v42).
import os, sys, time, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # daily_train/test.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py)
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, pyarrow.parquet as pq
from m_feats import load, prone, PRONE, fit_eb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
t0 = time.time()
tab = pd.read_parquet(HERE.parent / 'dataset4_historical.parquet'); test = pd.read_parquet(HERE.parent / 'dataset4_prediction.parquet')
def tot(df):
    span = np.ceil(df.days_since_first_seen).clip(lower=1)
    df['cum_ads'] = df.life_p_Roll_Advert_per_day * span; df['cum_thumbs_down'] = df.life_p_Thumbs_Down_per_day * span
    df['log_cum_ads'] = np.log1p(df.cum_ads); return df
tab = tot(tab); test = tot(test)
dtr = load(str(HERE.parent.parent / 'baseline' / 'train.parquet')); dte = load(str(HERE.parent.parent / 'baseline' / 'test.parquet'))
F = np.full((len(tab), len(PRONE)), np.nan)
for c, g in tab.groupby('cutoff', sort=False):
    m = (tab.cutoff == c).values; F[m] = prone(dtr, g.index, c, legacy_eb=True)[PRONE].values
for j, c in enumerate(PRONE): tab[c] = F[:, j]
ft = prone(dte, test.index, '2018-11-20', legacy_eb=True)
for c in PRONE: test[c] = ft[c].values
del dtr, dte
print('prone done', f'{time.time()-t0:.0f}s', flush=True)
# cancel-ticket columns
ev = pq.read_table(EXP / 'ev.parquet', columns=['time', 'page', 'nxt', 'level'], read_dictionary=['page', 'nxt', 'level']).to_pandas()
ev = ev[ev.time < pd.Timestamp('2018-10-21')]; Q = {}
for lv in ('free', 'paid'):
    x = ev[ev.level == lv]
    for pg in ('Roll Advert', 'Downgrade', 'Settings', 'Thumbs Down'):
        y = x[x.page == pg]; Q[(lv, pg)] = float((y.nxt == 'Cancel').mean()) if len(y) else 0.0
del ev
dtrain = pd.read_parquet(EXP / 'daily_train.parquet'); dtest = pd.read_parquet(EXP / 'daily_test.parquet')
for dd in (dtrain, dtest):
    dd['userId'] = dd.userId.astype(str); dd['paid_day'] = dd.paid_events >= 0.5 * dd.events
def counts(d, T, ids):
    L = d[d.day < T]
    g = L.groupby('userId').agg(songs=('p_NextSong', 'sum'), events=('events', 'sum'), paid_ev=('paid_events', 'sum'),
                                td=('p_Thumbs_Down', 'sum'), tu=('p_Thumbs_Up', 'sum'), dg=('p_Downgrade', 'sum'), st=('p_Settings', 'sum'))
    for lv, nm in ((False, 'free'), (True, 'paid')):
        s = L[L.paid_day == lv].groupby('userId')[['p_NextSong', 'p_Roll_Advert']].sum()
        g[f'songs_{nm}'] = s.p_NextSong; g[f'ads_{nm}'] = s.p_Roll_Advert
    g = g.reindex(ids).fillna(0)
    last = L.sort_values('day').groupby('userId').paid_day.last().reindex(ids).fillna(False).astype(bool).values
    W7 = L[L.day >= T - pd.Timedelta('7D')].groupby('userId')[['p_NextSong', 'events']].sum().reindex(ids).fillna(0) / 7
    return g, last, W7.p_NextSong.values, W7.events.values
PAIRS = {'td': ('td', 'songs'), 'tu': ('tu', 'songs'), 'dg': ('dg', 'paid_ev'), 'st': ('st', 'events'), 'af': ('ads_free', 'songs_free'), 'ap': ('ads_paid', 'songs_paid')}
def tfeats(g, last, sp7, ep7, params):
    r = {k: (g[x].values + params[k][1]) / (g[n].values + params[k][2]) for k, (x, n) in PAIRS.items()}
    tp = sp7 * (r['ap'] * Q[('paid', 'Roll Advert')] + r['td'] * Q[('paid', 'Thumbs Down')]) + ep7 * (r['dg'] * Q[('paid', 'Downgrade')] + r['st'] * Q[('paid', 'Settings')])
    tf = sp7 * (r['af'] * Q[('free', 'Roll Advert')] + r['td'] * Q[('free', 'Thumbs Down')]) + ep7 * r['st'] * Q[('free', 'Settings')]
    return np.c_[r['td'] * 100, r['tu'] * 100, r['dg'] * 100, r['st'] * 100, 10 * np.where(last, tp, tf)]
TCOLS = ['T_eb_thumbs_down', 'T_eb_thumbs_up', 'T_eb_downgrade_paid', 'T_eb_settings', 'T_exp_tickets_next10d']
FT = np.full((len(tab), 5), np.nan)
for c, gidx in tab.groupby('cutoff', sort=False).indices.items():
    idl = list(tab.index[gidx].astype(str)); g, last, sp7, ep7 = counts(dtrain, c, idl)
    params = {k: fit_eb(g[x].values.astype(float), g[n].values.astype(float)) for k, (x, n) in PAIRS.items()}
    FT[gidx] = tfeats(g, last, sp7, ep7, params)
for j, c in enumerate(TCOLS): tab[c] = FT[:, j]
T20 = pd.Timestamp('2018-11-20')
tr_ids = sorted(dtrain.userId.unique()); g_tr, _, _, _ = counts(dtrain, T20, tr_ids)
params20 = {k: fit_eb(g_tr[x].values.astype(float), g_tr[n].values.astype(float)) for k, (x, n) in PAIRS.items()}   # train users only
g, last, sp7, ep7 = counts(dtest, T20, list(test.index.astype(str)))
fte = tfeats(g, last, sp7, ep7, params20)
for j, c in enumerate(TCOLS): test[c] = fte[:, j]
print('tickets done', f'{time.time()-t0:.0f}s', test[TCOLS].describe().T[['mean', 'std']].round(4).to_dict(), flush=True)
BASE = [c for c in tab.columns if c not in ('y', 'cutoff') and c not in TCOLS]       # the 152 v30 columns
C3 = ['gender', 'device', 'browser']
def gb(): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C3), remainder='passthrough'),
                              LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                             colsample_bytree=0.7, reg_lambda=5, subsample_freq=1, class_weight='balanced', random_state=42, verbosity=-1, n_jobs=2))
def rf(): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C3), remainder=SimpleImputer(strategy='median')),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features=0.3, class_weight='balanced_subsample', n_jobs=2, random_state=42))
def lr(cols): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), C3),
                                   (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), [c for c in cols if c not in C3])),
                                   LogisticRegression(class_weight='balanced', max_iter=3000, C=0.1))
assert len(BASE) == 152, len(BASE)
FEAT = BASE + TCOLS
P = pd.DataFrame(index=test.index.astype(str))
P['gb'] = gb().fit(tab[FEAT], tab.y).predict_proba(test[FEAT])[:, 1]; print('gb', f'{time.time()-t0:.0f}s', flush=True)
P['rf'] = rf().fit(tab[FEAT], tab.y).predict_proba(test[FEAT])[:, 1]; print('rf', f'{time.time()-t0:.0f}s', flush=True)
P['lr'] = lr(FEAT).fit(tab[FEAT], tab.y).predict_proba(test[FEAT])[:, 1]; print('lr', f'{time.time()-t0:.0f}s', flush=True)
P.to_parquet(HERE.parent / 'p_members_tickets.parquet')
def write_sub(scores, out_path, share=0.45):
    sub = pd.read_csv(HERE.parent.parent / 'baseline' / 'example_submission.csv')[['id']]
    flag = (scores >= scores.quantile(1.0 - share)).astype(int)
    sub['target'] = sub['id'].astype(str).map(flag).fillna(1).astype(int)       # the one user with no logged-in events
    sub.to_csv(out_path, index=False)
    return sub
s1 = write_sub((P.gb + P.rf) / 2, HERE.parent / 'submission_dataset4_trees_tickets.csv')
s2 = write_sub((P.lr + P.gb + P.rf) / 3, HERE.parent / 'submission_dataset4_blend3_tickets.csv')
print('done', f'{time.time()-t0:.0f}s', 'flagged shares %.4f / %.4f' % (s1.target.mean(), s2.target.mean()))
