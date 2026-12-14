# q35 (Masson, Dec 10): "cancel ticket" proneness. The pages that lead straight to Cancel are paid ads (2.1% of the time),
# paid Downgrade visits (1.4%), Settings (0.7-0.8%), Thumbs Down (0.2-0.5%) and free ads (0.36%), measured on events before
# Oct 21 (no overlap with any label window). Per-user rates of thumbs down, thumbs up and paid Downgrade visits are persistent
# (odd vs even days r 0.52, 0.66, 0.26), so we shrink each user's lifetime rate (empirical Bayes, fixed H1 formula, prior per
# cutoff on dev users, no labels) and forecast the expected cancel tickets of the next 10 days.
# Protocol = Stage 0/1 (q33/q34): REF + fixed-EB PRONE (151 columns), 5 folds x 3 dates + 15% holdout, LR and LightGBM,
# real columns vs 2 shuffled placebos (within cutoff). Usage: python q35_tickets.py   (NJ=2 parallel jobs, about 50 min)
# Needs, in this folder (or EXP_DIR): daily_train.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py),
# q33_prone_fixed_dev.parquet (q33_stage0.py) and, for the genre family G only, genre_daily.parquet (genre_ads.py).
import sys, os, time, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))
OUT = Path(os.environ.get('OUT_DIR', HERE))
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import run
from common_cv import REF, FOLDS, VDS, dev, H, users, C3
from m_feats import fit_eb, PRONE
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from lightgbm import LGBMClassifier
from joblib import Parallel, delayed
from scipy import stats
t0 = time.time()
# 1. P(next page = Cancel | page, plan) on events before the first cutoff
ev = pq.read_table(EXP / 'ev.parquet', columns=['time', 'page', 'nxt', 'level'], read_dictionary=['page', 'nxt', 'level']).to_pandas()
ev = ev[ev.time < pd.Timestamp('2018-10-21')]
Q = {}
for lv in ('free', 'paid'):
    x = ev[ev.level == lv]
    for pg in ('Roll Advert', 'Downgrade', 'Settings', 'Thumbs Down'):
        y = x[x.page == pg]; Q[(lv, pg)] = float((y.nxt == 'Cancel').mean()) if len(y) else 0.0
del ev
print('P(cancel next | page, plan), events before Oct 21:', {k: round(v * 100, 3) for k, v in Q.items()}, flush=True)
# 2. per-cutoff features from the daily table
d = pd.read_parquet(EXP / 'daily_train.parquet')
d['userId'] = d.userId.astype(str); d['paid_day'] = d.paid_events >= 0.5 * d.events
full = pd.read_parquet(EXP / 'tab_full.parquet' if (EXP / 'tab_full.parquet').exists() else HERE.parent / 'dataset4_historical.parquet')
span = np.ceil(full.days_since_first_seen).clip(lower=1)
full['cum_ads'] = full.life_p_Roll_Advert_per_day * span
full['cum_thumbs_down'] = full.life_p_Thumbs_Down_per_day * span
full['log_cum_ads'] = np.log1p(full.cum_ads)
P = pd.read_parquet(EXP / 'q33_prone_fixed_dev.parquet')
key = pd.MultiIndex.from_arrays([full.index.astype(str), full.cutoff])
P = P.set_index(pd.MultiIndex.from_arrays([P.index.astype(str), P.cutoff]))[PRONE].reindex(key)
assert P.notna().all().all()
for c in PRONE:
    full[c] = P[c].values
FEAT = [c for c in REF if c in full.columns] + PRONE
assert len(FEAT) == 151
devset = set(map(str, dev))
TCOLS = ['T_eb_thumbs_down', 'T_eb_thumbs_up', 'T_eb_downgrade_paid', 'T_eb_settings', 'T_exp_tickets_next10d']
def ticket_feats(T, ids):
    L = d[d.day < T]
    g = L.groupby('userId').agg(songs=('p_NextSong', 'sum'), events=('events', 'sum'), paid_ev=('paid_events', 'sum'),
                                td=('p_Thumbs_Down', 'sum'), tu=('p_Thumbs_Up', 'sum'), dg=('p_Downgrade', 'sum'), st=('p_Settings', 'sum'))
    for lv, nm in ((False, 'free'), (True, 'paid')):
        s = L[L.paid_day == lv].groupby('userId')[['p_NextSong', 'p_Roll_Advert']].sum()
        g[f'songs_{nm}'] = s.p_NextSong; g[f'ads_{nm}'] = s.p_Roll_Advert
    g = g.reindex(ids).fillna(0)
    m = np.array([i in devset for i in ids])
    def ebr(x, n):
        x = g[x].values.astype(float); n = g[n].values.astype(float)
        mu, a, b = fit_eb(x[m], n[m]); return (x + a) / (n + b)
    r = {'td': ebr('td', 'songs'), 'tu': ebr('tu', 'songs'), 'dg': ebr('dg', 'paid_ev'), 'st': ebr('st', 'events'),
         'af': ebr('ads_free', 'songs_free'), 'ap': ebr('ads_paid', 'songs_paid')}
    last = L.sort_values('day').groupby('userId').paid_day.last().reindex(ids).fillna(False).astype(bool).values
    W7 = L[L.day >= T - pd.Timedelta('7D')].groupby('userId')[['p_NextSong', 'events']].sum().reindex(ids).fillna(0) / 7
    sp7, ep7 = W7.p_NextSong.values, W7.events.values
    tick_paid = sp7 * (r['ap'] * Q[('paid', 'Roll Advert')] + r['td'] * Q[('paid', 'Thumbs Down')]) + ep7 * (r['dg'] * Q[('paid', 'Downgrade')] + r['st'] * Q[('paid', 'Settings')])
    tick_free = sp7 * (r['af'] * Q[('free', 'Roll Advert')] + r['td'] * Q[('free', 'Thumbs Down')]) + ep7 * r['st'] * Q[('free', 'Settings')]
    return pd.DataFrame({'T_eb_thumbs_down': r['td'] * 100, 'T_eb_thumbs_up': r['tu'] * 100, 'T_eb_downgrade_paid': r['dg'] * 100,
                         'T_eb_settings': r['st'] * 100, 'T_exp_tickets_next10d': 10 * np.where(last, tick_paid, tick_free)}, index=ids)
parts = []
for T, g in full.groupby('cutoff'):
    f = ticket_feats(T, list(g.index.astype(str))); f['cutoff'] = T; parts.append(f)
F = pd.concat(parts); F = F.set_index(pd.MultiIndex.from_arrays([F.index, F.cutoff]))[TCOLS].reindex(key)
assert F.notna().all().all()
for c in TCOLS:
    full[c] = F[c].values
# genre shares (Masson: fill genres and test them as features): lifetime share of plays by genre among plays with a known genre
GCOLS = []
if (EXP / 'genre_daily.parquet').exists():      # built by genre_ads.py from the local Wikidata genre files (genres/)
    gd = pd.read_parquet(EXP / 'genre_daily.parquet'); GK = ['R', 'P', 'E', 'H', 'C']
    GCOLS = ['G_share_rock', 'G_share_pop', 'G_share_electronic', 'G_share_hiphop', 'G_share_country']
    gparts = []
    for T, g in full.groupby('cutoff'):
        ids = list(g.index.astype(str)); c = gd[gd.day < T].groupby('userId')[GK + ['O']].sum().reindex(ids).fillna(0)
        known = c.sum(1).replace(0, np.nan); f = c[GK].div(known, axis=0); f.columns = GCOLS; f['cutoff'] = T; gparts.append(f)
    G = pd.concat(gparts); G = G.set_index(pd.MultiIndex.from_arrays([G.index, G.cutoff]))[GCOLS].reindex(key)
    for c in GCOLS:
        full[c] = G[c].fillna(G[c].mean()).values
else:
    print('genre_daily.parquet not found: the genre family G is skipped', flush=True)
full[TCOLS + GCOLS + ['cutoff']].to_parquet(OUT / 'q35_ticket_feats.parquet')
print('features built', f'{time.time() - t0:.0f}s', flush=True)
print(full[TCOLS + GCOLS].describe().T[['mean', 'std', 'min', 'max']].round(4).to_string(), flush=True)
# univariate check at Nov 10 (label Nov 10-20): AUC of each column
nv = full[full.cutoff == pd.Timestamp('2018-11-10')]
print('univariate AUC at Nov 10:', {c: round(roc_auc_score(nv.y, nv[c]), 4) for c in TCOLS + GCOLS}, flush=True)
# 3. placebo test
def lr(cat, X):
    num = [c for c in X.columns if c not in cat]
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat),
                         (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num)),
                         LogisticRegression(class_weight='balanced', max_iter=3000, C=0.1))
def gb(cat):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat), remainder='passthrough'),
                         LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                        colsample_bytree=0.7, reg_lambda=5, subsample_freq=1, class_weight='balanced', random_state=42,
                                        verbosity=-1, n_jobs=1))
FAM = {'T': TCOLS, 'tick': ['T_exp_tickets_next10d'], **({'G': GCOLS} if GCOLS else {})}
ARMS = ['base'] + [f'{f}{x}' for f in FAM for x in ('', '|p0', '|p1')]
res_u = np.array([x for x in users if x not in set(dev)])
def perm(df, cols, seed):
    r = np.random.default_rng(seed); out = df[cols].copy()
    for t, ix in df.groupby('cutoff').indices.items():
        out.iloc[ix] = df[cols].values[ix][r.permutation(len(ix))]
    return out
def task(k, arm):
    rows = []
    tr_u, va_u = (dev, res_u) if k == 'res' else (dev[FOLDS[k][0]], dev[FOLDS[k][1]])
    for vd in VDS:
        tr = full[full.index.isin(tr_u) & (full.cutoff + H <= vd)]; va = full[full.index.isin(va_u) & (full.cutoff == vd)]
        Xtr, Xva = tr[FEAT].copy(), va[FEAT].copy()
        if arm != 'base':
            cols = FAM[arm.split('|')[0]]
            if '|p' in arm:
                s = int(arm[-1]); Xtr = pd.concat([Xtr, perm(tr, cols, 70 + s)], axis=1); Xva = pd.concat([Xva, perm(va, cols, 90 + s)], axis=1)
            else:
                Xtr = pd.concat([Xtr, tr[cols]], axis=1); Xva = pd.concat([Xva, va[cols]], axis=1)
        pl = lr(C3, Xtr).fit(Xtr, tr.y).predict_proba(Xva)[:, 1]; pg = gb(C3).fit(Xtr, tr.y).predict_proba(Xva)[:, 1]
        y = va.y.values
        for kind, p in (('blend', (pl + pg) / 2), ('lgbm', pg), ('lr', pl)):
            rows.append({'fold': str(k), 'arm': arm, 'vd': vd, 'kind': kind, 'auc': roc_auc_score(y, p),
                         'ba45': balanced_accuracy_score(y, p >= np.quantile(p, 0.55))})
    return rows
out = Parallel(n_jobs=int(os.environ.get('NJ', '2')))(delayed(task)(k, a) for k in list(range(5)) + ['res'] for a in ARMS)
R = pd.DataFrame([r for rs in out for r in rs]); R.to_parquet(OUT / 'q35_cells.parquet')
print('test done', f'{time.time() - t0:.0f}s', flush=True)
for kind in ('blend', 'lgbm', 'lr'):
    S = R[R.kind == kind].groupby(['fold', 'arm'])[['ba45', 'auc']].mean().unstack('arm')
    for f in FAM:
        line = []
        for m in ('auc', 'ba45'):
            cv = S[m].drop('res'); dp = (cv[f] - (cv[f + '|p0'] + cv[f + '|p1']) / 2) * 100; db = (cv[f] - cv['base']) * 100
            t = stats.ttest_1samp(dp, 0); p1 = t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2
            rr = S[m].loc['res']
            line.append('%s vs base %+.2f, vs placebo %+.2f (%d/5, p %.3f), holdout vs placebo %+.2f' % (
                m, db.mean(), dp.mean(), (dp > 0).sum(), p1, (rr[f] - (rr[f + '|p0'] + rr[f + '|p1']) / 2) * 100))
        print(kind, f, ' | '.join(line), flush=True)
