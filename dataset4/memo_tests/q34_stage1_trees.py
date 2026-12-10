# Memo 2 v2, Stage 1 (trees subset): the two submitted blends under the binary and the checkpoint framing.
# Arms: A (binary, balanced weights, as v30/v31), A0_wk (binary, unweighted, + weekend count), B (5 x 2-day checkpoints,
# unweighted, cutoffs <= vd - 2, complete checkpoints only, one-hot bin_idx + bin_weekend_frac).
# Models: LR, LightGBM, RF (RF on checkpoint rows: class_weight=None, max_samples = 1/E so each tree sees as many rows as
# the binary RF). Per-row predictions are saved so the trees blend (LightGBM + RF) and the three-model blend can be scored.
# Usage: python q34_stage1_trees.py <fold 0..4 | holdout>   then   python q34_stage1_trees.py report
# Dec 10 run: fold 0 with the checkpoint RF (Nov 3 and Nov 6 only, Nov 10 killed for memory), then LIGHT=1 for all splits.
import sys, os, time, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # folder with run.py, common_cv.py and the daily tables (this folder)
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(HERE))
OUT = Path(os.environ.get('OUT_DIR', HERE))

if len(sys.argv) > 1 and sys.argv[1] == 'report':
    import numpy as np, pandas as pd
    from scipy import stats
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    R = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob('q34_pred_*.parquet'))])
    R['trees'] = (R.p_gb + R.p_rf) / 2; R['three'] = (R.p_lr + R.p_gb + R.p_rf) / 3
    R['trees_rank'] = R.groupby(['split', 'vd', 'arm']).p_gb.rank(pct=True) / 2 + R.groupby(['split', 'vd', 'arm']).p_rf.rank(pct=True) / 2
    # Hybrid arm H (exploratory, defined after the first fold showed the checkpoint RF lagging): checkpoint LR and LightGBM
    # from B with the binary balanced RF from A, rank-averaged because the two scales differ.
    a = R[R.arm == 'A'].set_index(['split', 'vd', 'userId']); b = R[R.arm == 'B'].set_index(['split', 'vd', 'userId']).reindex(a.index)
    h = b[['y', 'p_lr', 'p_gb']].copy(); h['p_rf'] = a.p_rf; h['arm'] = 'H'
    g = h.groupby(level=['split', 'vd'])
    h['trees'] = g.p_gb.rank(pct=True) / 2 + g.p_rf.rank(pct=True) / 2
    h['three'] = (g.p_lr.rank(pct=True) + g.p_gb.rank(pct=True) + g.p_rf.rank(pct=True)) / 3
    h['trees_rank'] = h['trees']
    R = pd.concat([R, h.reset_index()], ignore_index=True)
    rows = []
    for (s, vd, arm), g in R.groupby(['split', 'vd', 'arm']):
        for m in ('p_lr', 'p_gb', 'p_rf', 'trees', 'three', 'trees_rank'):
            p = g[m].values; y = g.y.values
            if np.isnan(p).any():
                continue   # light mode: the checkpoint RF was not fitted
            rows.append({'split': s, 'vd': vd, 'arm': arm, 'model': m, 'auc': roc_auc_score(y, p),
                         'ba45': balanced_accuracy_score(y, p >= np.quantile(p, 0.55)),
                         'ba40': balanced_accuracy_score(y, p >= np.quantile(p, 0.60))})
    S = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    cv = S[S.split != 'holdout'].groupby(['split', 'arm', 'model'])[['auc', 'ba45', 'ba40']].mean().reset_index()
    print('5-fold means (mean of 3 dates per fold):')
    print(cv.groupby(['model', 'arm'])[['auc', 'ba45', 'ba40']].mean().round(4).to_string())
    out = []
    for model in cv.model.unique():
        G = cv[cv.model == model].pivot(index='split', columns='arm')
        for a, b in [('B', 'A'), ('B', 'A0_wk'), ('A0_wk', 'A'), ('H', 'A')]:
            for met in ('auc', 'ba45', 'ba40'):
                if (met, a) not in G.columns or (met, b) not in G.columns:
                    continue   # e.g. the checkpoint RF in light mode
                d = (G[(met, a)] - G[(met, b)]) * 100
                out.append({'model': model, 'contrast': f'{a} - {b}', 'metric': met, 'mean_pp': d.mean(), 'sd_pp': d.std(),
                            'wins': int((d > 0).sum()), 'n': int(d.notna().sum()),
                            'p_one_sided': stats.ttest_1samp(d.dropna(), 0, alternative='greater').pvalue})
    T = pd.DataFrame(out); print(T.round(4).to_string(index=False)); T.to_csv(OUT / 'q34_contrasts.csv', index=False)
    H = S[S.split == 'holdout']
    if len(H):
        print('15% holdout (mean of 3 dates):')
        print(H.groupby(['model', 'arm'])[['auc', 'ba45', 'ba40']].mean().round(4).to_string())
    print('per date, trees and three:')
    print(S[S.split != 'holdout'][S.model.isin(['trees', 'three'])].groupby(['model', 'vd', 'arm']).auc.mean().unstack('arm').round(4).to_string())
    sys.exit()

import numpy as np, pandas as pd
import run
from common_cv import REF, FOLDS, VDS, dev, H, users
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
from m_feats import PRONE

SPLIT = sys.argv[1]
# LIGHT=1 skips the checkpoint RF (arm B), the slowest and most memory-hungry fit. Fold 0 (Nov 3 and Nov 6) already
# showed it lagging the binary RF; the hybrid arm H uses the binary RF from arm A instead.
LIGHT = os.environ.get('LIGHT', '0') == '1'
CH = run.churn
BINS_5 = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
full = pd.read_parquet(EXP / 'tab_full.parquet' if (EXP / 'tab_full.parquet').exists() else HERE.parent / 'dataset4_historical.parquet')
span = np.ceil(full.days_since_first_seen).clip(lower=1)
full['cum_ads'] = full.life_p_Roll_Advert_per_day * span
full['cum_thumbs_down'] = full.life_p_Thumbs_Down_per_day * span
full['log_cum_ads'] = np.log1p(full.cum_ads)
P = pd.read_parquet(EXP / 'q33_prone_fixed_dev.parquet')          # built by q33_stage0.py (EB prior on the 85% dev users)
key = pd.MultiIndex.from_arrays([full.index.astype(str), full.cutoff])
P = P.set_index(pd.MultiIndex.from_arrays([P.index.astype(str), P.cutoff]))[PRONE].reindex(key)
assert P.notna().all().all()
for c in PRONE:
    full[c] = P[c].values
FEAT = [c for c in REF if c in full.columns] + PRONE
assert len(FEAT) == 151
full['_t2c'] = ((full.index.map(CH) - full.cutoff.values) / pd.Timedelta('1D')).values.astype(float)


def wk_frac(cut, a0, a1):
    cut = pd.to_datetime(np.asarray(cut))
    return np.mean([((cut + pd.Timedelta(days=d)).dayofweek >= 5).astype(float) for d in range(a0, a1)], axis=0)


def expand(df, vd):
    parts, ys, ends = [], [], []
    t = df._t2c.values
    for j, (a0, a1) in enumerate(BINS_5):
        end = df.cutoff + pd.Timedelta(days=a1)
        ok = ((end <= vd).values) & (np.isnan(t) | (t >= a0))
        s = df.loc[ok, FEAT].copy(); s['bin_idx'] = str(j); s['bin_weekend_frac'] = wk_frac(df.cutoff.values[ok], a0, a1)
        tt = t[ok]; ys.append(((tt >= a0) & (tt < a1)).astype(int)); parts.append(s); ends.append(end[ok])
    return pd.concat(parts), np.concatenate(ys), pd.concat(ends)


def p10(model, Xva, cut):
    surv = np.ones(len(Xva))
    for j, (a0, a1) in enumerate(BINS_5):
        Z = Xva[FEAT].copy(); Z['bin_idx'] = str(j); Z['bin_weekend_frac'] = wk_frac(cut, a0, a1)
        surv *= 1 - model.predict_proba(Z)[:, 1]
    return 1 - surv


def lr(cat, w, X):
    num = [c for c in X.columns if c not in cat]
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat),
                                                 (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num)),
                         LogisticRegression(class_weight=w, max_iter=3000, C=0.1))


def gb(cat, w):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat), remainder='passthrough'),
                         LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                        colsample_bytree=0.7, reg_lambda=5, subsample_freq=1, class_weight=w, random_state=42,
                                        verbosity=-1, n_jobs=2))


def rf(cat, w, max_samples=None):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat), remainder=SimpleImputer(strategy='median')),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features=0.3, max_samples=max_samples,
                                                class_weight=w, n_jobs=2, random_state=42))


C3 = ['gender', 'device', 'browser']; C4 = C3 + ['bin_idx']
if SPLIT == 'holdout':
    tr_u, va_u = dev, np.array([x for x in users if x not in set(dev)])
else:
    a, b = FOLDS[int(SPLIT)]; tr_u, va_u = dev[a], dev[b]
assert set(tr_u).isdisjoint(va_u)
preds = []
for vd in VDS:
    t0 = time.time()
    tr = full[full.index.isin(tr_u)]
    va = full[full.index.isin(va_u) & (full.cutoff == vd)]
    y = va.y.values; cut = va.cutoff.values
    old = tr[tr.cutoff + H <= vd]
    Xa, ya = old[FEAT], old.y.values
    base = pd.DataFrame({'split': SPLIT, 'vd': vd, 'userId': va.index.astype(str), 'y': y})
    # A: binary, balanced (v30/v31 setup)
    V = va[FEAT]
    preds.append(base.assign(arm='A',
                             p_lr=lr(C3, 'balanced', Xa).fit(Xa, ya).predict_proba(V)[:, 1],
                             p_gb=gb(C3, 'balanced').fit(Xa, ya).predict_proba(V)[:, 1],
                             p_rf=rf(C3, 'balanced_subsample').fit(Xa, ya).predict_proba(V)[:, 1]))
    # A0_wk: binary, unweighted, + weekend count of the 10-day horizon
    Xw = Xa.copy(); Xw['n_weekend_10d'] = wk_frac(old.cutoff.values, 0, 10) * 10
    Vw = V.copy(); Vw['n_weekend_10d'] = wk_frac(cut, 0, 10) * 10
    preds.append(base.assign(arm='A0_wk',
                             p_lr=lr(C3, None, Xw).fit(Xw, ya).predict_proba(Vw)[:, 1],
                             p_gb=gb(C3, None).fit(Xw, ya).predict_proba(Vw)[:, 1],
                             p_rf=rf(C3, None).fit(Xw, ya).predict_proba(Vw)[:, 1]))
    # B: checkpoints with the 8-day unlock
    rows_b = tr[tr.cutoff + pd.Timedelta('2D') <= vd]
    XE, yE, ends = expand(rows_b, vd)
    assert ends.max() <= vd
    E = len(XE) / len(Xa)
    preds.append(base.assign(arm='B',
                             p_lr=p10(lr(C4, None, XE).fit(XE, yE), va, cut),
                             p_gb=p10(gb(C4, None).fit(XE, yE), va, cut),
                             p_rf=np.nan if LIGHT else p10(rf(C4, None, max_samples=min(1.0, 1.0 / E)).fit(XE, yE), va, cut)))
    import resource
    print(SPLIT, vd.date(), f'E={E:.2f}', f'{time.time() - t0:.0f}s', f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB', flush=True)
    pd.concat(preds).to_parquet(OUT / f'q34_pred_{SPLIT}.parquet')
print('done', SPLIT)
