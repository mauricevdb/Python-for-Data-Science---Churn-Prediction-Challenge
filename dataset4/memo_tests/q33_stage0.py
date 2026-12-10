# Memo 2 v2, Stage 0: fast decomposition of the 2-day checkpoint (discrete-time survival) idea.
# Arms (all on the same users, folds, validation rows and labels):
#   A      binary 10-day label, class_weight='balanced', cutoffs <= vd - 10 days   (current Dataset 4 setup)
#   A0     same rows, class_weight=None                                             (weighting effect alone)
#   A0_wk  A0 + number of Sat/Sun days in the 10-day horizon                        (calendar control for B)
#   B0     5 x 2-day checkpoints, unweighted, SAME cutoffs as A (<= vd - 10)        (timing granularity alone)
#   B      5 x 2-day checkpoints, unweighted, cutoffs <= vd - 2, complete bins only (granularity + 8 fresh days)
#   A0_cs1 / B_cs1  LightGBM with colsample_bytree=1.0                              (column-sampling parity check)
# Checkpoint rows carry bin_idx (one-hot, not numeric) and bin_weekend_frac. Models: LR, LightGBM (no RF in Stage 0).
# Feature set: Dataset 4 reference (144 + 3 fatigue totals) + 5 ad-proneness columns (H1 fixed EB; EB prior per cutoff
# fitted on the 85% development users only, never on the 15% holdout; inputs only, no labels).
# Usage: python q33_stage0.py <fold 0..4>   (one process per fold), then python q33_stage0.py report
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
    R = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob('q33_fold*.parquet'))])
    print('cells:', R.groupby('arm').size().to_dict())
    met = ['auc', 'ba45', 'ba_prior', 'brier', 'mean_p', 'mean_y']
    F = R.groupby(['fold', 'arm', 'model'])[met].mean().reset_index()
    print(F.groupby(['model', 'arm'])[met].mean().round(4).to_string())
    pairs = [('A0', 'A'), ('A0_wk', 'A0'), ('B0', 'A0'), ('B0', 'A0_wk'), ('B', 'B0'), ('B', 'A0'), ('B', 'A0_wk'), ('B', 'A'),
             ('B_cs1', 'A0_cs1')]
    rows = []
    for model in sorted(F.model.unique()):
        G = F[F.model == model].pivot(index='fold', columns='arm')
        for a, b in pairs:
            if (('auc', a) not in G) or (('auc', b) not in G):
                continue
            for m in ('auc', 'ba45', 'ba_prior'):
                d = (G[(m, a)] - G[(m, b)]) * 100
                t = stats.ttest_1samp(d, 0, alternative='greater')
                rows.append({'model': model, 'contrast': f'{a} - {b}', 'metric': m, 'mean_pp': d.mean(),
                             'sd_pp': d.std(), 'wins': int((d > 0).sum()), 'p_one_sided': t.pvalue})
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(T.round(4).to_string(index=False))
    T.to_csv(OUT / 'q33_contrasts.csv', index=False)
    D = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob('q33_diag_fold*.parquet'))])
    print(D.groupby('item').value.describe()[['mean', 'min', 'max']].round(4).to_string())
    sys.exit()

import numpy as np, pandas as pd
import run
from common_cv import REF, FOLDS, VDS, dev, H
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
from m_feats import load, fit_prior, prone, PRONE

K = int(sys.argv[1])
CH = run.churn
BINS_5 = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]

# ---------- data: Dataset 4 historical table + fatigue totals + ad proneness (cached) ----------
full = pd.read_parquet(EXP / 'tab_full.parquet' if (EXP / 'tab_full.parquet').exists() else HERE.parent / 'dataset4_historical.parquet')
span = np.ceil(full.days_since_first_seen).clip(lower=1)
full['cum_ads'] = full.life_p_Roll_Advert_per_day * span
full['cum_thumbs_down'] = full.life_p_Thumbs_Down_per_day * span
full['log_cum_ads'] = np.log1p(full.cum_ads)
cache = EXP / 'q33_prone_fixed_dev.parquet'                # local cache, keep out of Git
if not cache.exists():
    dtr = load(str(HERE.parent.parent / 'baseline' / 'train.parquet'))
    devset = set(dev)
    parts = []
    for c, g in full.groupby('cutoff', sort=True):
        ids = g.index
        params = fit_prior(dtr, [u for u in ids if u in devset], c, legacy_eb=False)
        f = prone(dtr, ids, c, params=params, legacy_eb=False)
        f['cutoff'] = c
        parts.append(f)
    P = pd.concat(parts); P.index.name = 'userId'; P.to_parquet(cache)
P = pd.read_parquet(cache)
key = pd.MultiIndex.from_arrays([full.index.astype(str), full.cutoff])
pk = pd.MultiIndex.from_arrays([P.index.astype(str), P.cutoff])
P = P.set_index(pk)[PRONE].reindex(key)
assert P.notna().all().all()
for c in PRONE:
    full[c] = P[c].values
FEAT = [c for c in REF if c in full.columns] + PRONE
assert len(FEAT) == 151, len(FEAT)   # REF of the Dec 7 memo tests (146) + 5 ad-proneness columns

t2c_all = ((full.index.map(CH) - full.cutoff.values) / pd.Timedelta('1D')).values.astype(float)
full['_t2c'] = t2c_all
assert not (full._t2c < 0).any()


def wk_frac(cut, a0, a1):
    cut = pd.to_datetime(np.asarray(cut))
    return np.mean([((cut + pd.Timedelta(days=d)).dayofweek >= 5).astype(float) for d in range(a0, a1)], axis=0)


def expand(df, vd, bins=BINS_5):
    """One row per complete, at-risk checkpoint; cancellations at or after vd are censored."""
    parts, ys, ends = [], [], []
    t = df._t2c.values
    for j, (a0, a1) in enumerate(bins):
        end = df.cutoff + pd.Timedelta(days=a1)
        ok = ((end <= vd).values) & (np.isnan(t) | (t >= a0))
        s = df.loc[ok, FEAT].copy()
        s['bin_idx'] = str(j)
        s['bin_weekend_frac'] = wk_frac(df.cutoff.values[ok], a0, a1)
        tt = t[ok]
        ys.append(((tt >= a0) & (tt < a1)).astype(int))
        parts.append(s); ends.append(end[ok])
    return pd.concat(parts), np.concatenate(ys), pd.concat(ends)


def p10(model, Xva, cut):
    surv = np.ones(len(Xva))
    hs = []
    for j, (a0, a1) in enumerate(BINS_5):
        Z = Xva[FEAT].copy(); Z['bin_idx'] = str(j); Z['bin_weekend_frac'] = wk_frac(cut, a0, a1)
        h = model.predict_proba(Z)[:, 1]; hs.append(h); surv *= 1 - h
    return 1 - surv, hs


def lr(cat, w, X):
    num = [c for c in X.columns if c not in cat]
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat),
                                                 (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num)),
                         LogisticRegression(class_weight=w, max_iter=3000, C=0.1))


def gb(cat, w, cs=0.7):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), cat), remainder='passthrough'),
                         LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                        colsample_bytree=cs, reg_lambda=5, subsample_freq=1, class_weight=w, random_state=42,
                                        verbosity=-1, n_jobs=1))


C3 = ['gender', 'device', 'browser']; C4 = C3 + ['bin_idx']
rows, diag = [], []


def score(arm, model, vd, y, p, prior, thr):
    rows.append({'fold': K, 'arm': arm, 'model': model, 'vd': vd, 'auc': roc_auc_score(y, p),
                 'ba45': balanced_accuracy_score(y, p >= np.quantile(p, 0.55)),
                 'ba_prior': balanced_accuracy_score(y, p >= thr),
                 'brier': brier_score_loss(y, p), 'mean_p': float(np.mean(p)), 'mean_y': float(np.mean(y)),
                 'prior_tr': prior})


def rankavg(*ps):
    return np.mean([pd.Series(p).rank(pct=True).values for p in ps], axis=0)


a, b = FOLDS[K]
tr_u, va_u = dev[a], dev[b]
assert set(tr_u).isdisjoint(va_u)
for vd in VDS:
    t0 = time.time()
    tr = full[full.index.isin(tr_u)]
    va = full[full.index.isin(va_u) & (full.cutoff == vd)]
    y = va.y.values; cut = va.cutoff.values
    old = tr[tr.cutoff + H <= vd]
    prior = float(old.y.mean())           # training 10-day churn prior, for BA@prior on calibrated arms
    Xa, ya = old[FEAT], old.y.values
    # ---- binary arms ----
    for arm, w, extra, cs in [('A', 'balanced', False, 0.7), ('A0', None, False, 0.7), ('A0_wk', None, True, 0.7), ('A0_cs1', None, False, 1.0)]:
        X = Xa.copy(); V = va[FEAT].copy()
        if extra:
            X['n_weekend_10d'] = wk_frac(old.cutoff.values, 0, 10) * 10; V['n_weekend_10d'] = wk_frac(cut, 0, 10) * 10
        thr = 0.5 if w == 'balanced' else prior
        pg = gb(C3, w, cs).fit(X, ya).predict_proba(V)[:, 1]
        score(arm, 'lgbm', vd, y, pg, prior, thr)
        if arm == 'A0_cs1':
            continue
        pl = lr(C3, w, X).fit(X, ya).predict_proba(V)[:, 1]
        score(arm, 'lr', vd, y, pl, prior, thr)
        score(arm, 'lr+lgbm', vd, y, (pl + pg) / 2, prior, thr)
        score(arm, 'lr+lgbm rank', vd, y, rankavg(pl, pg), prior, 0.5)
    # ---- checkpoint arms ----
    for arm, rows_df, cs in [('B0', old, 0.7), ('B', tr[tr.cutoff + pd.Timedelta('2D') <= vd], 0.7), ('B_cs1', None, 1.0)]:
        if arm == 'B_cs1':
            rows_df = tr[tr.cutoff + pd.Timedelta('2D') <= vd]
        XE, yE, ends = expand(rows_df, vd)
        assert ends.max() <= vd                                   # no checkpoint crosses the validation date
        assert set(rows_df.index).isdisjoint(va_u)
        mg = gb(C4, None, cs).fit(XE, yE)
        pg, hg = p10(mg, va, cut)
        score(arm, 'lgbm', vd, y, pg, prior, prior)
        if arm == 'B_cs1':
            continue
        ml = lr(C4, None, XE).fit(XE, yE)
        pl, hl = p10(ml, va, cut)
        score(arm, 'lr', vd, y, pl, prior, prior)
        score(arm, 'lr+lgbm', vd, y, (pl + pg) / 2, prior, prior)
        score(arm, 'lr+lgbm rank', vd, y, rankavg(pl, pg), prior, 0.5)
        wkb = [wk_frac(cut, a0, a1).mean() for a0, a1 in BINS_5]
        hw = [np.mean(h) for h, f in zip(hg, wkb) if f >= 0.5]; hd = [np.mean(h) for h, f in zip(hg, wkb) if f < 0.5]
        imp = pd.Series(mg[-1].feature_importances_, index=mg[0].get_feature_names_out())
        for item, v in [('rows', len(XE)), ('pos_rate', yE.mean()), ('rows_binary', len(Xa)),
                        ('mean_h_weekend', np.mean(hw) if hw else np.nan), ('mean_h_weekday', np.mean(hd) if hd else np.nan),
                        ('split_share_bin_idx', imp[imp.index.str.contains('bin_idx')].sum() / imp.sum()),
                        ('split_share_weekend', imp[imp.index.str.contains('bin_weekend_frac')].sum() / imp.sum()),
                        ('mean_p10_lgbm', pg.mean()), ('mean_y', y.mean())]:
            diag.append({'fold': K, 'vd': vd, 'arm': arm, 'item': f'{arm}:{item}', 'value': float(v)})
    import resource
    print(K, vd.date(), f'{time.time() - t0:.0f}s', f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB', flush=True)
    pd.DataFrame(rows).to_parquet(OUT / f'q33_fold{K}.parquet')
    pd.DataFrame(diag).to_parquet(OUT / f'q33_diag_fold{K}.parquet')
print('done fold', K)
