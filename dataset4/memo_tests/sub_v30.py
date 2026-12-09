# Standalone reproducible builder for v30 (LightGBM+RF + ad proneness) and v31 (LR+LGBM+RF + ad proneness).
# Audit fixes (C1/H1/H2): reads Dataset 4 Construction exports + baseline/example_submission.csv directly
# (no untracked mkbits.py, test_e5.parquet, or p_members.parquet), and writes Kaggle CSVs directly.
import argparse, sys, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from m_feats import load, fit_prior, prone, PRONE

CAT = ['gender', 'device', 'browser']

def add_totals(df):
    span = np.ceil(df['days_since_first_seen']).clip(lower=1)
    df = df.copy()
    df['cum_ads'] = df['life_p_Roll_Advert_per_day'] * span
    df['cum_thumbs_down'] = df['life_p_Thumbs_Down_per_day'] * span
    df['log_cum_ads'] = np.log1p(df['cum_ads'])
    return df

def write_sub(scores, template_path, out_path, share=0.45):
    sub = pd.read_csv(template_path)[['id']]
    flag = (scores >= scores.quantile(1.0 - share)).astype(int)
    sub['target'] = sub['id'].astype(str).map(flag).fillna(1).astype(int)
    sub.to_csv(out_path, index=False)
    return sub

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['eb_fixed', 'legacy_v30'], default='eb_fixed',
                    help='eb_fixed uses H1+H2 fixed EB with train Nov-20 prior; legacy_v30 reproduces Dec 8 v30/v31 exactly.')
    args = ap.parse_args()
    legacy = (args.mode == 'legacy_v30')

    tab = add_totals(pd.read_parquet('../dataset4_historical.parquet'))
    test = add_totals(pd.read_parquet('../dataset4_prediction.parquet'))
    dtr = load('../../baseline/train.parquet')
    dte = load('../../baseline/test.parquet')

    F = np.full((len(tab), len(PRONE)), np.nan)
    for c, g in tab.groupby('cutoff', sort=False):
        m = (tab.cutoff == c).values
        F[m] = prone(dtr, g.index, c, legacy_eb=legacy)[PRONE].values
    for j, c in enumerate(PRONE):
        tab[c] = F[:, j]

    if legacy:
        ft = prone(dte, test.index, '2018-11-20', legacy_eb=True)
    else:
        tr_nov20 = pd.read_parquet('../dataset4_train_nov20.parquet')
        prior_nov20 = fit_prior(dtr, tr_nov20.index, '2018-11-20', legacy_eb=False)
        ft = prone(dte, test.index, '2018-11-20', params=prior_nov20, legacy_eb=False)
    for c in PRONE:
        test[c] = ft[c].values

    X = tab.drop(columns=['y', 'cutoff']); y = tab['y']; Xt = test[X.columns]
    num = [c for c in X.columns if c not in CAT]
    lr = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), CAT),
                       (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num)),
                       LogisticRegression(class_weight='balanced', max_iter=3000, C=0.1))
    gb = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), CAT), remainder='passthrough'),
                       LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                                      class_weight='balanced', random_state=42, verbosity=-1))
    rf = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), CAT), remainder=SimpleImputer(strategy='median')),
                       RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features=0.3,
                                              class_weight='balanced_subsample', n_jobs=-1, random_state=42))
    P = pd.DataFrame({
        'lr': lr.fit(X, y).predict_proba(Xt)[:, 1],
        'gb': gb.fit(X, y).predict_proba(Xt)[:, 1],
        'rf': rf.fit(X, y).predict_proba(Xt)[:, 1],
    }, index=Xt.index.astype(str))
    suffix = '' if legacy else '_ebfix_tr20prior'
    tmpl = Path('../../baseline/example_submission.csv')
    s_tr = write_sub((P.gb + P.rf) / 2.0, tmpl, Path(f'../submission_dataset4_trees_prone{suffix}.csv'))
    s_b3 = write_sub((P.lr + P.gb + P.rf) / 3.0, tmpl, Path(f'../submission_dataset4_blend3_prone{suffix}.csv'))
    print(f'Done ({args.mode}): flagged shares trees={s_tr.target.mean():.4f} blend3={s_b3.target.mean():.4f}')

if __name__ == '__main__':
    main()
