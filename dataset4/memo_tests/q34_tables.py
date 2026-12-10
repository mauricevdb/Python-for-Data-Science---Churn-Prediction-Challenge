# Memo 2 v2, Section 4.1b tables: like-for-like (rank-averaged) blends for every arm, 5-fold means, paired contrasts, holdout.
# Usage: python q34_tables.py [folder with q34_pred_*.parquet]   (default: OUT_DIR, else this folder)
import os, sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get('OUT_DIR', HERE))
R = pd.concat([pd.read_parquet(p) for p in sorted(D.glob('q34_pred_*.parquet'))])
a = R[R.arm == 'A'].set_index(['split', 'vd', 'userId']); b = R[R.arm == 'B'].set_index(['split', 'vd', 'userId']).reindex(a.index)
# Arm H (exploratory, defined after fold 0): checkpoint LR and LightGBM from B, binary balanced RF from A.
h = b[['y', 'p_lr', 'p_gb']].copy(); h['p_rf'] = a.p_rf; h['arm'] = 'H'
R = pd.concat([R[R.arm != 'B'], h.reset_index()], ignore_index=True)
g = R.groupby(['split', 'vd', 'arm'])
for m in ('p_lr', 'p_gb', 'p_rf'):
    R['r_' + m] = g[m].rank(pct=True)
R['trees'] = (R.r_p_gb + R.r_p_rf) / 2; R['three'] = (R.r_p_lr + R.r_p_gb + R.r_p_rf) / 3
rows = []
for (s, vd, arm), x in R.groupby(['split', 'vd', 'arm']):
    for m in ('p_lr', 'p_gb', 'p_rf', 'trees', 'three'):
        p = x[m].values; y = x.y.values
        rows.append({'split': s, 'vd': vd, 'arm': arm, 'model': m, 'auc': roc_auc_score(y, p),
                     'ba45': balanced_accuracy_score(y, p >= np.quantile(p, 0.55))})
S = pd.DataFrame(rows); S.to_csv(D / 'q34_memo_scores.csv', index=False)
names = {'p_lr': 'LR', 'p_gb': 'LightGBM', 'p_rf': 'RF', 'trees': 'LightGBM + RF (rank)', 'three': 'LR + LightGBM + RF (rank)'}
cv = S[S.split != 'holdout'].groupby(['split', 'arm', 'model'])[['auc', 'ba45']].mean().reset_index()
nf = cv.split.nunique(); print('folds:', sorted(cv.split.unique()))
M = cv.groupby(['model', 'arm'])[['auc', 'ba45']].mean().unstack('arm')
print('\n| Model | A AUC | A0_wk AUC | H AUC | A BA45 | A0_wk BA45 | H BA45 |\n|---|---|---|---|---|---|---|')
for m in names:
    if m == 'p_rf': continue
    r = M.loc[m]; print(f"| {names[m]} | {r[('auc','A')]:.4f} | {r[('auc','A0_wk')]:.4f} | {r[('auc','H')]:.4f} | {r[('ba45','A')]:.4f} | {r[('ba45','A0_wk')]:.4f} | {r[('ba45','H')]:.4f} |")
print('\n| Model | Contrast | AUC (pp, wins, p) | BA45 (pp, wins, p) |\n|---|---|---|---|')
for m in names:
    if m == 'p_rf': continue
    G = cv[cv.model == m].pivot(index='split', columns='arm')
    for c1, c0 in [('H', 'A'), ('H', 'A0_wk'), ('A0_wk', 'A')]:
        cells = []
        for met in ('auc', 'ba45'):
            d = (G[(met, c1)] - G[(met, c0)]) * 100
            p = stats.ttest_1samp(d, 0, alternative='greater').pvalue if len(d) > 1 else np.nan
            cells.append(f"{d.mean():+.2f} ({int((d > 0).sum())} of {len(d)}, p {p:.2f})")
        print(f"| {names[m]} | {c1} - {c0} | {cells[0]} | {cells[1]} |")
Hd = S[S.split == 'holdout']
if len(Hd):
    print('\nHoldout (mean of 3 dates):')
    print(Hd.groupby(['model', 'arm'])[['auc', 'ba45']].mean().unstack('arm').round(4).to_string())
print('\nPer date, LightGBM + RF (rank) AUC:')
print(S[(S.split != 'holdout') & (S.model == 'trees')].groupby(['vd', 'arm']).auc.mean().unstack('arm').round(4).to_string())
