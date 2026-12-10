# Dec 10 analyses, part 4: do recent windows beat the lifetime pace only because users switch plan (free <-> paid)?
# Usage: python acf_regime.py   (after acf_cutoff_spill.py)
import os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # local tables: daily_train.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py)
OUT = Path(os.environ.get('OUT_DIR', HERE))
RAW = Path(os.environ.get('RAW_DIR', HERE.parent.parent / 'baseline'))   # train.parquet, test.parquet (not in Git)
U = pd.read_parquet(OUT / 'cutoff_spill.parquet')
t = pq.read_table(RAW / 'train.parquet', columns=['userId', 'ts', 'auth', 'level'])
t = t.filter(pc.is_in(t['auth'], value_set=pa.array(['Logged In', 'Cancelled'])))
df = pd.DataFrame({'u': pd.Categorical(t['userId'].to_pandas()).codes.astype(np.int32), 'ts': t['ts'].to_numpy().astype(np.int64),
                   'paid': (t['level'].to_pandas() == 'paid').values})
del t
D = 86_400_000; out = []
for cut, g in U.groupby('cut'):
    C = int(pd.Timestamp(cut).value // 1_000_000)
    w = df[(df.ts < C + 10 * D)]
    s = w.groupby('u').paid.agg(['min', 'max'])
    g = g.copy(); g['switcher'] = (s['min'] != s['max']).reindex(g.index).fillna(False).values
    out.append(g)
U = pd.concat(out); print('switchers (plan changed before or during the next 10 days): %.1f%%' % (100 * U.switcher.mean()))
for lab, sub in [('never switched', U[~U.switcher]), ('switched', U[U.switcher])]:
    y = np.log1p(sub.new.values); print('\n' + lab, len(sub))
    for cols in (['life'], ['w20'], ['w7'], ['w3'], ['life', 'w7'], ['life', 'w20', 'w7', 'w3', 'w1']):
        X = np.c_[np.ones(len(sub)), np.log1p(sub[cols].values)]; b = np.linalg.lstsq(X, y, rcond=None)[0]
        print('  %-26s R2 %.4f coefs %s' % ('+'.join(cols), 1 - (y - X @ b).var() / y.var(), np.round(b[1:], 3)))
