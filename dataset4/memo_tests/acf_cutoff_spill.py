# Dec 10 analyses, part 3: what recency and windows measure at a midnight cutoff. (a) Sessions still running at the cutoff,
# (b) whether recent windows predict songs in NEW sessions over the next 10 days beyond the lifetime pace.
# Usage: python acf_cutoff_spill.py   (writes cutoff_spill.parquet for acf_regime.py)
import os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # local tables: daily_train.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py)
OUT = Path(os.environ.get('OUT_DIR', HERE))
RAW = Path(os.environ.get('RAW_DIR', HERE.parent.parent / 'baseline'))   # train.parquet, test.parquet (not in Git)
t = pq.read_table(RAW / 'train.parquet', columns=['userId', 'sessionId', 'ts', 'auth', 'page'])
t = t.filter(pc.is_in(t['auth'], value_set=pa.array(['Logged In', 'Cancelled'])))
df = pd.DataFrame({'u': pd.Categorical(t['userId'].to_pandas()).codes.astype(np.int32),
                   's': t['sessionId'].to_numpy().astype(np.int64), 'ts': t['ts'].to_numpy().astype(np.int64),
                   'song': (t['page'].to_pandas() == 'NextSong').values})
del t
D = 86_400_000
df['t0'] = df.groupby(['u', 's']).ts.transform('min')
first = df.groupby('u').ts.min()
rows = []
for c in pd.to_datetime(['2018-10-21', '2018-10-28', '2018-11-04']):
    C = int(c.value // 1_000_000)
    past = df[df.ts < C]; fut = df[(df.ts >= C) & (df.ts < C + 10 * D)]
    U = pd.DataFrame({'last': past.groupby('u').ts.max(), 'life_songs': past[past.song].groupby('u').size()}).fillna({'life_songs': 0})
    U['first'] = first.reindex(U.index); U['age_d'] = (C - U['first']) / D
    U = U[U.age_d >= 21]
    for w in (1, 3, 7, 20):
        U[f'w{w}'] = past[past.song & (past.ts >= C - w * D)].groupby('u').size().reindex(U.index).fillna(0) / w
    U['life'] = U.life_songs / U.age_d
    U['rec_h'] = (C - U['last']) / 3_600_000
    fs = fut[fut.song]
    U['cont'] = fs[fs.t0 < C].groupby('u').size().reindex(U.index).fillna(0)
    U['new'] = fs[fs.t0 >= C].groupby('u').size().reindex(U.index).fillna(0)
    U['cut'] = str(c.date()); rows.append(U)
U = pd.concat(rows); print('user-cutoffs', len(U))
b = pd.cut(U.rec_h, [0, 1, 3, 24, 72, 1e9], labels=['<1h', '1-3h', '3-24h', '1-3d', '>3d'])
print('\n(a) songs after the midnight cutoff from sessions that started before it, by hours since last event')
print(U.groupby(b, observed=True).agg(users=('cont', 'size'), share_continuing=('cont', lambda x: (x > 0).mean()),
      mean_cont_songs=('cont', 'mean'), mean_new_songs_10d=('new', 'mean')).round(3).to_string())
print('share of all next-10-day songs that come from sessions already running at the cutoff: %.2f%%' % (100 * U.cont.sum() / (U.cont.sum() + U.new.sum())))
# (b) does a recent window predict NEW-session activity beyond the lifetime pace? OLS on logs, R2 and coefficients
y = np.log1p(U.new.values)
def fit(cols):
    X = np.c_[np.ones(len(U)), np.log1p(U[cols].values)]; beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta; return 1 - r.var() / y.var(), beta[1:]
print('\n(b) log(1 + songs in NEW sessions, next 10 days) explained by log(1 + songs per day) in each window')
for cols in (['life'], ['w20'], ['w7'], ['w3'], ['w1'], ['life', 'w20'], ['life', 'w7'], ['life', 'w3'], ['life', 'w1'], ['life', 'w20', 'w7', 'w3', 'w1']):
    r2, be = fit(cols); print('%-28s R2 %.4f  coefs %s' % ('+'.join(cols), r2, np.round(be, 3)))
U.to_parquet(OUT / 'cutoff_spill.parquet')
