# Dec 10 analyses, part 2: is the lag-1 activity autocorrelation a day-to-day habit, or sessions that run past midnight?
# Recomputes the ACF of being active with each song dated by its session start. Usage: python acf_midnight.py
import os, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # local tables: daily_train.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py)
OUT = Path(os.environ.get('OUT_DIR', HERE))
RAW = Path(os.environ.get('RAW_DIR', HERE.parent.parent / 'baseline'))   # train.parquet, test.parquet (not in Git)
rng = np.random.default_rng(0)
t = pq.read_table(RAW / 'train.parquet', columns=['userId', 'sessionId', 'ts', 'auth', 'page'])
t = t.filter(pc.is_in(t['auth'], value_set=__import__('pyarrow').array(['Logged In', 'Cancelled'])))
df = pd.DataFrame({'u': pd.Categorical(t['userId'].to_pandas()).codes.astype(np.int32),
                   's': t['sessionId'].to_numpy().astype(np.int64), 'ts': t['ts'].to_numpy().astype(np.int64),
                   'song': (t['page'].to_pandas() == 'NextSong').values})
del t
df['day'] = (df.ts // 86_400_000).astype(np.int32)
df['sday'] = df.groupby(['u', 's']).day.transform('min').astype(np.int32)
songs = df[df.song]
print('events', len(df), 'songs', len(songs))
print('songs played on a later day than their session start: %.2f%%' % (100 * (songs.day != songs.sday).mean()))
def grid_acf(day_col, lags=(1, 2, 3, 7), reps=5):
    a = songs.groupby(['u', day_col]).size().rename('n').reset_index().rename(columns={day_col: 'd'})
    first = a.groupby('u').d.min(); last = a.groupby('u').d.max()
    g = pd.DataFrame({'u': np.repeat(first.index.values, (last - first + 1).values),
                      'd': np.concatenate([np.arange(x, y + 1) for x, y in zip(first.values, last.values)])})
    g = g.merge(a, how='left').fillna({'n': 0}); g['active'] = (g.n > 0).astype(float)
    g['v'] = g.active - g.groupby('u').active.transform('mean')
    key = g.u.values.astype(np.int64) * 10_000 + g.d.values
    def acf(v):
        s = pd.Series(v, index=key); out = {}
        for k in lags:
            j = s.reindex(key + k).values; m = ~np.isnan(j)
            out[k] = np.corrcoef(v[m], j[m])[0, 1]
        return out
    obs = acf(g.v.values)
    N = pd.DataFrame([acf(g.groupby('u').v.transform(lambda x: rng.permutation(x.values)).values) for _ in range(reps)])
    res = pd.DataFrame({'acf': pd.Series(obs), 'null_mean': N.mean(), 'null_sd': N.std()}); res['excess'] = res.acf - res.null_mean
    # also: P(active tomorrow | active today) vs P(active tomorrow | inactive today)
    nxt = pd.Series(g.active.values, index=key).reindex(key + 1).values; m = ~np.isnan(nxt)
    p11 = nxt[m][g.active.values[m] == 1].mean(); p01 = nxt[m][g.active.values[m] == 0].mean()
    return res, p11, p01, len(g)
for col, lab in [('day', 'song dated by its own timestamp (as in persist.py)'), ('sday', 'song dated by its session start')]:
    r, p11, p01, n = grid_acf(col)
    print('\n' + lab, '| user-days', n); print(r.round(3).T.to_string())
    print('P(active tomorrow | active today) %.3f vs | inactive today %.3f' % (p11, p01))
# sessions that cross midnight, and what that means at a midnight cutoff
ss = df.groupby(['u', 's']).agg(t0=('ts', 'min'), t1=('ts', 'max'), n=('ts', 'size'))
ss['cross'] = (ss.t1 // 86_400_000) > (ss.t0 // 86_400_000)
print('\nsessions crossing midnight: %.2f%% of sessions, %.2f%% of events' % (100 * ss.cross.mean(), 100 * ss.n[ss.cross].sum() / ss.n.sum()))
