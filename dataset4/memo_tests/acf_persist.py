# Dec 10 analyses (Masson's questions), part 1: which per-user rates are persistent traits (odd vs even days), within-user
# autocorrelation (lags 1-14, within-user shuffle null), lag-1 cross-correlations, calendar day-parity effect.
# Usage: python acf_persist.py   (after build_daily.py). Results: README.md, Dec 10 analyses; report note 12.
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get('EXP_DIR', HERE))               # local tables: daily_train.parquet (build_daily.py), ev.parquet (qa_weekend_habit.py)
OUT = Path(os.environ.get('OUT_DIR', HERE))
RAW = Path(os.environ.get('RAW_DIR', HERE.parent.parent / 'baseline'))   # train.parquet, test.parquet (not in Git)
from scipy import stats
rng = np.random.default_rng(0)
d = pd.read_parquet(EXP / 'daily_train.parquet')
d['dnum'] = (d.day - pd.Timestamp('2018-10-01')).dt.days
d['odd'] = d.dnum % 2
d['free_day'] = d.paid_events == 0
d['paid_day'] = d.paid_events == d.events
d['songs'] = d.p_NextSong; d['one'] = 1
# rate name: (numerator, exposure, day filter, min exposure per half)
R = {
 'ads per song, free days': ('p_Roll_Advert', 'songs', 'free_day', 100),
 'ads per song, paid days': ('p_Roll_Advert', 'songs', 'paid_day', 300),
 'thumbs up per song': ('p_Thumbs_Up', 'songs', None, 200),
 'thumbs down per song': ('p_Thumbs_Down', 'songs', None, 200),
 'playlist adds per song': ('p_Add_to_Playlist', 'songs', None, 200),
 'friend adds per song': ('p_Add_Friend', 'songs', None, 200),
 'home visits per song': ('p_Home', 'songs', None, 200),
 'errors per event': ('p_Error', 'events', None, 300),
 'help visits per event': ('p_Help', 'events', None, 300),
 'settings visits per event': ('p_Settings', 'events', None, 300),
 'save settings per event': ('p_Save_Settings', 'events', None, 300),
 'about visits per event': ('p_About', 'events', None, 300),
 'upgrade visits per event, free days': ('p_Upgrade', 'events', 'free_day', 150),
 'downgrade visits per event, paid days': ('p_Downgrade', 'events', 'paid_day', 300),
 'logouts per session': ('p_Logout', 'sessions', None, 10),
 'songs per session': ('songs', 'sessions', None, 10),
 'seconds per song (song length)': ('listen_sec', 'songs', None, 200),
 'songs per active day': ('songs', 'one', None, 5),
 'sessions per active day': ('sessions', 'one', None, 5),
}
rows = []
U = d.groupby('userId').agg(life_songs=('songs', 'sum'), life_days=('one', 'sum'), paid_share=('paid_events', 'sum'), ev=('events', 'sum'))
U['paid_share'] /= U.ev; U['log_songs_day'] = np.log1p(U.life_songs / U.life_days)
for name, (num, den, filt, mn) in R.items():
    s = d if filt is None else d[d[filt]]
    g = s.groupby(['userId', 'odd'])[[num, den]].sum().unstack('odd')
    ok = (g[(den, 0)] >= mn) & (g[(den, 1)] >= mn); g = g[ok]
    r0 = g[(num, 0)] / g[(den, 0)]; r1 = g[(num, 1)] / g[(den, 1)]
    pr = stats.pearsonr(r0, r1)[0]; sr = stats.spearmanr(r0, r1)[0]
    # share of between-user variance that is signal rather than Poisson counting noise (count-type rates only)
    if den in ('songs', 'events', 'sessions') and num not in ('songs', 'listen_sec'):
        lam = (g[(num, 0)].sum() + g[(num, 1)].sum()) / (g[(den, 0)].sum() + g[(den, 1)].sum())
        noise = np.mean(lam / g[(den, 0)]); sig = max(0.0, 1 - noise / r0.var())
    else:
        sig = np.nan
    # partial correlation: remove lifetime activity level and paid share, then correlate the residuals
    Z = U.loc[g.index, ['log_songs_day', 'paid_share']].values; Z = np.c_[np.ones(len(Z)), Z]
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    part = stats.pearsonr(res(r0.values), res(r1.values))[0]
    rows.append({'rate': name, 'users': len(g), 'mean': (r0.mean() + r1.mean()) / 2, 'odd_even_r': pr, 'spearman': sr,
                 'partial_r (minus activity, plan)': part, 'signal_share': sig})
T = pd.DataFrame(rows).sort_values('odd_even_r', ascending=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print('A. Split-half persistence (odd vs even calendar days), per user. Null = 0 (sd about 1/sqrt(users)).')
print(T.round(3).to_string(index=False))
T.to_csv(OUT / 'persist_split_half.csv', index=False)

# B. Calendar day-parity effect: pooled rates on odd vs even days (two-proportion z-test)
print('\nB. Calendar effect: pooled rate on odd vs even days')
cal = []
for name, (num, den, filt, mn) in R.items():
    if den == 'one' or num in ('songs', 'listen_sec'):
        continue
    s = d if filt is None else d[d[filt]]
    a = s.groupby('odd')[[num, den]].sum()
    p0, p1 = a.loc[0, num] / a.loc[0, den], a.loc[1, num] / a.loc[1, den]
    se = np.sqrt(p0 / a.loc[0, den] + p1 / a.loc[1, den])
    cal.append({'rate': name, 'even': p0, 'odd': p1, 'rel_diff_%': 100 * (p1 / p0 - 1), 'z': (p1 - p0) / se})
C = pd.DataFrame(cal); print(C.round(4).to_string(index=False)); C.to_csv(OUT / 'persist_calendar.csv', index=False)

# C. Within-user autocorrelation by lag (user-demeaned), with a within-user shuffle null
def series_acf(df, col, lags, min_den=None, den=None, reps=20):
    x = df[['userId', 'dnum', col]].copy()
    x[col] = x[col] - x.groupby('userId')[col].transform('mean')
    base = x.set_index(['userId', 'dnum'])[col]
    def acf(v):
        b = pd.Series(v, index=base.index); out = {}
        for k in lags:
            sh = b.copy(); sh.index = pd.MultiIndex.from_arrays([b.index.get_level_values(0), b.index.get_level_values(1) - k])
            j = pd.concat([b.rename('a'), sh.rename('b')], axis=1, join='inner')
            out[k] = np.corrcoef(j.a, j.b)[0, 1]
        return out
    obs = acf(base.values)
    nulls = []
    for _ in range(reps):
        v = base.groupby(level=0).transform(lambda s: rng.permutation(s.values)).values
        nulls.append(acf(v))
    N = pd.DataFrame(nulls)
    return pd.DataFrame({'acf': pd.Series(obs), 'null_mean': N.mean(), 'null_sd': N.std()})

# full daily grid from first to last active day per user (zeros on inactive days) for activity series
first = d.groupby('userId').dnum.min(); last = d.groupby('userId').dnum.max()
grid = pd.DataFrame({'userId': np.repeat(first.index.values, (last - first + 1).values),
                     'dnum': np.concatenate([np.arange(a, b + 1) for a, b in zip(first.values, last.values)])})
grid = grid.merge(d[['userId', 'dnum', 'songs']], how='left').fillna({'songs': 0})
grid['active'] = (grid.songs > 0).astype(float); grid['log_songs'] = np.log1p(grid.songs)
lags = [1, 2, 3, 6, 7, 8, 14]
print('\nC. Within-user autocorrelation (user-demeaned; null = same days shuffled within user)')
acfs = {}
for col in ['active', 'log_songs']:
    acfs[col] = series_acf(grid, col, lags); print(col); print(acfs[col].round(3).T.to_string())
act = d[d.songs >= 20].copy()
act['ads_per_song_free'] = np.where(act.free_day, act.p_Roll_Advert / act.songs, np.nan)
act['thumbs_down_per_song'] = act.p_Thumbs_Down / act.songs
act['thumbs_up_per_song'] = act.p_Thumbs_Up / act.songs
act['songs_per_session'] = act.songs / act.sessions
act['sec_per_song'] = act.listen_sec / act.songs
for col in ['ads_per_song_free', 'thumbs_down_per_song', 'thumbs_up_per_song', 'songs_per_session', 'sec_per_song']:
    sub = act[act[col].notna()]
    acfs[col] = series_acf(sub, col, [1, 2, 7], reps=10); print(col); print(acfs[col].round(3).T.to_string())
pd.concat(acfs, names=['series', 'lag']).to_csv(OUT / 'persist_acf.csv')

# D. Lagged cross-correlations within user (day t -> day t+1), on consecutive active days with >= 20 songs
print('\nD. Lag-1 cross-correlations (user-demeaned)')
x = act[['userId', 'dnum', 'ads_per_song_free', 'thumbs_down_per_song', 'thumbs_up_per_song']].copy()
x['log_songs'] = np.log1p(act.songs)
for c in ['ads_per_song_free', 'thumbs_down_per_song', 'thumbs_up_per_song', 'log_songs']:
    x[c] = x[c] - x.groupby('userId')[c].transform('mean')
nxt = x.copy(); nxt['dnum'] -= 1
j = x.merge(nxt, on=['userId', 'dnum'], suffixes=('', '_next'))
cc = []
for a in ['ads_per_song_free', 'thumbs_down_per_song', 'thumbs_up_per_song', 'log_songs']:
    for b in ['log_songs_next', 'ads_per_song_free_next', 'thumbs_down_per_song_next']:
        q = j[[a, b]].dropna()
        r, p = stats.pearsonr(q[a], q[b]); cc.append({'today': a, 'tomorrow': b, 'pairs': len(q), 'r': r, 'p': p})
CC = pd.DataFrame(cc); print(CC.round(4).to_string(index=False)); CC.to_csv(OUT / 'persist_cross.csv', index=False)
