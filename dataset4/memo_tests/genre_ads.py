# Dec 10 analyses: are ads more likely right after songs by certain artists or genres? (The logs have no album field.)
# Also builds genre_daily.parquet (per-user daily plays by genre) for the genre family of q35_tickets.py.
# Needs the local Wikidata genre files in genres/ (codes.txt, keys.json, variants.json; see wd2.js). Usage: python genre_ads.py
import os, json, numpy as np, pandas as pd, pyarrow.parquet as pq, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('OUT_DIR', HERE))
RAW = Path(os.environ.get('RAW_DIR', HERE.parent.parent / 'baseline'))
GEN = HERE / 'genres'
for req in ('codes.txt', 'keys.json', 'variants.json'):
    if not (GEN / req).exists():
        raise FileNotFoundError(f'Missing local browser/export artifact: genres/{req} (see wd2.js and README.md)')
from scipy import stats
t0 = time.time()
t = pq.read_table(RAW / 'train.parquet', columns=['userId', 'sessionId', 'ts', 'page', 'artist', 'level', 'time'],
                  read_dictionary=['userId', 'page', 'artist', 'level'])
d = t.to_pandas(); del t
d = d.sort_values(['userId', 'ts'], kind='stable').reset_index(drop=True)
same = (d.userId.values[1:] == d.userId.values[:-1]) & (d.sessionId.values[1:] == d.sessionId.values[:-1])
nxt = np.r_[d.page.values[1:].astype(object), None]; nxt[:-1][~same] = 'END'
prv = np.r_[None, d.page.values[:-1].astype(object)]; prv[1:][~same] = 'START'
print('loaded', len(d), f'{time.time()-t0:.0f}s', flush=True)
# what precedes an ad
ad = d.page.values == 'Roll Advert'
print('page before an ad (share of ads):', pd.Series(prv[ad]).value_counts(normalize=True).head(6).round(3).to_dict())
# genre map
codes = open(GEN / 'codes.txt').read().strip(); keys = json.load(open(GEN / 'keys.json')); v = json.load(open(GEN / 'variants.json'))
raw2 = {}
for k, c in zip(keys, codes):
    if c != '.' and v[k] not in raw2: raw2[v[k]] = c
NAMES = {'R': 'Rock', 'P': 'Pop', 'E': 'Electronic', 'H': 'Hip hop', 'S': 'R&B, soul, funk', 'C': 'Country', 'M': 'Metal', 'K': 'Punk, emo',
         'J': 'Jazz, blues', 'X': 'Classical, score', 'G': 'Reggae, ska', 'L': 'Latin', 'F': 'Folk, singer-songwriter', 'O': 'Other'}
song = d.page.values == 'NextSong'
s = pd.DataFrame({'userId': d.userId.values[song], 'artist': d.artist.values[song], 'level': d.level.values[song],
                  'ad_next': nxt[song] == 'Roll Advert', 'end_next': nxt[song] == 'END', 'time': d.time.values[song]})
s['genre'] = s.artist.astype(object).map(raw2).fillna('unknown')
print('songs', len(s), 'ad next overall free %.4f paid %.4f' % tuple(s.groupby('level').ad_next.mean().reindex(['free', 'paid']).values), flush=True)
out = {}
for lv in ('free', 'paid'):
    x = s[s.level == lv]
    # genres
    g = x.groupby('genre').ad_next.agg(['sum', 'size']); g['rate_%'] = 100 * g['sum'] / g['size']
    g = g[g['size'] >= 2000].sort_values('size', ascending=False)
    chi = stats.chi2_contingency(np.c_[g['sum'], g['size'] - g['sum']])
    g['z'] = (g['sum'] - g['size'] * x.ad_next.mean()) / np.sqrt(g['size'] * x.ad_next.mean() * (1 - x.ad_next.mean()))
    print(f'\n{lv}: ad right after a song, by genre (genres with >= 2,000 plays); chi2 p = {chi[1]:.3f}')
    print(g.rename(index=lambda c: NAMES.get(c, c)).round(3).to_string())
    # artists: top 100 by plays
    a = x.groupby('artist', observed=True).ad_next.agg(['sum', 'size']).sort_values('size', ascending=False).head(100)
    chi_a = stats.chi2_contingency(np.c_[a['sum'], a['size'] - a['sum']])
    p0 = x.ad_next.mean(); a['z'] = (a['sum'] - a['size'] * p0) / np.sqrt(a['size'] * p0 * (1 - p0))
    pz = 2 * stats.norm.sf(np.abs(a.z)); holm = np.minimum(1, np.sort(pz) * (len(pz) - np.arange(len(pz))))
    holm = np.maximum.accumulate(holm)
    print(f'{lv}: top 100 artists, chi2 p = {chi_a[1]:.3f}; largest |z| {np.abs(a.z).max():.2f}; smallest Holm-adjusted p {holm.min():.3f}; '
          f'artist rates range {100*(a["sum"]/a["size"]).min():.2f}% to {100*(a["sum"]/a["size"]).max():.2f}% (mean {100*p0:.2f}%)')
    out[lv] = {'genre_chi2_p': float(chi[1]), 'artist_chi2_p': float(chi_a[1]), 'max_abs_z': float(np.abs(a.z).max()), 'min_holm_p': float(holm.min())}
json.dump(out, open(OUT / 'artist_genre_ads.json', 'w'), indent=1)
# daily per-user genre plays for the genre-share feature test
s['day'] = pd.to_datetime(s.time).dt.normalize()
s['gk'] = s.genre.where(s.genre.isin(['R', 'P', 'E', 'H', 'C']), np.where(s.genre == 'unknown', 'U', 'O'))
gd = s.groupby(['userId', 'day', 'gk'], observed=True).size().unstack('gk', fill_value=0).reset_index()
gd.columns = [str(c) for c in gd.columns]; gd['userId'] = gd.userId.astype(str)
gd.to_parquet(OUT / 'genre_daily.parquet'); print('genre_daily', gd.shape, f'{time.time()-t0:.0f}s')
