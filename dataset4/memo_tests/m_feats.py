"""Ad proneness features (Masson's insight, Dec 8): a user's personal ad rate per song is persistent
(odd vs even days corr 0.49 paid, 0.68 free), and every ad is a cancel ticket. Empirical-Bayes
(gamma-Poisson) shrinkage of each user's lifetime ad rate per plan, excess ads against the plan
average, and a forecast of ads in the next 10 days.

Audit fixes (H1 & H2):
- H1 (EB variance): E[sum n_i (r_i - m)^2 / sum n_i] = Var(lambda) + m / mean(n), NOT m * mean(1/n).
  Pass legacy_eb=True only to reproduce the Dec 8 v30/v31 formula exactly.
- H2 (zero transduction): call fit_prior(d, train_ids, T) on training users only and pass `params`
  to prone(d, eval_ids, T, params=params).
"""
import pandas as pd, numpy as np
def load(path):
    d=pd.read_parquet(path,columns=['userId','time','page','auth','level'])
    d=d[d.auth.isin(['Logged In','Cancelled'])&d.page.isin(['NextSong','Roll Advert'])]
    d=pd.DataFrame({'u':d.userId.astype(np.int64).values,'t':d.time.values,'ad':(d.page=='Roll Advert').values,'paid':(d.level=='paid').values})
    d=d.sort_values(['u','t'],kind='stable').reset_index(drop=True); d['song']=~d.ad; return d
def fit_eb(x, n, legacy_eb=False):
    x=np.asarray(x,dtype=float); n=np.asarray(n,dtype=float)
    n_sum=float(n.sum())
    m=float(x.sum()/n_sum) if n_sum>0 else 0.0
    if m<=0: return 0.0, 0.0, 1.0
    ok=n>=100
    if ok.sum()<2: ok=n>0
    if ok.sum()<2:
        vt=1e-12
    else:
        r=x[ok]/n[ok]
        noise=float(m*np.mean(1.0/n[ok])) if legacy_eb else float(m/np.mean(n[ok]))
        vt=max(float(np.average((r-m)**2,weights=n[ok]))-noise,1e-12)
    a=m*m/vt; b=m/vt; return m, a, b
def eb(x, n, params=None, legacy_eb=False):
    m, a, b = fit_eb(x, n, legacy_eb=legacy_eb) if params is None else params
    return (x+a)/(n+b), m
def fit_prior(d, ids, T, legacy_eb=False):
    T=np.datetime64(T); ids_i=np.asarray(ids).astype(np.int64)
    L=d[d.t<T]; params={}
    for lv in (True, False):
        g=L[L.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0)
        params[lv]=fit_eb(g.ad.values.astype(float),g.song.values.astype(float),legacy_eb=legacy_eb)
    return params
def prone(d, ids, T, params=None, legacy_eb=False):
    T=np.datetime64(T); ids_i=np.asarray(ids).astype(np.int64)
    L=d[d.t<T]; W=L[L.t>=T-np.timedelta64(20,'D')]; W7=L[L.t>=T-np.timedelta64(7,'D')]
    f=pd.DataFrame(index=ids_i); M={}
    for lv,nm in [(True,'paid'),(False,'free')]:
        g=L[L.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0)
        p_lv=None if params is None else params[lv]
        r,m=eb(g.ad.values.astype(float),g.song.values.astype(float),params=p_lv,legacy_eb=legacy_eb)
        M[lv]=m; f[f'M_eb_ad_rate_{nm}']=r*100
    for w,X in [('life',L),('20d',W)]:
        exp=0; obs=0
        for lv in (True,False):
            g=X[X.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0); exp=exp+g.song.values*M[lv]; obs=obs+g.ad.values
        f[f'M_excess_ads_{w}']=(obs-exp)/np.sqrt(exp+1)
    last=L.groupby('u').paid.last().reindex(ids_i).fillna(False).astype(bool)
    sp7=W7.groupby('u').song.sum().reindex(ids_i).fillna(0)/7
    f['M_exp_ads_next10d']=np.where(last,f.M_eb_ad_rate_paid,f.M_eb_ad_rate_free)/100*sp7.values*10
    f.index=list(ids); return f
PRONE=['M_eb_ad_rate_paid','M_eb_ad_rate_free','M_excess_ads_life','M_excess_ads_20d','M_exp_ads_next10d']
