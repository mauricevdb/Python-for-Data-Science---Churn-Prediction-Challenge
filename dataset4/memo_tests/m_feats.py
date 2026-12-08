"""Ad proneness features (Masson's insight, Dec 8): a user's personal ad rate per song is persistent (odd vs even days corr 0.49 paid, 0.68 free),
and every ad is a cancel ticket. Empirical-Bayes (gamma-Poisson) shrinkage of each user's lifetime ad rate per plan, excess ads against the plan
average, and a forecast of ads in the next 10 days."""
import pandas as pd, numpy as np
def load(path):
    d=pd.read_parquet(path,columns=['userId','time','page','auth','level'])
    d=d[d.auth.isin(['Logged In','Cancelled'])&d.page.isin(['NextSong','Roll Advert'])]
    d=pd.DataFrame({'u':d.userId.astype(np.int64).values,'t':d.time.values,'ad':(d.page=='Roll Advert').values,'paid':(d.level=='paid').values})
    d=d.sort_values(['u','t'],kind='stable').reset_index(drop=True); d['song']=~d.ad; return d
def eb(x,n):
    m=x.sum()/n.sum(); ok=n>=100; r=x[ok]/n[ok]
    vt=max(np.average((r-m)**2,weights=n[ok])-m*np.mean(1/n[ok]),1e-12)
    a=m*m/vt; b=m/vt; return (x+a)/(n+b), m
def prone(d,ids,T):
    T=np.datetime64(T); ids_i=np.asarray(ids).astype(np.int64)
    L=d[d.t<T]; W=L[L.t>=T-np.timedelta64(20,'D')]; W7=L[L.t>=T-np.timedelta64(7,'D')]
    f=pd.DataFrame(index=ids_i); M={}
    for lv,nm in [(True,'paid'),(False,'free')]:
        g=L[L.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0)
        r,m=eb(g.ad.values.astype(float),g.song.values.astype(float)); M[lv]=m; f[f'M_eb_ad_rate_{nm}']=r*100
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
