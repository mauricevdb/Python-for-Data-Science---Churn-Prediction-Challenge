# Ad features from Masson's insights: personal ad proneness (persistent per user), ad bursts, plan-split ads, forecast of ads in the next 10 days
import pandas as pd, numpy as np, time
t0=time.time()
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId'])
d=d[d.auth.isin(['Logged In','Cancelled'])&d.page.isin(['NextSong','Roll Advert'])]
d=pd.DataFrame({'u':d.userId.astype(np.int64).values,'t':d.time.values,'ad':(d.page=='Roll Advert').values,'paid':(d.level=='paid').values,'s':d.sessionId.values})
d=d.sort_values(['u','t'],kind='stable').reset_index(drop=True)
same=(d.u.values[1:]==d.u.values[:-1])&(d.s.values[1:]==d.s.values[:-1])
d['prev_ad']=np.r_[False,same&d.ad.values[:-1]]
d['song']=~d.ad
print('events',len(d),round(time.time()-t0),flush=True)
# side check: is ad proneness persistent for free users too? odd vs even days
for lv,name in [(True,'paid'),(False,'free')]:
    x=d[d.paid==lv]; day=pd.to_datetime(x.t).dt.day%2
    g=x.groupby([x.u,day])[['ad','song']].sum().unstack(); g=g[(g['song']>=300).all(1)]
    ra=g['ad'][0]/g['song'][0]; rb=g['ad'][1]/g['song'][1]
    print(name,'users',len(g),'odd/even ad-rate corr %.3f'%np.corrcoef(ra,rb)[0,1],flush=True)
def eb(x,n):
    # H1 fix: weighted variance noise term is m / mean(n[ok]), not m * mean(1 / n[ok]).
    m=x.sum()/n.sum(); ok=n>=100; r=x[ok]/n[ok]
    vt=max(np.average((r-m)**2,weights=n[ok])-m/np.mean(n[ok]),1e-12)
    a=m*m/vt; b=m/vt; return (x+a)/(n+b), m, a, b
def feats(ids,T):
    T=np.datetime64(T); ids_i=ids.astype(np.int64)
    L=d[d.t<T]; W=L[L.t>=T-np.timedelta64(20,'D')]; W7=L[L.t>=T-np.timedelta64(7,'D')]
    f=pd.DataFrame(index=ids_i)
    out={}
    for lv,nm in [(True,'paid'),(False,'free')]:
        g=L[L.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0)
        r,m,a,b=eb(g.ad.values.astype(float),g.song.values.astype(float)); out[nm]=(g,m)
        f[f'M_eb_ad_rate_{nm}']=r*100
    for w,X in [('life',L),('20d',W)]:
        exp=0; obs=0
        for lv,nm in [(True,'paid'),(False,'free')]:
            g=X[X.paid==lv].groupby('u')[['ad','song']].sum().reindex(ids_i).fillna(0)
            exp=exp+g.song.values*out[nm][1]; obs=obs+g.ad.values
        f[f'M_excess_ads_{w}']=(obs-exp)/np.sqrt(exp+1)
    last=L.groupby('u').agg(paid=('paid','last'),s=('s','last')).reindex(ids_i)
    sp7=W7.groupby('u').song.sum().reindex(ids_i).fillna(0)/7
    rate_now=np.where(last.paid.fillna(False).astype(bool),f.M_eb_ad_rate_paid,f.M_eb_ad_rate_free)/100
    f['M_exp_ads_next10d']=rate_now*sp7.values*10
    # bursts in the last 20 days
    sa=W.groupby(['u','s']).ad.sum()
    g=sa.groupby(level=0)
    f['M_sessions_2plus_ads_20d']=g.apply(lambda v:(v>=2).sum()).reindex(ids_i).fillna(0).values
    f['M_max_ads_session_20d']=g.max().reindex(ids_i).fillna(0).values
    ads20=W.groupby('u').ad.sum().reindex(ids_i).fillna(0)
    burst=sa[sa>=2].groupby(level=0).sum().reindex(ids_i).fillna(0)
    f['M_burst_share_20d']=(burst/ads20.replace(0,np.nan)).values
    aa=W[W.ad&W.prev_ad].groupby('u').size().reindex(ids_i).fillna(0)
    f['M_ad_after_ad_share_20d']=(aa/ads20.replace(0,np.nan)).values
    ls=L.merge(last.s.rename('ls').reset_index(),on='u'); ls=ls[ls.s==ls.ls]
    f['M_ads_last_session']=ls.groupby('u').ad.sum().reindex(ids_i).fillna(0).values
    for w,X in [('7d',W7),('20d',W)]:
        for lv,nm in [(True,'paid'),(False,'free')]:
            f[f'M_{nm}_ads_{w}']=X[X.ad&(X.paid==lv)].groupby('u').size().reindex(ids_i).fillna(0).values
    f.index=ids; return f
def build(df):
    out=[]
    for t,g in df.groupby('cutoff'):
        f=feats(g.index.values,t); f['cutoff']=t; out.append(f); print(pd.Timestamp(t).date(),round(time.time()-t0),flush=True)
    return pd.concat(out)
tab=pd.read_parquet('tab_e5x.parquet'); val=pd.read_parquet('val_e5x.parquet')
ft=build(tab); fv=build(val)
ft.to_parquet('m_tab.parquet'); fv.to_parquet('m_val.parquet')
print(ft.describe().T[['mean','std','min','max']].round(3).to_string()); print('done')
