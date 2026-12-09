import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level'])
d=d[d.auth.isin(['Logged In','Cancelled'])]; d=d[d.time<'2018-11-20']; d['hour']=d.time.dt.hour
p=d[d.level=='paid']
songs=p[p.page=='NextSong'].groupby('hour').size(); ads=p[p.page=='Roll Advert'].groupby('hour').size()
r=(ads/songs*100); print('paid ads per 100 songs by hour', r.round(3).to_dict())
exp=songs/songs.sum()*ads.sum(); chi=((ads-exp)**2/exp).sum(); print('chi2 vs songs',round(chi,1),'p',round(1-stats.chi2.cdf(chi,23),4))
# concentration in users
pu=p.groupby('userId').agg(songs=('page',lambda s:(s=='NextSong').sum()),ads=('page',lambda s:(s=='Roll Advert').sum()))
pu=pu[pu.songs>0]; pu['rate']=pu.ads/pu.songs*100
print('paid users',len(pu),'with any ad',(pu.ads>0).mean().round(3),'top 5% users share of paid ads',round(pu.ads.sort_values(ascending=False).head(int(len(pu)*0.05)).sum()/pu.ads.sum(),3))
lam=pu.ads.sum()/pu.songs.sum(); print('overall paid ad rate per 100 songs',round(lam*100,3),'var/mean of user ad counts vs Poisson',round((pu.ads.var()/ (pu.songs*lam).mean()),2))
# ads in paid level around plan changes: is the ad in the same session as an Upgrade/Submit Downgrade?
d2=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId'])
d2=d2[d2.auth.isin(['Logged In','Cancelled'])]
ses_lv=d2.groupby(['userId','sessionId'])['level'].nunique()
d2=d2.join(ses_lv.rename('nlev'),on=['userId','sessionId'])
pa=d2[(d2.level=='paid')&(d2.page=='Roll Advert')]
print('paid ads in sessions where level changes',round((pa.nlev>1).mean(),3),'of',len(pa))
pa['hour']=pa.time.dt.hour
for lab,g in pa.groupby(pa.nlev>1):
    print('level-change session' if lab else 'stable session', g.groupby('hour').size().reindex([2,8,14,19,22]).to_dict())
