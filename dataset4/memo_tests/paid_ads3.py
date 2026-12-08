import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId'])
d=d[d.auth.isin(['Logged In','Cancelled'])&(d.level=='paid')&d.page.isin(['NextSong','Roll Advert'])]
d['ad']=(d.page=='Roll Advert').astype(int); d['song']=1-d.ad
# persistence: odd vs even days, and Oct vs Nov
d['half']=np.where(d.time.dt.day%2==0,'even','odd')
h=d.groupby(['userId','half'])[['ad','song']].sum().unstack()
h=h[(h['song']>=300).all(1)]
lam=d.ad.sum()/d.song.sum()
ra=h['ad']['odd']/h['song']['odd']; rb=h['ad']['even']/h['song']['even']
print('users with 300+ paid songs on odd and even days',len(h),'corr of ad rate odd vs even days %.3f (p %.4f)'%stats.pearsonr(ra,rb))
# same under pure Poisson with each user's own constant rate = global
r=np.random.default_rng(1); sa=r.poisson(lam*h['song']['odd'])/h['song']['odd']; sb=r.poisson(lam*h['song']['even'])/h['song']['even']
print('same corr if every user had the global rate %.3f'%stats.pearsonr(sa,sb)[0])
# session level clumping
s=d.groupby(['userId','sessionId'])[['ad','song']].sum(); s=s[s.song>0]
e=s.song*lam; print('sessions',len(s),'dispersion of ads across sessions given songs %.2f'%(((s.ad-e)**2/e).sum()/(len(s)-1)))
print('share of paid ads in the 5%% of sessions with most ads %.3f'%(s.ad.sort_values(ascending=False).head(int(len(s)*0.05)).sum()/s.ad.sum()))
# within a session, after a first ad, is the next ad sooner? rate per song after first ad vs before
d=d.sort_values(['userId','time'],kind='stable')
d['cum_ad']=d.groupby(['userId','sessionId']).ad.cumsum()-d.ad
g=d.groupby(d.cum_ad.clip(upper=3)).agg(songs=('song','sum'),ads=('ad','sum')); g['per_100']=(g.ads/g.songs*100).round(3); print('paid ad rate by ads already seen in the session'); print(g.to_string())
