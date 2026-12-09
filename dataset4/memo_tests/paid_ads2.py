import pandas as pd, numpy as np
from scipy import stats
import statsmodels.api as sm
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId'])
d=d[d.auth.isin(['Logged In','Cancelled'])].sort_values(['userId','time'],kind='stable').reset_index(drop=True)
d['page']=d.page.astype('category'); d['level']=d.level.astype('category')
same=(d.userId==d.userId.shift())&(d.sessionId==d.sessionId.shift())
d['prev']=d.page.shift().where(same)
pa=d[(d.level=='paid')&(d.page=='Roll Advert')]; fa=d[(d.level=='free')&(d.page=='Roll Advert')]
print('page right before a paid ad:', pa.prev.value_counts(normalize=True).round(3).head(8).to_dict())
print('page right before a free ad:', fa.prev.value_counts(normalize=True).round(3).head(8).to_dict())
nxt=d.page.shift(-1).where((d.userId==d.userId.shift(-1))&(d.sessionId==d.sessionId.shift(-1)))
print('page right after a paid ad:', nxt[pa.index].value_counts(normalize=True).round(3).head(8).to_dict())
print('page right after a free ad:', nxt[fa.index].value_counts(normalize=True).round(3).head(8).to_dict())
# plan changes per user
lc=(d.level!=d.level.shift())&(d.userId==d.userId.shift())
pc=lc.groupby(d.userId).sum().rename('plan_changes')
pu=pd.read_parquet('paid_users.parquet') if False else None
p=d[d.level=='paid']
pu=pd.DataFrame({'songs':(p.page=='NextSong').groupby(p.userId).sum(),'ads':(p.page=='Roll Advert').groupby(p.userId).sum()})
pu=pu[pu.songs>0].join(pc)
k=int(len(pu)*0.05); hi=pu.sort_values('ads',ascending=False).index[:k]; pu['top']=pu.index.isin(hi)
pu['rate']=pu.ads/pu.songs*100
print(pu.groupby('top')[['songs','ads','rate','plan_changes']].agg(['median','mean']).round(3).to_string())
lam=pu.ads.sum()/pu.songs.sum()
m=sm.GLM(pu.ads,sm.add_constant(pu[['plan_changes']]),family=sm.families.Poisson(),offset=np.log(pu.songs)).fit()
print('Poisson: ads ~ plan changes, offset log songs', m.params.round(4).to_dict(), m.pvalues.round(4).to_dict())
g=pu.groupby(pu.plan_changes.clip(upper=4)).agg(users=('ads','size'),songs=('songs','sum'),ads=('ads','sum')); g['ads_per_100_songs']=(g.ads/g.songs*100).round(3); print(g.to_string())
# dispersion within plan-change groups
for c,gg in pu.groupby(pu.plan_changes.clip(upper=2)):
    l=gg.ads.sum()/gg.songs.sum(); e=gg.songs*l; print('plan changes',c,'dispersion %.2f'%(((gg.ads-e)**2/e).sum()/(len(gg)-1)))
# heaviest: top 20 users by ad rate with 1000+ paid songs
print(pu[pu.songs>=1000].sort_values('rate',ascending=False).head(8).to_string())
u=pd.read_parquet('../../baseline/train.parquet',columns=['userId','gender','userAgent','location']).drop_duplicates('userId').set_index('userId')
u['os']=u.userAgent.str.extract(r'\(([^;)]+)')[0]; u['state']=u.location.str.split(', ').str[-1].str.split('-').str[0]
pu=pu.join(u[['gender','os','state']])
for c in ['gender','os','state']:
    t=pd.crosstab(pu[c],pu.top); print(c,'chi2 p %.3f'%stats.chi2_contingency(t)[1])
pu.to_parquet('paid_users.parquet')
