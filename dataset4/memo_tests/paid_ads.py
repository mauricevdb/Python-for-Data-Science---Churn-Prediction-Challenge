import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId','gender','userAgent','location','registration'])
d=d[d.auth.isin(['Logged In','Cancelled'])].sort_values(['userId','time'],kind='stable').reset_index(drop=True)
p=d[d.level=='paid']
pu=p.groupby('userId').agg(songs=('page',lambda s:(s=='NextSong').sum()),ads=('page',lambda s:(s=='Roll Advert').sum()))
pu=pu[pu.songs>0]; lam=pu.ads.sum()/pu.songs.sum(); pu['exp']=pu.songs*lam
top=lambda a:np.sort(a)[::-1][:int(len(a)*0.05)].sum()/a.sum()
print('paid users',len(pu),'ads',pu.ads.sum(),'rate per 100 songs %.3f'%(lam*100))
print('top 5%% users share of paid ads %.3f | of paid songs %.3f'%(top(pu.ads.values),top(pu.songs.values)))
r=np.random.default_rng(0); sims=[top(r.poisson(pu.exp.values)) for _ in range(200)]
print('if every paid user had the same ad rate per song: top 5%% share %.3f (range %.3f-%.3f)'%(np.mean(sims),np.min(sims),np.max(sims)))
disp=((pu.ads-pu.exp)**2/pu.exp).sum()/(len(pu)-1); print('dispersion given songs (1 = Poisson) %.2f'%disp)
print('ads per user distribution',pu.ads.value_counts().sort_index().head(12).to_dict())
# who are the top 5%?
k=int(len(pu)*0.05); hi=pu.sort_values('ads',ascending=False).index[:k]
pu['top']=pu.index.isin(hi)
# plan history per user
ch=d.groupby('userId')['level'].apply(lambda s:(s!=s.shift()).sum()-1).rename('plan_changes')
first_level=d.groupby('userId')['level'].first().rename('first_level')
pu=pu.join(ch).join(first_level)
# ads right after an upgrade: time since last Submit Upgrade for each paid song/ad
d['up_t']=d.time.where(d.page=='Submit Upgrade'); d['up_t']=d.groupby('userId').up_t.ffill()
d['dn_t']=d.time.where(d.page=='Submit Downgrade'); d['dn_next']=d.groupby('userId').dn_t.bfill()
pp=d[(d.level=='paid')&d.page.isin(['NextSong','Roll Advert'])].copy()
pp['since_up_h']=(pp.time-pp.up_t).dt.total_seconds()/3600
pp['to_dn_h']=(pp.dn_next-pp.time).dt.total_seconds()/3600
bins=[-1,1,6,24,24*7,1e9]; labs=['<1h','1-6h','6-24h','1-7d','>7d']
pp['b_up']=pd.cut(pp.since_up_h,bins,labels=labs); pp['b_dn']=pd.cut(pp.to_dn_h,bins,labels=labs)
for col,name in [('b_up','time since upgrade'),('b_dn','time until next downgrade')]:
    g=pp.groupby(col,observed=False).page.agg(songs=lambda s:(s=='NextSong').sum(),ads=lambda s:(s=='Roll Advert').sum())
    g.loc['none']=[(pp[col].isna()&(pp.page=='NextSong')).sum(),(pp[col].isna()&(pp.page=='Roll Advert')).sum()]
    g['ads_per_100_songs']=(g.ads/g.songs*100).round(3); print(name); print(g.to_string())
# session position: ads early in session?
pu['os']=d.groupby('userId').userAgent.first().str.extract(r'\(([^;)]+)')[0].reindex(pu.index)
pu['gender']=d.groupby('userId').gender.first().reindex(pu.index)
pu['state']=d.groupby('userId').location.first().str.split(', ').str[-1].str.split('-').str[0].reindex(pu.index)
pu['rate']=pu.ads/pu.songs*100
print('top 5% vs rest:')
print(pu.groupby('top')[['songs','ads','rate','plan_changes']].median().round(3).to_string())
print(pu.groupby('top')[['songs','ads','rate','plan_changes']].mean().round(3).to_string())
print('first level free share', pu.groupby('top').first_level.apply(lambda s:(s=='free').mean()).round(3).to_dict())
for c in ['gender','os']:
    t=pd.crosstab(pu[c],pu.top); print(c, 'chi2 p %.3f'%stats.chi2_contingency(t)[1]); print((t/t.sum()).round(3).head(6).to_string())
t=pd.crosstab(pu.state,pu.top); print('state chi2 p %.3f'%stats.chi2_contingency(t)[1])
# rate per song: correlation with plan changes given songs
import statsmodels.api as sm
m=sm.GLM(pu.ads,sm.add_constant(pu[['plan_changes']].assign(first_free=(pu.first_level=='free').astype(int))),family=sm.families.Poisson(),offset=np.log(pu.songs)).fit()
print(m.summary2().tables[1][['Coef.','P>|z|']].round(4).to_string())
pu.to_parquet('paid_users.parquet')
