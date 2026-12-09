import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level','sessionId','itemInSession','registration','gender'])
d=d[d.auth.isin(['Logged In','Cancelled'])&(d.level=='paid')&d.page.isin(['NextSong','Roll Advert'])]
d['ad']=(d.page=='Roll Advert').astype(int); d['song']=1-d.ad
b=pd.cut(d.itemInSession,[-1,10,50,100,200,400,1e9])
g=d.groupby(b,observed=True).agg(songs=('song','sum'),ads=('ad','sum')); g['per_100']=(g.ads/g.songs*100).round(3); print('paid ad rate by position in session'); print(g.to_string())
u=d.groupby('userId').agg(songs=('song','sum'),ads=('ad','sum'),sess=('sessionId','nunique'),reg=('registration','first'),first=('time','min'))
u=u[u.songs>=300]; u['rate']=u.ads/u.songs*100; u['songs_per_session']=u.songs/u.sess
u['account_age_d']=(u['first']-pd.to_datetime(u.reg)).dt.days
for c in ['songs_per_session','songs','account_age_d']:
    print(c,'spearman with ad rate %.3f (p %.4f)'%stats.spearmanr(u[c],u.rate))
q=pd.qcut(u.songs_per_session,5); print(u.groupby(q,observed=True).rate.mean().round(3).to_string())
# churn link: do ad-heavy paid users churn more (given songs)?
c=pd.read_parquet('../../baseline/train.parquet',columns=['userId','page']); ch=set(c.loc[c.page=='Cancellation Confirmation','userId'])
u['churner']=u.index.isin(ch); qq=pd.qcut(u.rate.rank(method='first'),5,labels=False)
print('churn share by paid ad-rate quintile', u.groupby(qq).churner.mean().round(3).to_dict())
import statsmodels.api as sm
m=sm.Logit(u.churner.astype(int),sm.add_constant(np.column_stack([np.log(u.songs),u.rate]))).fit(disp=0); print('churn ~ log songs + ad rate: coef %.3f p %.4f'%(m.params.iloc[2],m.pvalues.iloc[2]))
