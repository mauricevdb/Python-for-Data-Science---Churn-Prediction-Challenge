import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','sessionId','level'])
d=d[d.auth.isin(['Logged In','Cancelled'])].sort_values(['userId','time'],kind='stable').reset_index(drop=True)
d['wd']=d.time.dt.dayofweek; d['wkend']=d.wd>=5; d['hour']=d.time.dt.hour; d['day']=d.time.dt.floor('D')
d=d[d.day<'2018-11-20']
canc=d[d.page=='Cancellation Confirmation']
print('== 1. weekend')
# cancels per 1000 clicks weekday vs weekend
for nm,g in d.groupby('wkend'):
    print('weekend' if nm else 'weekday','clicks',len(g),'cancels',(g.page=='Cancellation Confirmation').sum(),'per 1e5 clicks',round((g.page=='Cancellation Confirmation').mean()*1e5,2))
# per-day cancels per 1000 active users, weekend vs weekday, first vs second half
day=d.groupby('day').agg(users=('userId','nunique'),clicks=('page','size'),canc=('page',lambda s:(s=='Cancellation Confirmation').sum()))
day['wkend']=day.index.dayofweek>=5; day['half']=np.where(day.index<'2018-10-26','Oct 1-25','Oct 26-Nov 19')
day['c_per_1000_users']=day.canc/day.users*1000; day['c_per_1e5_clicks']=day.canc/day.clicks*1e5
print(day.groupby(['half','wkend'])[['canc','users','c_per_1000_users','c_per_1e5_clicks']].agg(['mean','std']).round(2).to_string())
# coefficient of variation of daily cancels: weekend vs weekday, after dividing by clicks
for w in [False,True]:
    s=day[day.wkend==w]; print('weekend' if w else 'weekday','cv of cancels',round(s.canc.std()/s.canc.mean(),3),'cv of cancels/clicks',round(s.c_per_1e5_clicks.std()/s.c_per_1e5_clicks.mean(),3),'Poisson cv expected',round(1/np.sqrt(s.canc.mean()),3))
# trend: regress daily cancels on day index separately
for w in [False,True]:
    s=day[day.wkend==w]; x=(s.index-s.index[0]).days
    print('weekend' if w else 'weekday','slope cancels/day',round(np.polyfit(x,s.canc,1)[0],3),'slope clicks/day',round(np.polyfit(x,s.clicks,1)[0],1),'slope cancel rate per 1e5 clicks',round(np.polyfit(x,s.c_per_1e5_clicks,1)[0],4))
# per-user weekend share of clicks: dispersion vs binomial
u=d.groupby('userId').agg(n=('page','size'),wk=('wkend','sum'))
u=u[u.n>=200]; p=u.wk.sum()/u.n.sum(); share=u.wk/u.n
exp_sd=np.sqrt((p*(1-p)/u.n).mean())
print('users',len(u),'weekend share mean',round(p,3),'sd across users',round(share.std(),4),'binomial sd',round(exp_sd,4))
churned=set(canc.userId)
u['ch']=u.index.isin(churned)
print('weekend share churners vs stayers',round(share[u.ch].mean(),4),round(share[~u.ch].mean(),4),'AUC',round(__import__('sklearn.metrics',fromlist=['roc_auc_score']).roc_auc_score(u.ch,share),3))
print('== 2. logout vs open sessions')
ses=d.groupby(['userId','sessionId']).agg(last_page=('page','last'),n=('page','size'),has_logout=('page',lambda s:(s=='Logout').any()))
ses['ends_logout']=ses.last_page=='Logout'
uu=ses.groupby('userId').agg(sessions=('n','size'),clicks=('n','sum'),logout_share=('has_logout','mean'),end_share=('ends_logout','mean'))
uu=uu[uu.sessions>=10]; uu['ch']=uu.index.isin(churned)
print('users',len(uu),'logout share mean',round(uu.logout_share.mean(),3),'sd',round(uu.logout_share.std(),3))
from sklearn.metrics import roc_auc_score
print('AUC logout share',round(roc_auc_score(uu.ch,uu.logout_share),3),'churners',round(uu[uu.ch].logout_share.mean(),3),'stayers',round(uu[~uu.ch].logout_share.mean(),3))
# binomial dispersion check
pp=(uu.logout_share*uu.sessions).sum()/uu.sessions.sum(); print('binomial sd',round(np.sqrt((pp*(1-pp)/uu.sessions).mean()),4))
# given activity: logistic on log clicks + logout share
import statsmodels.api as sm
X=sm.add_constant(np.column_stack([np.log(uu.clicks),np.log(uu.sessions),uu.logout_share])); m=sm.Logit(uu.ch.astype(int),X).fit(disp=0); print('logout share coef p given activity',round(m.pvalues.iloc[3],3),'coef',round(m.params.iloc[3],3))
# what happens after Logout: next event Home/Login (logged-out not in train) -> next logged-in session gap
print('== 3. hourly ads paid, errors free')
for plan,page in [('paid','Roll Advert'),('free','Error'),('paid','Error'),('free','Roll Advert')]:
    s=d[d.level==plan]; tot=s.groupby('hour').size(); k=s[s.page==page].groupby('hour').size().reindex(range(24),fill_value=0)
    exp=tot/tot.sum()*k.sum(); chi=((k-exp)**2/exp).sum(); pv=1-stats.chi2.cdf(chi,23)
    print(plan,page,'total',int(k.sum()),'chi2',round(chi,1),'p',round(pv,3),'peak hour',int((k/exp).idxmax()),'index',round((k/exp).max(),2),'count at peak',int(k[(k/exp).idxmax()]))
print('== 4. path to Upgrade')
d['nxt']=d.groupby('userId').page.shift(-1); d['nxt_ses']=d.groupby('userId').sessionId.shift(-1)
f=d[(d.level=='free')&(d.nxt_ses==d.sessionId)]
for tgt in ['Upgrade','Submit Upgrade']:
    t=f.groupby('page').agg(visits=('nxt','size'),hits=('nxt',lambda s:(s==tgt).sum())); t['per_1000']=t.hits/t.visits*1000
    print(tgt); print(t.sort_values('per_1000',ascending=False).head(10).round(2).to_string())
pre=f[f.nxt=='Submit Upgrade'].page.value_counts(normalize=True).round(3); print('page right before Submit Upgrade',pre.head(5).to_dict())
pre=f[f.nxt=='Upgrade'].page.value_counts(normalize=True).round(3); print('page right before Upgrade',pre.head(8).to_dict())
d.to_parquet('ev.parquet')
