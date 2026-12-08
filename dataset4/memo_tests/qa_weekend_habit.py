import pandas as pd, numpy as np
from scipy import stats
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','sessionId','level'])
d=d[d.auth.isin(['Logged In','Cancelled'])].sort_values(['userId','time'],kind='stable').reset_index(drop=True)
d['wd']=d.time.dt.dayofweek; d['wkend']=d.wd>=5; d['hour']=d.time.dt.hour; d['day']=d.time.dt.floor('D')
d=d[d.day<'2018-11-20']
canc=d[d.page=='Cancellation Confirmation']
churned=set(canc.userId)
print('== 1b. weekend habit split-half')
d['week']=d.day.dt.isocalendar().week.astype(int)
ad=d.groupby(['userId','day']).size().reset_index(name='n'); ad['wk']=ad.day.dt.dayofweek>=5; ad['week']=ad.day.dt.isocalendar().week.astype(int)
ad['half']=ad.week%2
g=ad.groupby(['userId','half']).agg(days=('n','size'),wkdays=('wk','sum'),clicks=('n','sum'),wkclicks=('n',lambda s: 0)).reset_index()
g['wk_share']=g.wkdays/g.days
pv=g.pivot(index='userId',columns='half',values=['wk_share','days'])
ok=(pv['days'][0]>=6)&(pv['days'][1]>=6)
print('users with 6+ active days in both halves',int(ok.sum()),'split-half corr of weekend-day share',round(np.corrcoef(pv['wk_share'][0][ok],pv['wk_share'][1][ok])[0,1],3))
churned=set(canc.userId)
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
