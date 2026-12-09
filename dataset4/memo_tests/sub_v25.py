# v25/v26: add the literature feature E (NBD expected active days in the next 10 days, Fader-Hardie gamma-Poisson shrinkage of the lifetime active-day rate) to the final members
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
from run import *
from lit_build import cube, nbd_fit, DAY0
from sklearn.ensemble import RandomForestClassifier
def e_feature(daily, df, cutoffs):
    users,ui,C=cube(daily); E=C['events']
    first_k=((daily.groupby('userId').day.min().reindex(users)-DAY0).dt.days).values
    out=pd.Series(np.nan,index=df.index if cutoffs is None else pd.RangeIndex(len(df)))
    vals=np.full(len(df),np.nan)
    for t in (sorted(df.cutoff.unique()) if cutoffs is None else [cutoffs]):
        m=np.ones(len(df),bool) if cutoffs is not None else (df.cutoff==t).values
        ids=df.index.values[m]; k=int((pd.Timestamp(t)-DAY0).days); r=ui[ids].values
        act=E[r][:,:k]>0; fk=first_k[r]
        x=np.maximum(act.sum(1)-1,0)+1.0; T=np.maximum(k-fk,1).astype(float)
        nb=nbd_fit(x,T); vals[m]=(nb[0]+x)/(nb[1]+T)*10
        print(pd.Timestamp(t).date(),'r,alpha',np.round(nb,3),flush=True)
    return vals
tab=pd.read_parquet('../dataset4_historical.parquet'); test=pd.read_parquet('../dataset4_prediction.parquet')
for t in (tab,test):
    span=np.ceil(t.days_since_first_seen).clip(lower=1)
    t['cum_ads']=t.life_p_Roll_Advert_per_day*span; t['cum_thumbs_down']=t.life_p_Thumbs_Down_per_day*span; t['log_cum_ads']=np.log1p(t.cum_ads)
tab['E_nbd_exp_days10']=e_feature(pd.read_parquet('daily_train.parquet'),tab,None)
test['E_nbd_exp_days10']=e_feature(pd.read_parquet('daily_test.parquet'),test,'2018-11-20')
print('E mean train %.3f test %.3f'%(tab.E_nbd_exp_days10.mean(),test.E_nbd_exp_days10.mean()))
X=tab.drop(columns=['y','cutoff']); y=tab.y; Xt=test[X.columns]
plr=models()['logreg'](X).fit(X,y).predict_proba(Xt)[:,1]
pgb=models()['lgbm'](X).fit(X,y).predict_proba(Xt)[:,1]
rf=make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),CAT),remainder=SimpleImputer(strategy='median')),RandomForestClassifier(n_estimators=300,min_samples_leaf=100,max_features=0.3,class_weight='balanced_subsample',n_jobs=4,random_state=42))
prf=rf.fit(X,y).predict_proba(Xt)[:,1]
P=pd.DataFrame({'lr':plr,'gb':pgb,'rf':prf},index=Xt.index.astype(str)); P.to_parquet('p_members_E.parquet')
tmpl=pd.read_csv('../../baseline/example_submission.csv')[['id']]
for name,sc in [('submission_v25_treesE.csv',(P.gb+P.rf)/2),('submission_v26_blend3E.csv',(P.lr+P.gb+P.rf)/3)]:
    flag=(sc>=sc.quantile(0.55)).astype(int)
    s=tmpl.copy(); s['target']=s['id'].astype(str).map(flag).fillna(1).astype(int)
    s.to_csv(name,index=False)
print('done (saved submission_v25_treesE.csv and submission_v26_blend3E.csv)')
