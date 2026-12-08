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
tab=pd.read_parquet('tab_full.parquet'); test=pd.read_parquet('test_e5.parquet')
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
M=pd.read_parquet('p_members.parquet'); M.index=M.index.astype(str); M=M.reindex(P.index)
print('corr with old members:',{c:round(np.corrcoef(P[c],M[c])[0,1],4) for c in P})
from mkbits import ids,b64bits
def bits(p,share=0.45):
    lab=(p>=p.quantile(1-share)).astype(int).reindex(ids).fillna(1).astype(int); return ''.join(map(str,lab.values))
tr=(P.gb+P.rf)/2; b3=(P.lr+P.gb+P.rf)/3; tr0=(M.gb+M.rf)/2; b30=(M.lr+M.gb+M.rf)/3
f=lambda a,b:(np.array(list(bits(a)))==np.array(list(bits(b)))).mean().round(4)
print('agreement at 45%%: v25 trees+E vs v20 %.4f | v26 blend3+E vs v15-like %.4f'%(f(tr,tr0),f(b3,b30)))
open('bits_v25_treesE.txt','w').write(b64bits(bits(tr))); open('bits_v26_blend3E.txt','w').write(b64bits(bits(b3)))
print('done')
