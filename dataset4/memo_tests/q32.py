# Masson's ad insights as features: proneness (personal ad rate, excess ads, forecast), bursts, plan-split ads.
# Each vs shuffled copies, 5 folds + 15% secondary replication holdout.
# Audit fixes (H1 & H2): PRONE columns are recomputed strictly inside each training split using
# m_feats.fit_prior(..., legacy_eb=False) on training users only (zero transduction from val/holdout).
import sys; sys.path.insert(0,'.')
from common_cv import *
from m_feats import load as load_ads, fit_prior, prone, PRONE
from joblib import Parallel, delayed
from scipy import stats
MT=pd.read_parquet('m_tab.parquet'); MV=pd.read_parquet('m_val.parquet')
D_ADS=load_ads('../../baseline/train.parquet')
ALL=[c for c in MT if c.startswith('M_')]
FAM={'all':ALL,'prone':['M_eb_ad_rate_paid','M_eb_ad_rate_free','M_excess_ads_life','M_excess_ads_20d','M_exp_ads_next10d'],
     'burst':['M_sessions_2plus_ads_20d','M_max_ads_session_20d','M_burst_share_20d','M_ad_after_ad_share_20d','M_ads_last_session'],
     'split':['M_paid_ads_7d','M_free_ads_7d','M_paid_ads_20d','M_free_ads_20d']}
TAB=tab.copy(); VAL=val.copy()
assert (MT.cutoff.values==TAB.cutoff.values).all() and (MT.index.astype(str)==TAB.index.astype(str)).all()
for c in ALL: TAB[c]=MT[c].values; VAL[c]=MV[c].values
def gb1(X,w='balanced'): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),[c for c in C3 if c in X.columns]),remainder='passthrough'),LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=200,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,subsample_freq=1,class_weight=w,random_state=42,verbosity=-1,n_jobs=1))
res=np.setdiff1d(users,dev)
def infold_prone(tr_df, va_df, tr_users):
    priors={}
    for c in sorted(set(tr_df.cutoff.unique())|set(va_df.cutoff.unique())):
        ids_c=TAB.index[(TAB.cutoff==c)&TAB.index.isin(tr_users)]
        if len(ids_c)==0: ids_c=VAL.index[(VAL.cutoff==c)&VAL.index.isin(tr_users)]
        priors[c]=fit_prior(D_ADS, ids_c, c, legacy_eb=False)
    out=[]
    for df in (tr_df, va_df):
        df=df.copy()
        for c, g in df.groupby('cutoff', sort=False):
            f=prone(D_ADS, g.index, c, params=priors[c], legacy_eb=False)
            df.loc[df.cutoff==c, PRONE]=f[PRONE].values
        out.append(df)
    return out[0], out[1]
def perm(df,cols,seed):
    r=np.random.default_rng(seed); out=df[cols].copy()
    for t,ix in df.groupby('cutoff').indices.items(): out.iloc[ix]=df[cols].values[ix][r.permutation(len(ix))]
    return out
ARMS=['base']+[f'{f}{x}' for f in FAM for x in ('','|p0','|p1')]
def task(k,arm):
    rows=[]
    for vd in VDS:
        if k=='res': trm=TAB.index.isin(dev)&(TAB.cutoff+H<=vd); vam=VAL.index.isin(res)&(VAL.cutoff==vd)
        else:
            a,b=FOLDS[k]; trm=TAB.index.isin(dev[a])&(TAB.cutoff+H<=vd); vam=VAL.index.isin(dev[b])&(VAL.cutoff==vd)
        tr=TAB.loc[trm]; va=VAL.loc[vam]; Xtr=tr[REF].copy(); Xva=va[REF].copy()
        if arm!='base' and arm.split('|')[0] in ('all','prone'):
            tr_u=dev if k=='res' else dev[FOLDS[k][0]]
            tr, va = infold_prone(tr, va, tr_u)
        if arm!='base':
            f=arm.split('|')[0]; cols=FAM[f]
            if '|p' in arm: s=int(arm[-1]); Xtr=pd.concat([Xtr,perm(tr,cols,70+s)],axis=1); Xva=pd.concat([Xva,perm(va,cols,90+s)],axis=1)
            else: Xtr=pd.concat([Xtr,tr[cols]],axis=1); Xva=pd.concat([Xva,va[cols]],axis=1)
        pl=lr(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]
        score(rows,k,arm,vd,va.y.values,(pl+pg)/2); rows[-1]['kind']='blend'; score(rows,k,arm,vd,va.y.values,pg); rows[-1]['kind']='lgbm'
    return rows
out=Parallel(n_jobs=4)(delayed(task)(k,a) for k in list(range(5))+['res'] for a in ARMS)
R=pd.DataFrame([r for rs in out for r in rs]); R['fold']=R['fold'].astype(str); R.to_parquet('q32_cells.parquet')
for kind in ['blend','lgbm']:
    S=R[R.kind==kind].groupby(['fold','model'])[['ba45','auc']].mean().unstack('model')
    for f in FAM:
        line=[]
        for m in ['ba45','auc']:
            cv=S[m].drop('res'); dp=(cv[f]-(cv[f+'|p0']+cv[f+'|p1'])/2)*100; db=(cv[f]-cv['base'])*100
            t=stats.ttest_1samp(dp,0); p1=t.pvalue/2 if t.statistic>0 else 1-t.pvalue/2
            rr=S[m].loc['res']; line.append('%s vs base %+.2f, vs placebo %+.2f (%d/5, p %.3f), reserved vs base %+.2f vs placebo %+.2f'%(m,db.mean(),dp.mean(),(dp>0).sum(),p1,(rr[f]-rr['base'])*100,(rr[f]-(rr[f+'|p0']+rr[f+'|p1'])/2)*100))
        print(kind,f,' | '.join(line),flush=True)
