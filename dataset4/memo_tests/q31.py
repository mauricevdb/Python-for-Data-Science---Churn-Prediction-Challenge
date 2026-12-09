# Paid-user ad rate (ads seen while paid per paid song): v13 base vs + K vs + K shuffled within cutoff, 5 folds on dev users, then reserved users
import sys; sys.path.insert(0,'.')
from common_cv import *
from q28 import gb1
from joblib import Parallel, delayed
KT=pd.read_parquet('k_tab.parquet'); KV=pd.read_parquet('k_val.parquet')
KC=[c for c in KT if c.startswith('K_')]
TAB=tab.copy(); VAL=val.copy()
for c in KC: TAB[c]=KT[c].values; VAL[c]=KV[c].values
assert (KT.cutoff.values==TAB.cutoff.values).all() and (KV.cutoff.values==VAL.cutoff.values).all()
res=np.setdiff1d(users,dev)
def perm(df,seed):
    r=np.random.default_rng(seed); out=df[KC].copy()
    for t,ix in df.groupby('cutoff').indices.items(): out.iloc[ix]=df[KC].values[ix][r.permutation(len(ix))]
    return out
def task(k,arm):
    rows=[]
    for vd in VDS:
        if k=='res': trm=TAB.index.isin(dev)&(TAB.cutoff+H<=vd); vam=VAL.index.isin(res)&(VAL.cutoff==vd)
        else:
            a,b=FOLDS[k]; trm=TAB.index.isin(dev[a])&(TAB.cutoff+H<=vd); vam=VAL.index.isin(dev[b])&(VAL.cutoff==vd)
        tr=TAB.loc[trm]; va=VAL.loc[vam]; Xtr=tr[REF].copy(); Xva=va[REF].copy()
        if arm=='+K': Xtr=pd.concat([Xtr,tr[KC]],axis=1); Xva=pd.concat([Xva,va[KC]],axis=1)
        elif arm!='base': s=int(arm[-1]); Xtr=pd.concat([Xtr,perm(tr,70+s)],axis=1); Xva=pd.concat([Xva,perm(va,90+s)],axis=1)
        pl=lr(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]
        score(rows,k,arm,vd,va.y.values,(pl+pg)/2); rows[-1]['kind']='blend'; score(rows,k,arm,vd,va.y.values,pg); rows[-1]['kind']='lgbm'
    return rows
out=Parallel(n_jobs=4)(delayed(task)(k,a) for k in list(range(5))+['res'] for a in ['base','+K','placebo0','placebo1'])
R=pd.DataFrame([r for rs in out for r in rs]); R['fold']=R['fold'].astype(str); R.to_parquet('q31_cells.parquet')
from scipy import stats
for kind in ['blend','lgbm']:
    S=R[R.kind==kind].groupby(['fold','model'])[['ba45','auc']].mean().unstack('model')
    for m in ['ba45','auc']:
        cv=S[m].drop('res'); dr=(cv['+K']-cv['base'])*100; dp=(cv['+K']-(cv['placebo0']+cv['placebo1'])/2)*100
        t=stats.ttest_1samp(dp,0); rr=S[m].loc['res']
        print(kind,m,'CV +K vs base %.2f pp | vs placebo %.2f pp (wins %d/5, one-sided p %.3f) | reserved +K %.4f base %.4f placebo %.4f'%(dr.mean(),dp.mean(),(dp>0).sum(),t.pvalue/2 if t.statistic>0 else 1-t.pvalue/2,rr['+K'],rr['base'],(rr['placebo0']+rr['placebo1'])/2))
