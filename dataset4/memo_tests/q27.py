# Placebo test: Maurice's recency/persistence (4 cols) vs permuted copies, on top of v13 (REF)
from common_cv import *
import time
from joblib import Parallel, delayed
T=['ads_days_since_last','thumbs_down_days_since_last','ads_active_day_share_14d','thumbs_down_active_day_share_14d']
BASE=[c for c in REF if c not in T]
def permuted(df,seed):
    r=np.random.default_rng(seed); out=df[T].copy()
    for t,ix in df.groupby('cutoff').indices.items():
        perm=r.permutation(len(ix)); out.iloc[ix]=df[T].values[ix][perm]
    return out.add_prefix('fake_')
ARMS={'base (v13)':None,'+ recency/persistence':'real'}
SEEDS=list(range(6))
for s in SEEDS: ARMS[f'+ fake recency {s}']=s
def run_task(k,arm):
    a,b=FOLDS[k]; rows=[]; src=ARMS[arm]
    if isinstance(src,int):
        tb=pd.concat([tab[BASE+['y','cutoff']],permuted(tab,1000+src)],axis=1); vl=pd.concat([val[BASE+['y','cutoff']],permuted(val,2000+src)],axis=1); cols=BASE+['fake_'+c for c in T]
    else:
        tb,vl=tab,val; cols=BASE+(T if src=='real' else [])
    for vd in VDS:
        trm=tb.index.isin(dev[a])&(tb.cutoff+H<=vd); vam=vl.index.isin(dev[b])&(vl.cutoff==vd)
        Xtr=tb.loc[trm,cols]; ytr=tb.loc[trm,'y']; Xva=vl.loc[vam,cols]; y=vl.loc[vam,'y'].values
        p=(lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]+gb(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1])/2
        score(rows,k,arm,vd,y,p)
    return rows
t0=time.time()
tasks=[(k,arm) for k in range(5) for arm in ARMS]
out=Parallel(n_jobs=2,verbose=5)(delayed(run_task)(k,arm) for k,arm in tasks)
R=pd.DataFrame([r for rs in out for r in rs]); R.to_parquet('q27_cells.parquet')
print('minutes',round((time.time()-t0)/60,1))
report([r for rs in out for r in rs],'base (v13)')
