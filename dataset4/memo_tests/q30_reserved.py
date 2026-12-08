# Reserved 15% users (never used in q28): v13 base vs + E (NBD expected active days) vs + E shuffled within cutoff
import sys; sys.path.insert(0,'.')
from common_cv import *
from q28 import gb1
from joblib import Parallel, delayed
LT=pd.read_parquet('lit_tab.parquet').rename_axis('userId'); LV=pd.read_parquet('lit_val.parquet').rename_axis('userId')
TAB=tab.copy(); VAL=val.copy()
TAB['E']=LT.set_index('cutoff',append=True).E_nbd_exp_days10.reindex(pd.MultiIndex.from_arrays([TAB.index,TAB.cutoff])).values
VAL['E']=LV.set_index('cutoff',append=True).E_nbd_exp_days10.reindex(pd.MultiIndex.from_arrays([VAL.index,VAL.cutoff])).values
print('E missing',TAB.E.isna().mean().round(4),VAL.E.isna().mean().round(4),flush=True)
res=np.setdiff1d(users,dev)
def perm(df,seed):
    r=np.random.default_rng(seed); v=df.E.values.copy()
    for t,ix in df.groupby('cutoff').indices.items(): v[ix]=v[ix][r.permutation(len(ix))]
    return v
def task(vd,arm):
    tr=TAB[TAB.index.isin(dev)&(TAB.cutoff+H<=vd)]; va=VAL[VAL.index.isin(res)&(VAL.cutoff==vd)]
    Xtr=tr[REF].copy(); Xva=va[REF].copy()
    if arm=='+E': Xtr['E']=tr.E.values; Xva['E']=va.E.values
    if arm.startswith('placebo'):
        s=int(arm[-1]); Xtr['E']=perm(tr,70+s); Xva['E']=perm(va,90+s)
    pl=lr(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,tr.y).predict_proba(Xva)[:,1]
    rows=[]; score(rows,0,arm,vd,va.y.values,(pl+pg)/2); rows[-1]['kind']='blend'; score(rows,0,arm,vd,va.y.values,pg); rows[-1]['kind']='lgbm'
    return rows
out=Parallel(n_jobs=2)(delayed(task)(vd,a) for vd in VDS for a in ['base','+E','placebo0','placebo1'])
R=pd.DataFrame([r for rs in out for r in rs]); R.to_parquet('q30_cells.parquet')
print(R.groupby(['kind','model'])[['ba45','auc']].mean().round(4).to_string())
