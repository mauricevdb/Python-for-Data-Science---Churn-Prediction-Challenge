# H2 fix: do NOT compute Family F churner profile globally across all folds/cutoffs.
# Save raw 14-day page counts (`lit_l14_*.parquet`) so q28.py fits the profile strictly in-fold.
import numpy as np, pandas as pd, sys, time
from lit_build import *
t0=time.time()
d=pd.read_parquet('daily_train.parquet')
users,ui,C=cube(d)
first_k=((d.groupby('userId').day.min().reindex(users)-DAY0).dt.days).values
S=sessions('../../baseline/train.parquet'); print('sessions',len(S),round(time.time()-t0))
tab=pd.read_parquet('tab_e5x.parquet'); val=pd.read_parquet('val_e5x.parquet')
def build(df):
    out=[];L=[]
    for t,g in df.groupby('cutoff',sort=False):
        ids=g.index.values
        f,l14=family_rows(users,ui,C,first_k,ids,t,profile=None)
        sf=sess_feats(S.assign(max=S['max'].clip(upper=t)),ids,t); f=pd.concat([f,sf.add_prefix('D_')],axis=1)
        par=bg_fit(f._x.values,f._tx.values,f._T.values)
        pa,_=bg_pred(par,f._x.values,f._tx.values,f._T.values,10)
        xa=f._x.values+1.0; nb=nbd_fit(xa,f._T.values)
        f['E_nbd_exp_days10']=(nb[0]+xa)/(nb[1]+f._T.values)*10
        f['E_days_since_last_active']=f._T.values-f._tx.values
        print('bg palive<0.99 share',round((pa<0.99).mean(),4),'nbd',np.round(nb,3))
        for c in ['events_7d','events_20d','p_Roll_Advert_20d','p_Downgrade_20d','cum_ads','active_days_20d']:
            f['H_rank_'+c]=g[c].rank(pct=True).values
        f['cutoff']=t; out.append(f.drop(columns=['_x','_tx','_T']))
        l14_df=pd.DataFrame(l14,index=ids,columns=[f'_l14_{p}' for p in PAGES]); l14_df['cutoff']=t; L.append(l14_df)
        print(t.date(),'bg',np.round(par,3),round(time.time()-t0),flush=True)
    return pd.concat(out),pd.concat(L)
ft,l14_t=build(tab); fv,l14_v=build(val)
ft.to_parquet('lit_tab.parquet'); fv.to_parquet('lit_val.parquet')
l14_t.to_parquet('lit_l14_tab.parquet'); l14_v.to_parquet('lit_l14_val.parquet')
print(ft.shape,fv.shape,round(time.time()-t0))
print(ft.describe().T[['mean','std','min','max']].round(3).to_string())
