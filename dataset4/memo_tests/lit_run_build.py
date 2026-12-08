import numpy as np, pandas as pd, sys, time
from lit_build import *
t0=time.time()
d=pd.read_parquet('daily_train.parquet')
users,ui,C=cube(d)
first_k=((d.groupby('userId').day.min().reindex(users)-DAY0).dt.days).values
S=sessions('../../baseline/train.parquet'); print('sessions',len(S),round(time.time()-t0))
tab=pd.read_parquet('tab_e5x.parquet'); val=pd.read_parquet('val_e5x.parquet')
def build(df,profile):
    out=[];L=[]
    for t,g in df.groupby('cutoff'):
        ids=g.index.values
        f,l14=family_rows(users,ui,C,first_k,ids,t,profile)
        sf=sess_feats(S.assign(max=S['max'].clip(upper=t)),ids,t); f=pd.concat([f,sf.add_prefix('D_')],axis=1)
        par=bg_fit(f._x.values,f._tx.values,f._T.values)
        pa,_=bg_pred(par,f._x.values,f._tx.values,f._T.values,10)
        xa=f._x.values+1.0; nb=nbd_fit(xa,f._T.values)
        f['E_nbd_exp_days10']=(nb[0]+xa)/(nb[1]+f._T.values)*10
        f['E_days_since_last_active']=f._T.values-f._tx.values
        print('bg palive<0.99 share',round((pa<0.99).mean(),4),'nbd',np.round(nb,3))
        for c in ['events_7d','events_20d','p_Roll_Advert_20d','p_Downgrade_20d','cum_ads','active_days_20d']:
            f['H_rank_'+c]=g[c].rank(pct=True).values
        f['cutoff']=t; out.append(f.drop(columns=['_x','_tx','_T'])); L.append(l14)
        print(t.date(),'bg',np.round(par,3),round(time.time()-t0),flush=True)
    return pd.concat(out),np.vstack(L)
_,L=build(tab,None)
y=tab.sort_values('cutoff',kind='stable').y.values  # groupby order = sorted cutoff, stable within
# rebuild order check
o=pd.concat([g for _,g in tab.groupby('cutoff')]); y=o.y.values
ch=L[y==1].sum(0)+1; st=L[y==0].sum(0)+1
profile=np.log(ch/ch.sum())-np.log(st/st.sum())
print('profile',dict(zip(PAGES,np.round(profile,3))))
ft,_=build(tab,profile); fv,_=build(val,profile)
ft.to_parquet('lit_tab.parquet'); fv.to_parquet('lit_val.parquet')
np.save('profile.npy',profile)
print(ft.shape,fv.shape,round(time.time()-t0))
print(ft.describe().T[['mean','std','min','max']].round(3).to_string())
