# Masson's isDC idea: one boolean for the one state outside its chance band, vs flags for similar-size states (placebo) and an honest in-fold pick.
import sys; sys.path.insert(0,'.')
from common_cv import *
from q28 import gb1
import time
from joblib import Parallel, delayed
U=pd.read_parquet('users_train.parquet')
ST=U.location.fillna('').str.split(', ').str[-1].str.split('-').str[0]
cnt=ST.value_counts()
PLACEBO=[s for s in cnt.index if s!='DC' and 250<=cnt[s]<=700][:8]
print('placebo states',{s:int(cnt[s]) for s in PLACEBO},'DC',int(cnt['DC']))
TAB=tab.copy(); VAL=val.copy(); TAB['state']=ST.reindex(TAB.index).values; VAL['state']=ST.reindex(VAL.index).values
for T_ in (TAB,VAL):
    for w in ('7d','20d'):
        T_['I_like_share_'+w]=T_['p_Thumbs_Up_'+w]/(T_['p_Thumbs_Up_'+w]+T_['p_Thumbs_Down_'+w]).replace(0,np.nan)
        T_['J_logout_per_session_'+w]=T_['p_Logout_'+w]/T_['sessions_'+w].replace(0,np.nan)
    T_['I_like_share_life']=T_['life_p_Thumbs_Up_per_day']/(T_['life_p_Thumbs_Up_per_day']+T_['life_p_Thumbs_Down_per_day']).replace(0,np.nan)
    T_['I_net_like_per_song_20d']=T_['thumbs_up_per_song_20d']-T_['thumbs_down_per_song_20d']
FAMX={'I like share':[c for c in TAB if c.startswith('I_')],'J logout per session':[c for c in TAB if c.startswith('J_')]}
def permuted(df,cols,seed):
    r=np.random.default_rng(seed); out=df[cols].copy()
    for t,ix in df.groupby('cutoff').indices.items(): out.iloc[ix]=df[cols].values[ix][r.permutation(len(ix))]
    return out
ARMS=['base','+ isDC']+[f'+ is{s} (placebo)' for s in PLACEBO]+['+ in-fold most deviant state']+[f'{f}{x}' for f in FAMX for x in ('',' | placebo0',' | placebo1')]
def pick_state(tr):
    g=tr.groupby('state').y.agg(['mean','size']); g=g[g['size']>=1000]; p=tr.y.mean()
    z=(g['mean']-p)/np.sqrt(p*(1-p)/g['size']); return z.abs().idxmax(), round(float(z[z.abs().idxmax()]),2)
def run_task(k,arm):
    a,b=FOLDS[k]; rows=[]
    for vd in VDS:
        trm=TAB.index.isin(dev[a])&(TAB.cutoff+H<=vd); vam=VAL.index.isin(dev[b])&(VAL.cutoff==vd)
        tr=TAB.loc[trm]; va=VAL.loc[vam]; use=list(REF); Xtr=tr[REF].copy(); Xva=va[REF].copy()
        fam=[f for f in FAMX if arm.startswith(f)]
        if fam:
            cols=FAMX[fam[0]]
            if 'placebo' in arm:
                sd=int(arm[-1]); Xtr=pd.concat([Xtr,permuted(tr,cols,700+sd)],axis=1); Xva=pd.concat([Xva,permuted(va,cols,900+sd)],axis=1)
            else: Xtr=pd.concat([Xtr,tr[cols]],axis=1); Xva=pd.concat([Xva,va[cols]],axis=1)
        elif arm!='base':
            if arm=='+ isDC': s='DC'
            elif 'placebo' in arm: s=arm.split(' ')[1][2:]
            else: s,z=pick_state(tr)
            Xtr['flag']=(tr.state==s).astype(int).values; Xva['flag']=(va.state==s).astype(int).values
        y=va.y.values; ytr=tr.y
        pl=lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]
        score(rows,k,arm,vd,y,(pl+pg)/2); rows[-1]['kind']='blend'
        score(rows,k,arm,vd,y,pg); rows[-1]['kind']='lgbm'
        if arm.startswith('+ in-fold'): rows[-1]['picked']=f'{s} z={z}'; rows[-2]['picked']=f'{s} z={z}'
    return rows
if __name__=='__main__':
    t0=time.time()
    out=Parallel(n_jobs=4,verbose=2)(delayed(run_task)(k,arm) for k in range(5) for arm in ARMS)
    R=pd.DataFrame([r for rs in out for r in rs]); R.to_parquet('q29_cells.parquet')
    print('minutes',round((time.time()-t0)/60,1))
    if 'picked' in R: print(R.dropna(subset=['picked']).groupby('fold').picked.unique().to_dict())
    for kind in ['blend','lgbm']:
        S=R[R.kind==kind].groupby(['fold','model'])[['ba45','auc']].mean().reset_index()
        b=S[S.model=='base'].set_index('fold')
        S['d_ba_pp']=(S.ba45-S.fold.map(b.ba45))*100; S['d_auc_pp']=(S.auc-S.fold.map(b.auc))*100
        print(kind); print(S.groupby('model')[['d_ba_pp','d_auc_pp']].agg(['mean','std']).round(3).to_string())
