# Literature feature families vs placebo (shuffled within cutoff), on top of v13 (REF). LR+LGBM blend and LGBM alone.
# H2 fix: Family F's churner LLR profile is fitted strictly inside each (fold, vd) training slice.
import sys; sys.path.insert(0,'.')
from common_cv import *
from lit_build import PAGES
import time
from joblib import Parallel, delayed
ft=pd.read_parquet('lit_tab.parquet').rename_axis('userId'); fv=pd.read_parquet('lit_val.parquet').rename_axis('userId')
l14_cols=[f'_l14_{p}' for p in PAGES]
l14_t=pd.read_parquet('lit_l14_tab.parquet').rename_axis('userId'); l14_v=pd.read_parquet('lit_l14_val.parquet').rename_axis('userId')
def join(a,b):
    m=a.reset_index().merge(b.reset_index(),on=['userId','cutoff'],how='left'); assert len(m)==len(a); return m.set_index('userId')
TAB=join(join(tab,ft),l14_t); VAL=join(join(val,fv),l14_v)
FAM={'A trend slopes':[c for c in ft if c.startswith('A_')],'B daily spread':[c for c in ft if c.startswith('B_')],
     'C regularity entropy':[c for c in ft if c.startswith('C_')],'D session gaps':[c for c in ft if c.startswith('D_')],
     'E NBD expected days':['E_nbd_exp_days10'],'F page-mix distance':['F_mix_dist','F_llr14','F_llr14_per_event'],
     'G daily lags':[c for c in ft if c.startswith('G_')],'H rank within date':[c for c in ft if c.startswith('H_')]} 
def gb1(X,w='balanced'): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),[c for c in C3 if c in X.columns]),remainder='passthrough'),LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=200,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,subsample_freq=1,class_weight=w,random_state=42,verbosity=-1,n_jobs=1))
def permuted(df,cols,seed):
    r=np.random.default_rng(seed); out=df[cols].copy()
    for t,ix in df.groupby('cutoff').indices.items():
        out.iloc[ix]=df[cols].values[ix][r.permutation(len(ix))]
    return out.add_prefix('fake_')
ARMS={'base':(None,None)}
for i,(f,cols) in enumerate(FAM.items()):
    ARMS[f]=(cols,'real')
    for s in range(2): ARMS[f'{f} | placebo{s}']=(cols,100*i+s)
def add_infold_llr(tr_df, va_df):
    Ltr=tr_df[l14_cols].values; ytr=tr_df['y'].values
    ch=Ltr[ytr==1].sum(0)+1.0; st=Ltr[ytr==0].sum(0)+1.0
    prof=np.log(ch/ch.sum())-np.log(st/st.sum())
    out=[]
    for part in (tr_df, va_df):
        L=part[l14_cols].values; llr=(L*prof).sum(1)
        p=part.copy(); p['F_llr14']=llr; p['F_llr14_per_event']=llr/np.maximum(L.sum(1),1.0)
        out.append(p)
    return out[0], out[1]
def run_task(k,arm):
    a,b=FOLDS[k]; cols,src=ARMS[arm]; rows=[]
    is_f=arm.startswith('F page-mix distance')
    for vd in VDS:
        trm=TAB.index.isin(dev[a])&(TAB.cutoff+H<=vd); vam=VAL.index.isin(dev[b])&(VAL.cutoff==vd)
        tr_s=TAB.loc[trm]; va_s=VAL.loc[vam]
        if is_f: tr_s,va_s=add_infold_llr(tr_s,va_s)
        if cols is None: Xtr,Xva=tr_s[REF],va_s[REF]
        elif src=='real': Xtr,Xva=tr_s[REF+cols],va_s[REF+cols]
        else:
            Xtr=pd.concat([tr_s[REF],permuted(tr_s,cols,1000+src)],axis=1)
            Xva=pd.concat([va_s[REF],permuted(va_s,cols,5000+src)],axis=1)
        ytr=tr_s['y']; y=va_s['y'].values
        pl=lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]
        score(rows,k,arm,vd,y,(pl+pg)/2); rows[-1]['kind']='blend'
        score(rows,k,arm,vd,y,pg); rows[-1]['kind']='lgbm'
    return rows
if __name__=='__main__':
    t0=time.time()
    tasks=[(k,arm) for k in range(5) for arm in ARMS]
    out=Parallel(n_jobs=4,verbose=5)(delayed(run_task)(k,arm) for k,arm in tasks)
    R=pd.DataFrame([r for rs in out for r in rs]); R.to_parquet('q28_cells.parquet')
    print('minutes',round((time.time()-t0)/60,1))
