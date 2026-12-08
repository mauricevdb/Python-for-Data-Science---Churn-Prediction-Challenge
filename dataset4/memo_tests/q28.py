# Literature feature families vs placebo (shuffled within cutoff), on top of v13 (REF). LR+LGBM blend and LGBM alone.
import sys; sys.path.insert(0,'.')
from common_cv import *
import time
from joblib import Parallel, delayed
ft=pd.read_parquet('lit_tab.parquet').rename_axis('userId'); fv=pd.read_parquet('lit_val.parquet').rename_axis('userId')
def join(a,b):
    m=a.reset_index().merge(b.reset_index(),on=['userId','cutoff'],how='left'); assert len(m)==len(a); return m.set_index('userId')
TAB=join(tab,ft); VAL=join(val,fv)
FAM={'A trend slopes':[c for c in ft if c.startswith('A_')],'B daily spread':[c for c in ft if c.startswith('B_')],
     'C regularity entropy':[c for c in ft if c.startswith('C_')],'D session gaps':[c for c in ft if c.startswith('D_')],
     'E NBD expected days':['E_nbd_exp_days10'],'F page-mix distance':[c for c in ft if c.startswith('F_')],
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
def run_task(k,arm):
    a,b=FOLDS[k]; cols,src=ARMS[arm]; rows=[]
    if cols is None: tb,vl,use=TAB,VAL,REF
    elif src=='real': tb,vl,use=TAB,VAL,REF+cols
    else:
        tb=pd.concat([TAB[REF+['y','cutoff']],permuted(TAB,cols,1000+src)],axis=1); vl=pd.concat([VAL[REF+['y','cutoff']],permuted(VAL,cols,5000+src)],axis=1); use=REF+['fake_'+c for c in cols]
    for vd in VDS:
        trm=tb.index.isin(dev[a])&(tb.cutoff+H<=vd); vam=vl.index.isin(dev[b])&(vl.cutoff==vd)
        Xtr=tb.loc[trm,use]; ytr=tb.loc[trm,'y']; Xva=vl.loc[vam,use]; y=vl.loc[vam,'y'].values
        pl=lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]; pg=gb1(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]
        from scipy.stats import rankdata
        score(rows,k,arm,vd,y,(pl+pg)/2); rows[-1]['kind']='blend'
        score(rows,k,arm,vd,y,pg); rows[-1]['kind']='lgbm'
    return rows
if __name__=='__main__':
    t0=time.time()
    tasks=[(k,arm) for k in range(5) for arm in ARMS]
    out=Parallel(n_jobs=4,verbose=5)(delayed(run_task)(k,arm) for k,arm in tasks)
    R=pd.DataFrame([r for rs in out for r in rs]); R.to_parquet('q28_cells.parquet')
    print('minutes',round((time.time()-t0)/60,1))
