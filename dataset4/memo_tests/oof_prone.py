# Same as oof.py (LR, LightGBM, RF out-of-fold on 5 folds x Nov 3/6/10) with the 5 ad proneness columns added.
# Audit fixes (H1 & H2): PRONE columns fit EB priors strictly on training-fold users (legacy_eb=False).
import sys; sys.path.insert(0,'.')
from common_cv import *
from m_feats import load as load_ads, fit_prior, prone, PRONE
from sklearn.ensemble import RandomForestClassifier
D_ADS=load_ads('../../baseline/train.parquet')
COLS=REF+PRONE
def rf(X): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),C3),remainder=SimpleImputer(strategy='median')),RandomForestClassifier(n_estimators=300,min_samples_leaf=100,max_features=0.3,class_weight='balanced_subsample',n_jobs=4,random_state=42))
rows=[]
for k,(a,b) in enumerate(FOLDS):
    tr_u=dev[a]
    priors={}
    for c in sorted(set(tab.cutoff.unique())|set(val.cutoff.unique())):
        ids_c=tab.index[(tab.cutoff==c)&tab.index.isin(tr_u)]
        if len(ids_c)==0: ids_c=val.index[(val.cutoff==c)&val.index.isin(tr_u)]
        priors[c]=fit_prior(D_ADS, ids_c, c, legacy_eb=False)
    tb_k=tab.copy(); vl_k=val.copy()
    for df in (tb_k, vl_k):
        for col in PRONE:
            df[col]=np.nan
        for c, g in df.groupby('cutoff', sort=False):
            df.loc[df.cutoff==c, PRONE]=prone(D_ADS, g.index, c, params=priors[c], legacy_eb=False)[PRONE].values
    for vd in VDS:
        trm=tb_k.index.isin(tr_u)&(tb_k.cutoff+H<=vd); vam=vl_k.index.isin(dev[b])&(vl_k.cutoff==vd)
        Xtr=tb_k.loc[trm,COLS]; ytr=tb_k.loc[trm,'y']; Xva=vl_k.loc[vam,COLS]
        ms=[lr(Xtr).fit(Xtr,ytr),gb(Xtr).fit(Xtr,ytr),rf(Xtr).fit(Xtr,ytr)]
        P=np.column_stack([m.predict_proba(Xva)[:,1] for m in ms])
        rows.append(pd.DataFrame({'userId':Xva.index,'vd':vd,'fold':k,'y':val.loc[vam,'y'].values,'p_lr':P[:,0],'p_gb':P[:,1],'p_rf':P[:,2]}))
    print('fold',k,flush=True)
pd.concat(rows).to_parquet('oof_val_prone.parquet')
# AUC and BA45 per member and blend, mean over fold x date cells, old vs new
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
def tablef(v):
    M={'LR':v.p_lr,'LightGBM':v.p_gb,'RF':v.p_rf,'LR+LightGBM':(v.p_lr+v.p_gb)/2,'LR+LightGBM+RF':(v.p_lr+v.p_gb+v.p_rf)/3,'LightGBM+RF':(v.p_gb+v.p_rf)/2}
    out={}
    for n,p in M.items():
        r=[]
        for (k,vd),g in v.assign(p=p.values).groupby(['fold','vd']):
            r.append((roc_auc_score(g.y,g.p),balanced_accuracy_score(g.y,g.p>=np.quantile(g.p,0.55))))
        out[n]=np.mean(r,axis=0)
    return pd.DataFrame(out,index=['auc','ba45']).T
from pathlib import Path
new=tablef(pd.read_parquet('oof_val_prone.parquet'))
if Path('oof_val.parquet').exists():
    old=tablef(pd.read_parquet('oof_val.parquet'))
    print(pd.concat({'old':old,'prone':new},axis=1).round(4).to_string())
else:
    print(new.round(4).to_string())
