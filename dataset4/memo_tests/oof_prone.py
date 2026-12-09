# Same as oof.py (LR, LightGBM, RF out-of-fold on 5 folds x Nov 3/6/10) with the 5 ad proneness columns added: AUC table for the model slide.
import sys; sys.path.insert(0,'.')
from common_cv import *
from sklearn.ensemble import RandomForestClassifier
PRONE=['M_eb_ad_rate_paid','M_eb_ad_rate_free','M_excess_ads_life','M_excess_ads_20d','M_exp_ads_next10d']
MT=pd.read_parquet('m_tab.parquet'); MV=pd.read_parquet('m_val.parquet')
assert (MT.cutoff.values==tab.cutoff.values).all() and (MT.index.astype(str)==tab.index.astype(str)).all()
for c in PRONE: tab[c]=MT[c].values; val[c]=MV[c].values
COLS=REF+PRONE
def rf(X): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),C3),remainder=SimpleImputer(strategy='median')),RandomForestClassifier(n_estimators=300,min_samples_leaf=100,max_features=0.3,class_weight='balanced_subsample',n_jobs=4,random_state=42))
rows=[]
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
        Xtr=tab.loc[trm,COLS]; ytr=tab.loc[trm,'y']; Xva=val.loc[vam,COLS]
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
old=tablef(pd.read_parquet('oof_val.parquet')); new=tablef(pd.read_parquet('oof_val_prone.parquet'))
print(pd.concat({'old':old,'prone':new},axis=1).round(4).to_string())
