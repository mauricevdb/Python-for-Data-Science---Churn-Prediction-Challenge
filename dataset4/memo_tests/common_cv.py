import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import run; from run import *; from sklearn.model_selection import KFold
tab=pd.read_parquet('tab_e5x.parquet'); val=pd.read_parquet('val_e5x.parquet')
REF=[c for c in tab.columns if c not in ('y','cutoff') and not any(k in c for k in ('days_since_last','share_14d','cum_downgrade','cum_settings','paid_now','plan_change'))]
C3=['gender','device','browser']
def lr(X,w='balanced'): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),[c for c in C3 if c in X.columns]),(make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),[c for c in X.columns if c not in C3])),LogisticRegression(class_weight=w,max_iter=3000,C=0.1))
def gb(X,w='balanced'): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),[c for c in C3 if c in X.columns]),remainder='passthrough'),LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=200,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,subsample_freq=1,class_weight=w,random_state=42,verbosity=-1,n_jobs=2))
users=np.array(sorted(u.index)); rng=np.random.default_rng(2026); rng.shuffle(users); dev=users[int(0.15*len(users)):]
FOLDS=list(KFold(5,shuffle=True,random_state=1).split(dev))
VDS=pd.to_datetime(['2018-11-03','2018-11-06','2018-11-10'])
def score(rows,k,n,vd,y,p):
    r={'fold':k,'model':n,'vd':vd,'auc':roc_auc_score(y,p)}
    for s in (0.40,0.45,0.50): r[f'ba{int(s*100)}']=balanced_accuracy_score(y,p>=np.quantile(p,1-s))
    rows.append(r)
def report(rows,refname):
    R=pd.DataFrame(rows); per_vd=R.copy()
    R=R.groupby(['fold','model']).mean(numeric_only=True).reset_index()
    base=R[R.model==refname].set_index('fold').ba45
    R['d45']=R.ba45-R.fold.map(base)
    print(R.groupby('model')[['ba40','ba45','ba50','auc','d45']].agg(['mean','std']).round(4).to_string())
    print('wins vs ref (of 5 folds):',R[R.d45>0].groupby('model').size().to_dict())
    pv=per_vd.copy(); pv['d']=pv.ba45-pv.merge(per_vd[per_vd.model==refname][['fold','vd','ba45']],on=['fold','vd'],suffixes=('','_r')).ba45_r.values
    print('wins over 15 fold x date cells:',pv[pv.d>0].groupby('model').size().to_dict())
