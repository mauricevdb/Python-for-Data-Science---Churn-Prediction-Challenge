import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0,'.'); from features import *
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from lightgbm import LGBMClassifier
d,u=load('train')
churn=d[d.p_Cancellation_Confirmation>0].groupby('userId').last_time.min()
# exact churn time
import pyarrow.parquet as pq
CAT=['gender','device','browser']
def models():
    num=lambda X:[c for c in X.columns if c not in CAT]
    return {
     'logreg': lambda X: make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),CAT),
                    (make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),num(X))),
                    LogisticRegression(class_weight='balanced',max_iter=3000,C=0.1)),
     'hgb': lambda X: make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),CAT),remainder='passthrough'),
                    HistGradientBoostingClassifier(learning_rate=0.05,max_iter=300,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1.0,class_weight='balanced',random_state=42)),
     'lgbm': lambda X: make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),CAT),remainder='passthrough'),
                    LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=200,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5,class_weight='balanced',random_state=42,verbosity=-1)),
    }
def evaluate(tab, label, val_dates=('2018-10-31','2018-11-10'), which=('logreg','hgb','lgbm')):
    users=np.array(sorted(tab.index.unique()))
    tr_u,va_u=train_test_split(users,test_size=0.25,random_state=42)
    res={}
    for name in which:
        probs=[];ys=[]
        for vd in val_dates:
            vd=pd.Timestamp(vd)
            trm=tab.index.isin(tr_u)&(tab.cutoff+H<=vd)
            vam=tab.index.isin(va_u)&(tab.cutoff==vd)
            Xtr=tab.loc[trm].drop(columns=['y','cutoff']); ytr=tab.loc[trm,'y']
            Xva=tab.loc[vam].drop(columns=['y','cutoff']); yva=tab.loc[vam,'y']
            m=models()[name](Xtr).fit(Xtr,ytr); p=m.predict_proba(Xva)[:,1]
            probs.append(p); ys.append(yva.values)
        ths=np.round(np.arange(0.05,0.96,0.01),2)
        ba=[np.mean([balanced_accuracy_score(y,p>=th) for p,y in zip(probs,ys)]) for th in ths]
        i=int(np.argmax(ba))
        auc=np.mean([roc_auc_score(y,p) for p,y in zip(probs,ys)])
        res[name]=dict(ba=round(ba[i],4),th=float(ths[i]),auc=round(auc,4),ba_at_05=round(ba[list(ths).index(0.5)],4),train_rows=int(trm.sum()))
        print(label,name,res[name],flush=True)
    return res
