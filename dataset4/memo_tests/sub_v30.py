# v30/v31: final members + ad proneness (5 columns). Same models, same 45% flagged.
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
from run import *
from m_feats import load, prone, PRONE
from sklearn.ensemble import RandomForestClassifier
tab=pd.read_parquet('tab_full.parquet'); test=pd.read_parquet('test_e5.parquet')
for t in (tab,test):
    span=np.ceil(t.days_since_first_seen).clip(lower=1)
    t['cum_ads']=t.life_p_Roll_Advert_per_day*span; t['cum_thumbs_down']=t.life_p_Thumbs_Down_per_day*span; t['log_cum_ads']=np.log1p(t.cum_ads)
dtr=load('../../baseline/train.parquet'); parts=[]
for c,g in tab.groupby('cutoff',sort=False):
    parts.append((g.index, (tab.cutoff==c).values, prone(dtr,g.index,c)))
F=np.full((len(tab),len(PRONE)),np.nan)
for idx,m,f in parts: F[m]=f[PRONE].values
for j,c in enumerate(PRONE): tab[c]=F[:,j]
dte=load('../../baseline/test.parquet'); ft=prone(dte,test.index,'2018-11-20')
for c in PRONE: test[c]=ft[c].values
print(tab[PRONE].describe().round(3).to_string()); print(test[PRONE].describe().round(3).to_string(),flush=True)
X=tab.drop(columns=['y','cutoff']); y=tab.y; Xt=test[X.columns]
plr=models()['logreg'](X).fit(X,y).predict_proba(Xt)[:,1]; print('lr',flush=True)
pgb=models()['lgbm'](X).fit(X,y).predict_proba(Xt)[:,1]; print('gb',flush=True)
rf=make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),CAT),remainder=SimpleImputer(strategy='median')),RandomForestClassifier(n_estimators=300,min_samples_leaf=100,max_features=0.3,class_weight='balanced_subsample',n_jobs=4,random_state=42))
prf=rf.fit(X,y).predict_proba(Xt)[:,1]
P=pd.DataFrame({'lr':plr,'gb':pgb,'rf':prf},index=Xt.index.astype(str)); P.to_parquet('p_members_prone.parquet')
M=pd.read_parquet('p_members.parquet'); M.index=M.index.astype(str); M=M.reindex(P.index)
print('corr with old members:',{c:round(float(np.corrcoef(P[c],M[c])[0,1]),4) for c in P})
from mkbits import ids,b64bits
def bits(p,share=0.45):
    lab=(p>=p.quantile(1-share)).astype(int).reindex(ids).fillna(1).astype(int); return ''.join(map(str,lab.values))
tr=(P.gb+P.rf)/2; b3=(P.lr+P.gb+P.rf)/3; tr0=(M.gb+M.rf)/2; b30=(M.lr+M.gb+M.rf)/3
f=lambda a,b:(np.array(list(bits(a)))==np.array(list(bits(b)))).mean().round(4)
print('agreement at 45%%: v30 trees+prone vs v20 %.4f | v31 three+prone vs v15-like %.4f'%(f(tr,tr0),f(b3,b30)))
open('bits_v30_trees_prone.txt','w').write(b64bits(bits(tr))); open('bits_v31_blend3_prone.txt','w').write(b64bits(bits(b3))); print('done')
