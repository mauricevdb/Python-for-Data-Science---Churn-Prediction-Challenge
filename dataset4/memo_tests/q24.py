# Population alignment: test users look like "users who stay active after the cutoff".
# Train only on snapshots whose user is active in the next L days; evaluate on validation users selected the same way.
from common_cv import *
D1=pd.Timedelta('1D')
def act_flags(df):
    out={}
    for L in (3,5,10):
        f=np.zeros(len(df),bool)
        for t in df.cutoff.unique():
            m=(df.cutoff==t).values; nxt=d[(d.day>=t)&(d.day<t+L*D1)].groupby('userId').events.sum()
            f[m]=df.index[m].map(nxt).fillna(0).values>0
        out[L]=f
    return out
FT=act_flags(tab); FV=act_flags(val)
print({L:(FT[L].mean().round(3),tab.y[FT[L]].mean().round(4)) for L in FT},flush=True)
SH=np.round(np.arange(0.25,0.66,0.05),2)
rows=[]
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
        Xva=val.loc[vam,REF]; y=val.loc[vam,'y'].values
        for arm,sel in (('A train on all snapshots',None),('B train on active-next-5d',5),('C train on active-next-10d',10),('D train on active-next-3d',3)):
            m=trm if sel is None else trm&FT[sel]
            Xtr=tab.loc[m,REF]; ytr=tab.loc[m,'y']
            p=(lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]+gb(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1])/2
            for pop,L in (('all',None),('act3',3),('act5',5),('act10',10)):
                s=np.ones(len(y),bool) if L is None else FV[L][vam]
                r={'fold':k,'vd':vd,'arm':arm,'pop':pop,'n':s.sum(),'prev':y[s].mean(),'auc':roc_auc_score(y[s],p[s])}
                for sh in SH: r[f'ba{int(sh*100)}']=balanced_accuracy_score(y[s],p[s]>=np.quantile(p[s],1-sh))
                rows.append(r)
    print('fold',k,flush=True)
R=pd.DataFrame(rows); R.to_parquet('q24_rows.parquet')
G=R.groupby(['pop','arm']).mean(numeric_only=True).drop(columns=['fold'])
print(G.round(4).to_string())
