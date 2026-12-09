from common_cv import *
CH=run.churn
def expand(df):
    t2c=((df.index.map(CH)-df.cutoff.values)/pd.Timedelta('1D')).values.astype(float)
    parts=[]
    for j in range(5):
        at=~(t2c<2*j); s=df[at][REF].copy(); s['bin']=j
        days=pd.to_datetime(df.cutoff[at].values)+pd.Timedelta(days=2*j)
        s['bin_weekend_frac']=((days.dayofweek>=5).astype(float)+((days+pd.Timedelta('1D')).dayofweek>=5).astype(float))/2
        tt=t2c[at]; s['yb']=((tt>=2*j)&(tt<2*j+2)).astype(int); parts.append(s)
    return pd.concat(parts)
def p10(model,Xva):
    h=np.ones(len(Xva))
    for j in range(5):
        Z=Xva[REF].copy(); Z['bin']=j; days=pd.to_datetime(Xva.cutoff.values)+pd.Timedelta(days=2*j)
        Z['bin_weekend_frac']=((days.dayofweek>=5).astype(float)+((days+pd.Timedelta('1D')).dayofweek>=5).astype(float))/2
        h*=1-model.predict_proba(Z)[:,1]
    return 1-h
rows=[]
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
        Xtr=tab.loc[trm]; Xva=val.loc[vam]; ytr=Xtr.y; y=Xva.y.values; A=Xtr[REF]; B=Xva[REF]
        score(rows,k,'A ref (balanced)',vd,y,(lr(A).fit(A,ytr).predict_proba(B)[:,1]+gb(A).fit(A,ytr).predict_proba(B)[:,1])/2)
        score(rows,k,'A0 ref unweighted',vd,y,(lr(A,None).fit(A,ytr).predict_proba(B)[:,1]+gb(A,None).fit(A,ytr).predict_proba(B)[:,1])/2)
        E=expand(Xtr); XE=E.drop(columns='yb')
        m1=lr(XE,None).fit(XE,E.yb); m2=gb(XE,None).fit(XE,E.yb)
        score(rows,k,'B 2-day hazard (5 bins)',vd,y,(p10(m1,Xva)+p10(m2,Xva))/2)
    print('fold',k,flush=True)
report(rows,'A ref (balanced)')
