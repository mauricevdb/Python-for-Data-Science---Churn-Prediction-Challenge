# 2-day checkpoints WITH the unlock: train on cutoffs up to 2 days before the validation date (complete bins only)
from common_cv import *
from pathlib import Path
CH=run.churn
full=pd.read_parquet('tab_full.parquet' if Path('tab_full.parquet').exists() else '../dataset4_historical.parquet')
span=np.ceil(full.days_since_first_seen).clip(lower=1)
full['cum_ads']=full.life_p_Roll_Advert_per_day*span; full['cum_thumbs_down']=full.life_p_Thumbs_Down_per_day*span; full['log_cum_ads']=np.log1p(full.cum_ads)
REFH=[c for c in REF if c in full.columns]; print(len(REF),len(REFH),flush=True)
def wk(days): return ((days.dayofweek>=5).astype(float)+((days+pd.Timedelta('1D')).dayofweek>=5).astype(float))/2
def expand(df,vd):
    t2c=((df.index.map(CH)-df.cutoff.values)/pd.Timedelta('1D')).values.astype(float); parts=[]
    for j in range(5):
        ok=(~(t2c<2*j))&((df.cutoff+pd.Timedelta(days=2*(j+1)))<=vd).values
        s=df.loc[ok,REFH].copy(); s['bin']=j; s['bin_weekend_frac']=wk(pd.to_datetime(df.cutoff[ok].values)+pd.Timedelta(days=2*j))
        tt=t2c[ok]; s['yb']=((tt>=2*j)&(tt<2*j+2)).astype(int); parts.append(s)
    return pd.concat(parts)
def p10(model,Xva):
    h=np.ones(len(Xva))
    for j in range(5):
        Z=Xva[REFH].copy(); Z['bin']=j; Z['bin_weekend_frac']=wk(pd.to_datetime(Xva.cutoff.values)+pd.Timedelta(days=2*j)); h*=1-model.predict_proba(Z)[:,1]
    return 1-h
rows=[]
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        tr=full[full.index.isin(dev[a])]; Xva=full[full.index.isin(dev[b])&(full.cutoff==vd)]; y=Xva.y.values
        old=tr[tr.cutoff+H<=vd]; A=old[REFH]; B=Xva[REFH]
        score(rows,k,'A ref (binary, cutoffs to vd-10)',vd,y,(lr(A).fit(A,old.y).predict_proba(B)[:,1]+gb(A).fit(A,old.y).predict_proba(B)[:,1])/2)
        E=expand(tr[tr.cutoff+pd.Timedelta('2D')<=vd],vd); XE=E.drop(columns='yb')
        m1=lr(XE,None).fit(XE,E.yb); m2=gb(XE,None).fit(XE,E.yb)
        score(rows,k,'C 2-day hazard + extra cutoffs to vd-2',vd,y,(p10(m1,Xva)+p10(m2,Xva))/2)
        score(rows,k,'C lgbm only',vd,y,p10(m2,Xva))
        print(k,vd.date(),len(A),len(XE),flush=True)
report(rows,'A ref (binary, cutoffs to vd-10)')
