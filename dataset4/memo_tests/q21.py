# Kitchen sink: do the small "not kept" deltas add up when combined?
from common_cv import *
T=pd.read_parquet('trans_daily.parquet'); P=17; D1=pd.Timedelta('1D')
cuts=sorted(set(tab.cutoff.unique())|set(VDS)); W={}
for t in cuts:
    W[pd.Timestamp(t)]=T[(T.day>=t-20*D1)&(T.day<t)].groupby(['userId','pair']).n.sum().unstack(fill_value=0).reindex(columns=range(P*P),fill_value=0)
def em(N,K,lam=10,it=150,seed=0):
    n,Rr,C=N.shape; pooled=N.sum(0)+1e-9; pooled=pooled/pooled.sum(1,keepdims=True)
    rs=np.random.default_rng(seed); g=rs.dirichlet(np.ones(K),n); Nf=N.reshape(n,-1)
    for _ in range(it):
        ck=np.einsum('nk,nrc->krc',g,N); th=(ck+lam*pooled)/(ck.sum(2,keepdims=True)+lam); pi=g.mean(0)
        ll=Nf@np.log(th.reshape(K,-1)).T+np.log(pi); ll-=ll.max(1,keepdims=True); g=np.exp(ll); g/=g.sum(1,keepdims=True)
    return th,pi
def post(N,th,pi):
    Nf=N.reshape(len(N),-1); ll=Nf@np.log(th.reshape(len(pi),-1)).T+np.log(pi); ll-=ll.max(1,keepdims=True); g=np.exp(ll); g/=g.sum(1,keepdims=True)
    g[Nf.sum(1)==0]=np.nan; return g
def mats(t,ids): return W[pd.Timestamp(t)].reindex(ids).fillna(0).values.reshape(len(ids),P,P)
def enc(df,th,pi,K=3):
    out=np.full((len(df),K),np.nan)
    for t in df.cutoff.unique():
        m=(df.cutoff==t).values; out[m]=post(mats(t,df.index[m]),th,pi)
    return pd.DataFrame(out,index=df.index,columns=[f'mk{k}' for k in range(K)])
for t in (tab,val):
    span=np.ceil(t.days_since_first_seen).clip(lower=1)
    for nm,c in (('errors','life_p_Error_per_day'),('help','life_p_Help_per_day')): t[f'cum_{nm}']=t[c]*span
EXTRA=[c for c in tab.columns if any(k in c for k in ('days_since_last','share_14d','cum_downgrade','cum_settings','paid_now','plan_change','cum_errors','cum_help'))]
print(len(EXTRA),'extra columns:',EXTRA,flush=True)
rows=[]
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
        Xtr=tab.loc[trm]; Xva=val.loc[vam]; ytr=Xtr.y; y=Xva.y.values
        last=Xtr.cutoff.max(); th,pi=em(mats(last,Xtr.index[Xtr.cutoff==last]),3)
        A=Xtr[REF]; B=Xva[REF]
        A2=pd.concat([Xtr[REF+EXTRA].reset_index(drop=True),enc(Xtr,th,pi).reset_index(drop=True)],axis=1); B2=pd.concat([Xva[REF+EXTRA].reset_index(drop=True),enc(Xva,th,pi).reset_index(drop=True)],axis=1)
        score(rows,k,'A reference (v13 features)',vd,y,(lr(A).fit(A,ytr).predict_proba(B)[:,1]+gb(A).fit(A,ytr).predict_proba(B)[:,1])/2)
        score(rows,k,'B all not-kept features together',vd,y,(lr(A2).fit(A2,ytr.values).predict_proba(B2)[:,1]+gb(A2).fit(A2,ytr.values).predict_proba(B2)[:,1])/2)
        score(rows,k,'C all together + no class weights',vd,y,(lr(A2,None).fit(A2,ytr.values).predict_proba(B2)[:,1]+gb(A2,None).fit(A2,ytr.values).predict_proba(B2)[:,1])/2)
    print('fold',k,flush=True)
report(rows,'A reference (v13 features)')
