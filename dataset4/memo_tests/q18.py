from common_cv import *
T=pd.read_parquet('trans_daily.parquet'); P=17; D1=pd.Timedelta('1D')
cuts=sorted(set(tab.cutoff.unique())|set(VDS))
W={}
for t in cuts:
    s=T[(T.day>=t-20*D1)&(T.day<t)].groupby(['userId','pair']).n.sum().unstack(fill_value=0).reindex(columns=range(P*P),fill_value=0)
    W[pd.Timestamp(t)]=s
print('windows built',flush=True)
def em(N,K,lam=10,it=150,seed=0):
    # N: (n,R,C) counts; mixture of K row-stochastic matrices with shrinkage to pooled rows
    n,Rr,C=N.shape; pooled=N.sum(0)+1e-9; pooled=pooled/pooled.sum(1,keepdims=True)
    rs=np.random.default_rng(seed); g=rs.dirichlet(np.ones(K),n); Nf=N.reshape(n,-1)
    for _ in range(it):
        ck=np.einsum('nk,nrc->krc',g,N); th=(ck+lam*pooled)/(ck.sum(2,keepdims=True)+lam); pi=g.mean(0)
        ll=Nf@np.log(th.reshape(K,-1)).T+np.log(pi); ll-=ll.max(1,keepdims=True); g=np.exp(ll); g/=g.sum(1,keepdims=True)
    return th,pi
def post(N,th,pi):
    Nf=N.reshape(len(N),-1); ll=Nf@np.log(th.reshape(len(pi),-1)).T+np.log(pi); ll-=ll.max(1,keepdims=True); g=np.exp(ll); g/=g.sum(1,keepdims=True)
    g[Nf.sum(1)==0]=np.nan; return g
def mats(t,ids,kind):
    s=W[pd.Timestamp(t)].reindex(ids).fillna(0).values.reshape(len(ids),P,P)
    return s.sum(2)[:,None,:] if kind=='B' else s
FROM=[9,14,11,3]  # Roll Advert, Thumbs Down, Settings, Downgrade
def direct(df):
    out=np.full((len(df),len(FROM)*P),np.nan)
    for t in df.cutoff.unique():
        m=(df.cutoff==t).values; s=W[pd.Timestamp(t)].reindex(df.index[m]).fillna(0).values.reshape(-1,P,P)[:,FROM,:]
        rsum=s.sum(2,keepdims=True); out[m]=(s/np.where(rsum==0,np.nan,rsum)).reshape(m.sum(),-1)
    return pd.DataFrame(out,index=df.index,columns=[f'tr_{a}_{b}' for a in FROM for b in range(P)])
DT=direct(tab); DV=direct(val)
def enc(df,th,pi,kind,K):
    out=np.full((len(df),K),np.nan)
    for t in df.cutoff.unique():
        m=(df.cutoff==t).values; out[m]=post(mats(t,df.index[m],kind),th,pi)
    return pd.DataFrame(out,index=df.index,columns=[f'{kind}{k}' for k in range(K)])
rows=[]; K=3
for k,(a,b) in enumerate(FOLDS):
    for vd in VDS:
        trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
        Xtr=tab.loc[trm]; Xva=val.loc[vam]; ytr=Xtr.y; y=Xva.y.values
        last=Xtr.cutoff.max(); fit_ids=Xtr.index[Xtr.cutoff==last]
        feats={}
        for kind in ('B','C'):
            th,pi=em(mats(last,fit_ids,kind),K)
            feats[kind]=(enc(Xtr,th,pi,kind,K),enc(Xva,th,pi,kind,K))
        feats['D']=(DT[trm],DV[vam])
        arms={'A ref':(),'B orderless mixture':('B',),'C Markov user types':('C',),'D direct transition rates':('D',),'C+D':('C','D')}
        for n,ks in arms.items():
            A=pd.concat([Xtr[REF]]+[feats[x][0].reset_index(drop=True).set_index(Xtr.index) for x in ks],axis=1)
            B=pd.concat([Xva[REF]]+[feats[x][1].reset_index(drop=True).set_index(Xva.index) for x in ks],axis=1)
            p=(lr(A).fit(A,ytr).predict_proba(B)[:,1]+gb(A).fit(A,ytr).predict_proba(B)[:,1])/2
            score(rows,k,n,vd,y,p)
        if k==0 and vd==VDS[-1]:
            print('Markov type sizes',np.round(pi,3)); names=pd.read_csv('trans_pages.csv').iloc[:,0].tolist()
            ce=feats['C'][1]; print('val churn rate by argmax type:',pd.Series(y).groupby(ce.values.argmax(1) if not np.isnan(ce.values).all() else 0).mean().round(4).to_dict())
    print('fold',k,flush=True)
report(rows,'A ref')
