import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for req in ('codes.txt', 'keys.json', 'variants.json'):
    if not Path(req).exists():
        raise FileNotFoundError(f'Missing local browser/export artifact: {req} (see wd2.js and memo_tests/README.md)')
codes=open('codes.txt').read().strip(); keys=json.load(open('keys.json')); v=json.load(open('variants.json'))
raw2={}
for k,c in zip(keys,codes):
    if c!='.' and v[k] not in raw2: raw2[v[k]]=c
tr=pd.read_parquet('../../../baseline/train.parquet',columns=['userId','page','artist','sessionId','ts'])
s=tr[tr.page=='NextSong'].sort_values(['userId','ts'],kind='stable')
s['g']=s.artist.map(raw2)
# consecutive songs in a session: same genre?
same_ses=(s.userId==s.userId.shift())&(s.sessionId==s.sessionId.shift())
both=same_ses&s.g.notna()&s.g.shift().notna()
p=s.g.value_counts(normalize=True)
print('next song same genre %.4f vs random %.4f (pairs %d)'%((s.g==s.g.shift())[both].mean(),(p**2).sum(),both.sum()))
g=s.dropna(subset=['g'])
U=g.groupby('userId').g.value_counts().unstack(fill_value=0); n=U.sum(1); U=U[n>=300]; n=n[n>=300]
S=U.div(n,axis=0).values
rng=np.random.default_rng(0); P=p.reindex(U.columns).values; P=P/P.sum()
Sim=np.vstack([rng.multinomial(int(k),P) for k in n.values])/n.values[:,None]
print('users with 300+ tagged plays',len(U))
ev=lambda X:np.sort(np.linalg.eigvalsh(np.cov((X-X.mean(0)).T)))[::-1][:4]
print('top 4 PCA eigenvalues x1e4  real',np.round(ev(S)*1e4,3),' random listeners',np.round(ev(Sim)*1e4,3))
for k in (2,3,4,6):
    out=[]
    for X in (S,Sim):
        Z=(X-X.mean(0))/X.std(0); km=KMeans(k,n_init=4,random_state=0).fit(Z)
        out.append((km.inertia_/((Z**2).sum()), silhouette_score(Z,km.labels_,sample_size=4000,random_state=0)))
    print('k=%d  share of variance left: real %.3f random %.3f | silhouette real %.3f random %.3f'%(k,out[0][0],out[1][0],out[0][1],out[1][1]))
# biggest fan of each genre vs what random draws would give
z=(S-P)/np.sqrt(P*(1-P)/n.values[:,None]); zs=(Sim-P)/np.sqrt(P*(1-P)/n.values[:,None])
print('users more than 3 sd from the global mix in any genre: real %.4f random %.4f'%((np.abs(z)>3).any(1).mean(),(np.abs(zs)>3).any(1).mean()))
C=np.corrcoef(S.T); Cs=np.corrcoef(Sim.T); print('max |corr| between genre shares, real %.3f random %.3f'%(np.abs(C-np.eye(len(C))).max(),np.abs(Cs-np.eye(len(Cs))).max()))
json.dump({'pca_real':list(np.round(ev(S)*1e4,3)),'pca_random':list(np.round(ev(Sim)*1e4,3))},open('clusters.json','w'))
