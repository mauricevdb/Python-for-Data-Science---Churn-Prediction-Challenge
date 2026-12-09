import json, numpy as np, pandas as pd, sys
from pathlib import Path
for req in ('codes.txt', 'keys.json', 'variants.json', 'top_artists.csv'):
    if not Path(req).exists():
        raise FileNotFoundError(f'Missing local browser/export artifact: {req} (see wd2.js and memo_tests/README.md)')
codes=open('codes.txt').read().strip()
keys=json.load(open('keys.json')); v=json.load(open('variants.json'))
assert len(codes)==len(keys)
NAMES={'R':'Rock','P':'Pop','E':'Electronic','H':'Hip hop','S':'R&B, soul, funk','C':'Country','M':'Metal','K':'Punk, emo','J':'Jazz, blues','X':'Classical, score','G':'Reggae, ska','L':'Latin','F':'Folk, singer-songwriter','O':'Other'}
raw2={}
for k,c in zip(keys,codes):
    if c!='.' and v[k] not in raw2: raw2[v[k]]=c
top=pd.read_csv('top_artists.csv')
tr=pd.read_parquet('../../../baseline/train.parquet',columns=['userId','page','artist'])
churners=set(tr.loc[tr.page=='Cancellation Confirmation','userId'])
s=tr[tr.page=='NextSong'][['userId','artist']]
N=len(s); top800=set(top.artist.head(800))
s['g']=s.artist.map(raw2)
cov_top800=s.artist.isin(top800).mean(); cov=s.g.notna().mean()
print('plays %d | top-800 artists share %.3f | plays with a genre %.3f | artists with genre %d of 800'%(N,cov_top800,cov,sum(a in raw2 for a in top.artist.head(800))))
g=s.dropna(subset=['g'])
sh=g.g.value_counts(normalize=True)
out=pd.DataFrame({'genre':[NAMES[c] for c in sh.index],'share':sh.values.round(4)})
g['churner']=g.userId.isin(churners)
cs=g.groupby('churner').g.value_counts(normalize=True).unstack(0).fillna(0)
out['share_churners']=cs[True].reindex(sh.index).values.round(4); out['share_stayers']=cs[False].reindex(sh.index).values.round(4)
print(out.to_string(index=False))
# per-user overdispersion: is a user's genre mix more spread than iid draws from the global list would give?
u=g.groupby('userId').g.value_counts().unstack(fill_value=0); n=u.sum(1)
keep=n>=50; u=u[keep]; n=n[keep]
for c in ['R','P','E','H','C']:
    p=sh[c]; obs=(u[c]/n).var(); exp=(p*(1-p)/n).mean()
    print('%s: var of user share %.6f vs iid expectation %.6f ratio %.2f'%(NAMES[c],obs,exp,obs/exp))
# association with churn given activity: logistic of churn on genre shares + log plays
import statsmodels.api as sm
Y=u.index.isin(churners).astype(int); Xs=(u.div(n,axis=0))[['R','P','E','H','C','S','M']].copy(); Xs['log_plays']=np.log(n)
fit=sm.Logit(Y,sm.add_constant(Xs)).fit(disp=0)
print(fit.summary2().tables[1][['Coef.','P>|z|']].round(3).to_string())
print('churners',Y.sum(),'users',len(Y))
# Coldplay and top artists
a=s.groupby('artist').agg(plays=('userId','size'),songs=('artist','size'))
json.dump({'shares':out.to_dict('records'),'coverage_plays':round(cov,4),'top800_share':round(cov_top800,4)},open('genre_shares.json','w'),indent=1)
