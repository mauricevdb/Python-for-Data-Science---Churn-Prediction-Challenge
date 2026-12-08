import pandas as pd, numpy as np
r=pd.read_parquet('../../baseline/train.parquet',columns=['userId','sessionId','itemInSession','time','page','auth'])
r=r[r.auth=='Logged In'].sort_values(['userId','sessionId','itemInSession'])
pages=sorted(p for p in r.page.unique() if p not in ('Cancel','Cancellation Confirmation'))
print(len(pages),pages)
code={p:i for i,p in enumerate(pages)}
r['c']=r.page.map(code)
nxt=r.c.shift(-1); same=(r.userId.values==r.userId.shift(-1).values)&(r.sessionId.values==r.sessionId.shift(-1).values)
m=same&r.c.notna()&nxt.notna()
T=pd.DataFrame({'userId':r.userId[m].values,'day':r.time[m].dt.floor('D').values,'pair':(r.c[m]*len(pages)+nxt[m]).astype(int).values})
T=T.groupby(['userId','day','pair']).size().rename('n').reset_index()
T.to_parquet('trans_daily.parquet'); pd.Series(pages).to_csv('trans_pages.csv',index=False)
print(T.shape, T.n.sum())
