"""Aggregate raw logs into one row per user and day (logged-in events only)."""
import pandas as pd, numpy as np, sys
PAGES = ["About","Add Friend","Add to Playlist","Cancel","Downgrade","Error","Help","Home","Logout",
         "NextSong","Roll Advert","Save Settings","Settings","Submit Downgrade","Submit Upgrade",
         "Thumbs Down","Thumbs Up","Upgrade","Cancellation Confirmation"]
def daily(path):
    cols=['userId','time','page','auth','sessionId','level','length','artist','registration','gender','userAgent','location']
    d=pd.read_parquet(path,columns=cols)
    n_all=len(d)
    d=d[d.auth.isin(['Logged In','Cancelled'])]          # train has no logged-out/guest events: drop them in test too
    print(path,'kept',len(d),'of',n_all)
    d['day']=d.time.dt.floor('D')
    g=d.groupby(['userId','day'])
    out=pd.crosstab([d.userId,d.day],d.page).reindex(columns=PAGES,fill_value=0)
    out.columns=['p_'+c.replace(' ','_') for c in out.columns]
    out['events']=g.size()
    out['sessions']=g.sessionId.nunique()
    out['listen_sec']=d[d.page=='NextSong'].groupby(['userId','day']).length.sum()
    out['artists']=g.artist.nunique()
    out['paid_events']=d[d.level=='paid'].groupby(['userId','day']).size()
    out['last_time']=g.time.max()
    out=out.fillna({'listen_sec':0,'paid_events':0})
    users=d.groupby('userId').agg(first_seen=('time','min'),registration=('registration','min'),
            gender=('gender','last'),userAgent=('userAgent','last'),location=('location','last'))
    return out.reset_index(), users
for name in ['train','test']:
    out,users=daily(f'../../baseline/{name}.parquet')
    out.to_parquet(f'daily_{name}.parquet'); users.to_parquet(f'users_{name}.parquet')
    print(name,out.shape,users.shape)
