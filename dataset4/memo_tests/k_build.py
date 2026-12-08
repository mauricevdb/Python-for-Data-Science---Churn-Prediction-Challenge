import pandas as pd, numpy as np
d=pd.read_parquet('../../baseline/train.parquet',columns=['userId','time','page','auth','level'])
d=d[d.auth.isin(['Logged In','Cancelled'])&(d.level=='paid')&d.page.isin(['NextSong','Roll Advert'])]
d['ad']=(d.page=='Roll Advert').astype(np.int32); d['song']=1-d.ad; d=d[['userId','time','ad','song']]
d['userId']=d.userId.astype(str)
def build(df):
    out=[]
    for t,g in df.groupby('cutoff'):
        ids=g.index.astype(str)
        L=d[d.time<t].groupby('userId')[['ad','song']].sum().reindex(ids)
        W=d[(d.time<t)&(d.time>=t-pd.Timedelta('20D'))].groupby('userId')[['ad','song']].sum().reindex(ids)
        f=pd.DataFrame(index=g.index)
        f['K_paid_ads_per_100_songs_life']=(L.ad/L.song.replace(0,np.nan)*100).values
        f['K_paid_ads_per_100_songs_20d']=(W.ad/W.song.replace(0,np.nan)*100).values
        f['K_paid_ads_20d']=W.ad.fillna(0).values
        f['cutoff']=t; out.append(f); print(t.date(),flush=True)
    return pd.concat(out)
tab=pd.read_parquet('tab_e5x.parquet'); val=pd.read_parquet('val_e5x.parquet')
build(tab).to_parquet('k_tab.parquet'); build(val).to_parquet('k_val.parquet'); print('done')
