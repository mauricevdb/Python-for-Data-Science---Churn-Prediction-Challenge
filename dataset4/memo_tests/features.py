import pandas as pd, numpy as np
D=pd.Timedelta('1D'); H=pd.Timedelta('10D')
def load(name):
    d=pd.read_parquet(f'daily_{name}.parquet'); u=pd.read_parquet(f'users_{name}.parquet')
    return d,u
COUNT_COLS=None
def window_feats(d, ids, t, w):
    s=d[(d.day>=t-w*D)&(d.day<t)]
    num=s.drop(columns=['day','last_time']).groupby('userId').sum()
    num['active_days']=s.groupby('userId').size()
    num=num.reindex(ids).fillna(0)
    f=pd.DataFrame(index=ids)
    for c in num.columns: f[f'{c}_{w}d']=num[c]
    songs=num['p_NextSong'].replace(0,np.nan)
    f[f'thumbs_down_per_song_{w}d']=num['p_Thumbs_Down']/songs
    f[f'thumbs_up_per_song_{w}d']=num['p_Thumbs_Up']/songs
    f[f'ads_per_song_{w}d']=num['p_Roll_Advert']/songs
    f[f'paid_share_{w}d']=num['paid_events']/num['events'].replace(0,np.nan)
    f[f'events_per_active_day_{w}d']=num['events']/num['active_days'].replace(0,np.nan)
    return f
def snapshot(d,u,ids,t,windows,extra=True):
    parts=[window_feats(d,ids,t,w) for w in windows]
    f=pd.concat(parts,axis=1)
    if len(windows)>1 and extra:
        w0,w1=windows[0],windows[1]
        # trend: activity share of the most recent sub-window
        f['recent_share_events']=f[f'events_{w0}d']/f[f'events_{w1}d'].replace(0,np.nan)
    past=d[d.day<t]
    last=past.groupby('userId').last_time.max().reindex(ids)
    f['recency_h']=((t-last).dt.total_seconds()/3600)
    f['account_age_d']=(t-u.loc[ids,'registration']).dt.total_seconds()/86400
    f['days_since_first_seen']=(t-u.loc[ids,'first_seen']).dt.total_seconds()/86400
    f['gender']=u.loc[ids,'gender'].fillna('unknown').values
    ua=u.loc[ids,'userAgent'].fillna('')
    f['device']=np.select([ua.str.contains('iPhone'),ua.str.contains('iPad'),ua.str.contains('Android'),ua.str.contains('Macintosh'),ua.str.contains('Windows'),ua.str.contains('Linux')],
                          ['iPhone','iPad','Android','Mac','Windows','Linux'],'other')
    f['browser']=np.select([ua.str.contains('Firefox'),ua.str.contains('Chrome'),ua.str.contains('Safari'),ua.str.contains('MSIE|Trident')],['Firefox','Chrome','Safari','IE'],'other')
    return f
def build(d,u,churn,cutoffs,windows,extra=True):
    rows=[]
    for t in cutoffs:
        ok=(u.first_seen<t)
        if churn is not None:
            cd=churn.reindex(u.index)
            ok&=cd.isna()|(cd>=t)
        ids=u.index[ok]
        f=snapshot(d,u,ids,t,windows,extra)
        if churn is not None:
            cd=churn.reindex(ids)
            f['y']=((cd>=t)&(cd<t+H)).astype(int).values
        f['cutoff']=t
        rows.append(f)
    return pd.concat(rows)

def lifetime_feats(d, ids, t):
    """Whole visible history before t, as per-day rates so different history lengths stay comparable."""
    s=d[d.day<t]
    num=s.drop(columns=['day','last_time']).groupby('userId').sum().reindex(ids).fillna(0)
    first=s.groupby('userId').day.min().reindex(ids)
    span=((t-first).dt.days).clip(lower=1).fillna(1)
    f=pd.DataFrame(index=ids)
    for c in ['events','p_NextSong','p_Thumbs_Down','p_Thumbs_Up','p_Roll_Advert','p_Error','p_Help','p_Add_Friend','p_Add_to_Playlist','p_Downgrade','p_Upgrade','sessions','listen_sec']:
        f[f'life_{c}_per_day']=num[c]/span
    f['life_active_day_share']=s.groupby('userId').size().reindex(ids).fillna(0)/span
    f['life_thumbs_down_per_song']=num['p_Thumbs_Down']/num['p_NextSong'].replace(0,np.nan)
    f['life_paid_share']=num['paid_events']/num['events'].replace(0,np.nan)
    return f
def build_life(d,u,churn,cutoffs,windows):
    t=build(d,u,churn,cutoffs,windows)
    parts=[]
    for c in cutoffs:
        m=t.cutoff==c
        parts.append(lifetime_feats(d,t.index[m],c).set_index(t.index[m]))
    L=pd.concat(parts); L.index=t.index
    # recent vs lifetime ratio: is the user slowing down?
    t=pd.concat([t,L],axis=1)
    t['events7_vs_life']=(t['events_7d']/7)/t['life_events_per_day'].replace(0,np.nan)
    return t
