"""Literature-inspired feature families for every (user, cutoff) row of tab/val (and test at Nov 20)."""
import numpy as np, pandas as pd, sys
from scipy.special import gammaln, hyp2f1
from scipy.optimize import minimize
sys.path.insert(0,'.')
GATE=['p_Downgrade','p_Roll_Advert','p_Settings','p_Thumbs_Down']
PAGES=['p_About','p_Add_Friend','p_Add_to_Playlist','p_Downgrade','p_Error','p_Help','p_Home','p_Logout','p_NextSong','p_Roll_Advert','p_Save_Settings','p_Settings','p_Submit_Downgrade','p_Submit_Upgrade','p_Thumbs_Down','p_Thumbs_Up','p_Upgrade']
DAY0=pd.Timestamp('2018-10-01'); ND=51
def cube(d):
    users=np.array(sorted(d.userId.unique())); ui=pd.Series(np.arange(len(users)),index=users)
    k=((d.day-DAY0).dt.days).values; r=ui[d.userId].values
    C={}
    for c in PAGES+['events','sessions']:
        a=np.zeros((len(users),ND)); np.add.at(a,(r,k),d[c].values); C[c]=a
    C['gate']=sum(C[g] for g in GATE)
    return users,ui,C
def ent(p):
    p=np.where(p>0,p,1); return -(np.where(p<1,p*np.log(p),0)).sum(-1)
def slope(Y):
    n=Y.shape[1]; x=np.arange(n)-(n-1)/2; return (Y*x).sum(1)/(x**2).sum()
# ---------- BG/NBD (Fader, Hardie, Lee 2005) on active days ----------
def bg_ll(p,x,tx,T):
    r,al,a,b=np.exp(p)
    A1=gammaln(r+x)-gammaln(r)+r*np.log(al)
    A2=gammaln(a+b)+gammaln(b+x)-gammaln(b)-gammaln(a+b+x)
    A3=-(r+x)*np.log(al+T)
    A4=np.where(x>0,np.log(a)-np.log(np.maximum(b+x-1,1e-9))-(r+x)*np.log(al+tx),-np.inf)
    return -(A1+A2+np.logaddexp(A3,A4)).sum()
def bg_fit(x,tx,T):
    res=minimize(bg_ll,np.log([0.5,1,0.5,2]),args=(x,tx,T),method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-6,'fatol':1e-6})
    return np.exp(res.x)
def bg_pred(par,x,tx,T,t=10):
    r,al,a,b=par
    rat=np.exp((r+x)*(np.log(al+T)-np.log(al+tx)))
    den=1+np.where(x>0,(a/np.maximum(b+x-1,1e-9))*rat,0)
    palive=1/den
    z=t/(al+T+t)
    h=hyp2f1(r+x,b+x,a+b+x-1,z)
    ey=((a+b+x-1)/(a-1))*(1-((al+T)/(al+T+t))**(r+x)*h)/den
    return palive,ey
# ---------- sessions (raw log) ----------
def sessions(path):
    s=pd.read_parquet(path,columns=['userId','time','sessionId','auth'])
    s=s[s.auth.isin(['Logged In','Cancelled'])]
    g=s.groupby(['userId','sessionId']).time.agg(['min','max']).reset_index()
    return g.sort_values(['userId','min'])
def sess_feats(S,ids,t):
    w=S[(S['min']<t)&(S['min']>=t-pd.Timedelta('20D'))]
    gap=w.groupby('userId')['min'].diff().dt.total_seconds()/3600
    w=w.assign(gap=gap)
    agg=w.groupby('userId').agg(mu=('gap','mean'),sd=('gap','std'),mx=('gap','max'),last=('max','max'),n=('min','size'))
    agg=agg.reindex(ids)
    f=pd.DataFrame(index=ids)
    f['gap_mean_h']=agg.mu; f['gap_max_h']=agg.mx
    f['burstiness']=(agg.sd-agg.mu)/(agg.sd+agg.mu)
    f['log_overdue_ratio']=np.log1p(((t-agg['last']).dt.total_seconds()/3600)/agg.mu)
    f['gap_cv']=agg.sd/agg.mu
    return f
def family_rows(users,ui,C,first_k,ids,t,profile):
    k=int((t-DAY0).days); r=ui[ids].values
    E=C['events'][r]; G=C['gate'][r]
    f=pd.DataFrame(index=ids)
    # A trend (time-varying RFM / Periaez trend; AMEX last vs mean)
    for nm,key in [('events','events'),('songs','p_NextSong'),('ads','p_Roll_Advert'),('tdown','p_Thumbs_Down'),('gate','gate')]:
        f[f'A_slope14_{nm}']=slope(C[key][r][:,k-14:k])
    f['A_nslope14_events']=f.A_slope14_events/(E[:,k-14:k].mean(1)+1)
    f['A_log_last7_vs_prev7']=np.log((E[:,k-7:k].sum(1)+1)/(E[:,k-14:k-7].sum(1)+1))
    # B distributional aggregates of the daily series (AMEX style)
    W=E[:,k-20:k]
    f['B_std20']=W.std(1); f['B_max20']=W.max(1); f['B_cv20']=W.std(1)/(W.mean(1)+1e-9)
    f['B_maxshare20']=W.max(1)/(W.sum(1)+1e-9)
    lastact=np.where(W>0,np.arange(20),-1).max(1)
    f['B_last_active_events']=np.where(lastact>=0,W[np.arange(len(r)),np.maximum(lastact,0)],0)
    f['B_gate_std20']=G[:,k-20:k].std(1)
    # C regularity entropy (Kim et al. 2019): 15 days, m=5 periods of 3 days
    X=E[:,k-15:k]; tot=X.sum(1,keepdims=True)
    f['C_ent15']=np.where(tot[:,0]>0,ent(X/np.maximum(tot,1e-9))/np.log(15),0)
    P=X.reshape(len(r),5,3); pt=P.sum(2,keepdims=True)
    pe=np.where(pt[:,:,0]>0,ent(P/np.maximum(pt,1e-9))/np.log(3),0)
    f['C_ent_period_mean']=pe.mean(1)
    f['C_ent_change']=pe[:,4]-pe[:,3]
    f['C_ent_last_period']=pe[:,4]
    # F page-mix distance (Periaez action activity distance) + churner-profile LLR (Kim et al. cross-entropy idea)
    fk=first_k[r]
    life=np.stack([C[p][r][:,:k].sum(1) for p in PAGES],1); l7=np.stack([C[p][r][:,k-7:k].sum(1) for p in PAGES],1)
    ls=life/np.maximum(life.sum(1,keepdims=True),1); s7=l7/np.maximum(l7.sum(1,keepdims=True),1)
    f['F_mix_dist']=np.where(l7.sum(1)>0,np.sqrt(((ls-s7)**2).sum(1)),np.nan)
    l14=np.stack([C[p][r][:,k-14:k].sum(1) for p in PAGES],1)
    if profile is not None:
        llr=(l14*profile).sum(1)
        f['F_llr14']=llr; f['F_llr14_per_event']=llr/np.maximum(l14.sum(1),1)
    # G raw daily lags (AMEX "lag features")
    for j in range(1,8):
        f[f'G_events_lag{j}']=E[:,k-j]; f[f'G_gate_lag{j}']=G[:,k-j]
    # E BG/NBD inputs on active days
    act=(E[:,:k]>0)
    T=(k-fk).astype(float); last=np.where(act,np.arange(k),-1).max(1)
    x=act.sum(1)-1; tx=(last-fk).astype(float)
    f['_x']=np.maximum(x,0); f['_tx']=np.maximum(tx,0); f['_T']=np.maximum(T,1)
    return f,l14

def nbd_ll(p,x,T):
    r,al=np.exp(p)
    return -(gammaln(r+x)-gammaln(r)+r*np.log(al/(al+T))+x*np.log(T/(al+T))).sum()
def nbd_fit(x,T):
    return np.exp(minimize(nbd_ll,np.log([1,1]),args=(x,T),method='Nelder-Mead').x)
