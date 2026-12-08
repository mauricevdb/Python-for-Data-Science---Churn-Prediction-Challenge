import pandas as pd, numpy as np
from scipy import stats
R=pd.read_parquet('q28_cells.parquet')
R['fam']=R.model.str.split(' \| ').str[0]; R['arm']=np.where(R.model.str.contains('placebo'),'placebo',np.where(R.model=='base','base','real'))
out=[]
for kind in ['blend','lgbm']:
    S=R[R.kind==kind].groupby(['fold','model','fam','arm'])[['ba45','auc']].mean().reset_index()
    base=S[S.arm=='base'].set_index('fold')
    for fam in [f for f in S.fam.unique() if f!='base']:
        real=S[(S.fam==fam)&(S.arm=='real')].set_index('fold'); pl=S[(S.fam==fam)&(S.arm=='placebo')].groupby('fold')[['ba45','auc']].mean()
        row={'kind':kind,'family':fam}
        for m in ['ba45','auc']:
            d_rb=(real[m]-base[m])*100; d_rp=(real[m]-pl[m])*100
            row[f'{m}_vs_base_pp']=d_rb.mean().round(2); row[f'{m}_vs_placebo_pp']=d_rp.mean().round(2)
            row[f'{m}_wins']=int((d_rp>0).sum())
            t=stats.ttest_1samp(d_rp,0,alternative='greater'); row[f'{m}_p']=round(t.pvalue,3)
        out.append(row)
T=pd.DataFrame(out)
for kind in ['blend','lgbm']:
    t=T[T.kind==kind].copy()
    # Holm on BA p-values (exploratory rule)
    p=t.ba45_p.values; o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for i,j in enumerate(o): run=max(run,(m-i)*p[j]); adj[j]=min(1,run)
    t['ba45_p_holm']=adj.round(3)
    print(kind); print(t.drop(columns='kind').to_string(index=False)); print()
b=R[(R.model=='base')].groupby('kind')[['ba45','auc']].mean().round(4); print('base',b.to_dict())
