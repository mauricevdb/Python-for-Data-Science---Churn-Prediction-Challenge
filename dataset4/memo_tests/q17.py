import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import run; from run import *; from sklearn.model_selection import KFold
D1=pd.Timedelta('1D')
tab=pd.read_parquet('tab_e5.parquet'); val=pd.read_parquet('val_e5.parquet')
def extra(df,dd):
    parts=[]
    for t in sorted(df.cutoff.unique()):
        ids=df.index[df.cutoff==t]; past=dd[dd.day<t]; l14=past[past.day>=t-14*D1]
        act=l14.groupby('userId').size().reindex(ids).replace(0,np.nan)
        a=pd.DataFrame(index=ids)
        for nm,c in (('ads','p_Roll_Advert'),('thumbs_down','p_Thumbs_Down'),('downgrade','p_Downgrade'),('settings','p_Settings')):
            last=past[past[c]>0].groupby('userId').day.max().reindex(ids); a[f'{nm}_days_since_last']=(t-last).dt.days
            a[f'{nm}_active_day_share_14d']=l14[l14[c]>0].groupby('userId').size().reindex(ids,fill_value=0)/act
        for nm,c in (('downgrade','p_Downgrade'),('settings','p_Settings')):
            a[f'cum_{nm}']=past.groupby('userId')[c].sum().reindex(ids).fillna(0)
        lastday=past.sort_values('day').groupby('userId').tail(1).set_index('userId').reindex(ids)
        a['paid_now']=(lastday.paid_events/lastday.events>0.5).astype(float)
        ch=past[(past.p_Submit_Upgrade>0)|(past.p_Submit_Downgrade>0)].groupby('userId').day.max().reindex(ids)
        a['days_since_plan_change']=(t-ch).dt.days
        a['cutoff']=t; parts.append(a)
    E=pd.concat(parts).set_index('cutoff',append=True).reindex(pd.MultiIndex.from_arrays([df.index,df.cutoff]))
    for c in E.columns: df[c]=E[c].values
for t in (tab,val):
    span=np.ceil(t.days_since_first_seen).clip(lower=1)
    t['cum_ads']=t.life_p_Roll_Advert_per_day*span; t['cum_thumbs_down']=t.life_p_Thumbs_Down_per_day*span; t['log_cum_ads']=np.log1p(t.cum_ads)
    extra(t,d)
ref=[c for c in tab.columns if c not in ('y','cutoff') and not any(k in c for k in ('days_since_last','share_14d','cum_downgrade','cum_settings','paid_now','plan_change'))]
MA=['ads_days_since_last','thumbs_down_days_since_last','ads_active_day_share_14d','thumbs_down_active_day_share_14d']
GW=['downgrade_days_since_last','settings_days_since_last','downgrade_active_day_share_14d','settings_active_day_share_14d','cum_downgrade','cum_settings']
PL=['paid_now','days_since_plan_change']
cands={'ref (v13 features)':ref,'+ Maurice recency/persistence':ref+MA,'+ same for Downgrade/Settings':ref+GW,'+ plan now / days since plan change':ref+PL,'+ all':ref+MA+GW+PL}
C3=['gender','device','browser']
def lr(X): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),C3),(make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),[c for c in X.columns if c not in C3])),LogisticRegression(class_weight='balanced',max_iter=3000,C=0.1))
def gb(X): return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),C3),remainder='passthrough'),LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=200,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,subsample_freq=1,class_weight='balanced',random_state=42,verbosity=-1,n_jobs=4))
users=np.array(sorted(u.index)); rng=np.random.default_rng(2026); rng.shuffle(users); dev=users[int(0.15*len(users)):]
rows=[]
for k,(a,b) in enumerate(KFold(5,shuffle=True,random_state=1).split(dev)):
    for n,cols in cands.items():
        for vd in pd.to_datetime(['2018-11-03','2018-11-06','2018-11-10']):
            trm=tab.index.isin(dev[a])&(tab.cutoff+H<=vd); vam=val.index.isin(dev[b])&(val.cutoff==vd)
            Xtr=tab.loc[trm,cols]; ytr=tab.loc[trm,'y']; Xva=val.loc[vam,cols]; y=val.loc[vam,'y'].values
            p=(lr(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1]+gb(Xtr).fit(Xtr,ytr).predict_proba(Xva)[:,1])/2
            r={'fold':k,'model':n,'vd':vd,'auc':roc_auc_score(y,p)}
            for s in (0.40,0.45,0.50): r[f'ba{int(s*100)}']=balanced_accuracy_score(y,p>=np.quantile(p,1-s))
            rows.append(r)
    print('fold',k,flush=True)
R=pd.DataFrame(rows).groupby(['fold','model']).mean(numeric_only=True).reset_index()
R['d45']=R.ba45-R.groupby('fold').ba45.transform(lambda s: s[R.loc[s.index,'model'].str.startswith('ref')].iloc[0])
print(R.groupby('model')[['ba40','ba45','ba50','auc','d45']].agg(['mean','std']).round(4).to_string())
print('wins vs ref (of 5 folds):',R[R.d45>0].groupby('model').size().to_dict())
tab.to_parquet('tab_e5x.parquet'); val.to_parquet('val_e5x.parquet')
