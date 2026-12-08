import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
exec(open('exp2.py').read().split('R={}')[0])
from features import build_life
import run
R={}
V=pd.to_datetime(['2018-11-03','2018-11-06','2018-11-10'])
cut=pd.date_range('2018-10-21','2018-10-31',freq='1D')
tab=build_life(d,u,churn,cut,[3,7,14,20]); val=build_life(d,u,churn,V,[3,7,14,20])
tab.to_parquet('tab_e5.parquet'); val.to_parquet('val_e5.parquet')
R['E5']=evaluate2(tab,'E5 = E3 + lifetime rates',which=('logreg','hgb','lgbm'),val=val)
json.dump(R,open('exp3.json','w'),indent=1)
