"""Build Dataset 4 historical (Oct 21-31) and validation (Nov 3/6/10) snapshot tables for memo_tests/.

Replaces the untracked `exp2.py` exec() call with direct imports from `run.py` and `features.py`.
Requires `daily_train.parquet` and `users_train.parquet` from `build_daily.py`.
"""
import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
import pandas as pd
from features import build_life
import run

V = pd.to_datetime(['2018-11-03', '2018-11-06', '2018-11-10'])
cut = pd.date_range('2018-10-21', '2018-10-31', freq='1D')
tab = build_life(run.d, run.u, run.churn, cut, [3, 7, 14, 20])
val = build_life(run.d, run.u, run.churn, V, [3, 7, 14, 20])
tab.to_parquet('tab_e5.parquet')
val.to_parquet('val_e5.parquet')
print('Saved tab_e5.parquet', tab.shape, 'and val_e5.parquet', val.shape)
