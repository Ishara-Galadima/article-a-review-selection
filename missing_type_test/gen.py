"""Wrapper round the locked generator. Usage: python gen.py INPUTS OUT SEALED SEED [COHORTS]"""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/ro3_confirm2')
import pandas as pd,generate_cohorts as g
from pathlib import Path
i,o,s,seed=sys.argv[1:5]; six=g.TYPES+g.NEW
if len(sys.argv)>5: g.COHORTS=int(sys.argv[5])
g.TYPES,g.NEW,g.CONFIRMED=six,[],[k for k in six for _ in range(3)]
sys.argv=['gen','--inputs',i,'--out',o,'--sealed',s,'--seed',seed]; g.main()
a=pd.read_csv(Path(s)/'SEALED_changed_accounts.csv',dtype={'user':str}); a=a[a.type.str.startswith('confirmed_')]   # the examples given to the methods
for c,q in a.groupby('cohort'): q.assign(type=q.type.str[10:])[['user','type']].to_csv(Path(o)/f'cohort{c+1}_confirmed_types.csv',index=False)
