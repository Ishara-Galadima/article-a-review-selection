import sys,numpy as np,pandas as pd
sys.path.insert(0,'/mnt/project-files/thesis/ro3_confirm2'); import q18
def one(p):
    z=dict(np.load(p,allow_pickle=True)); names,P=q18.policies(z); y=np.zeros(P['Q18'].shape,bool)
    m=(z['day']>=200)&(z['y']>0); i=pd.Index(names).get_indexer(z['user'].astype(str)[m]); y[z['day'][m]-150,i]=True
    n=y.sum(0); u=n>0; r=p.split('/')[-1][2:-4]
    return pd.concat([pd.DataFrame(dict(run=r,user=names[u],policy=k,share=(y&f).sum(0)[u]/n[u],hits=(y&f).sum(0)[u])) for k,f in P.items() if k in('Q18','Q18_no_counts')])
import glob
fs=[f'/tmp/v_{r}_{l}_{d}.npz' for r in('r42','r52') for l,d in [(0,0)]+[(l,d) for l in(1,2,3,4) for d in(1,2,3)]]
from multiprocessing import Pool
with Pool(3) as q: pd.concat(q.map(one,fs)).to_csv('/tmp/q18v/q18.csv',index=False)
