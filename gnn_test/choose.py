"""Daily selections with and without the GNN. Reads no list of test insiders. Usage: python choose.py FULL.npz NOGNN.npz OUT.npz"""
import sys; sys.path[:0]=['/root/ph/ro3_confirm2']; import numpy as np,pandas as pd,q18
r=lambda m:pd.DataFrame(m).rank(axis=1,method='average').to_numpy(); out={}
for tag,f in (('GNN',sys.argv[1]),('no GNN',sys.argv[2])):
    names,a,b,n=q18.matrices(np.load(f)); K=np.maximum(np.isfinite(b).sum(1),1)[:,None]; sa,sb,sn=map(q18.surprise,(a,b,n)); top=lambda p:q18.top(p)[50:]
    out|={'SBS|'+tag:top(q18.temporal(sa+sb+sn)),'Equal ranking|'+tag:top(r(a)/K+r(b)/K),'Adaptive score|'+tag:top(a),'Autoencoder|'+tag:top(b)}
    if tag=='GNN': N=names; act=np.isfinite(b)[50:]
    else: assert (N==names).all() and (act==np.isfinite(b)[50:]).all()
out['Counts with time']=top(q18.temporal(sn)); np.savez_compressed(sys.argv[3],names=N,active=act,keys=np.array(list(out)),sel=np.stack(list(out.values())))
