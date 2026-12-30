"""ATBIF scores for one cohort WITHOUT the 64 learned GNN values. All other steps are the locked pipeline.
Usage (in ro3_confirm2): python nognn.py EDGES CONFIRMED OUT"""
import sys,os; os.chdir('/root/ph/ro3_confirm2'); sys.path[:0]=['/root/ph/ro3_confirm2']
import run_test as R, pipeline as P; from pipeline import *
P.wrg=lambda w,g,fit=None,epochs=0,log=print:(np.zeros((len(w),0),np.float32),None)
torch.set_num_threads(1); a=sys.argv[1:4]
g=pd.read_csv(a[0],dtype={'user':str,'pc':str}); g['day']+=R.ORIGIN; Q=pd.read_csv(U+'PhD-Thesis/RO3_STAGE2_2026-12-24/inputs/profiles_r62.csv',dtype=str).fillna('UNKNOWN')
w=windows(g); c=pd.read_csv(a[1],dtype={'user':str}); y=pd.MultiIndex.from_frame(w[['user','day']]).isin(pd.MultiIndex.from_arrays([c.user,c.day+R.ORIGIN])).astype(int); assert y.sum()==len(c)
s,_=P.score(w,g,Q,None,y,lambda *v:print(*v,flush=True)); print('features',s['C'].shape); s['C']=s['C'][:,:1]; np.savez_compressed(a[2],**s)
