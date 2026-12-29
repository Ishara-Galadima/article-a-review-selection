"""Second RO3 confirmation test, scoring. Step 1 'score' reads one cohort's activity and its confirmed
incidents from days 150-174. Step 2 'decide' writes the locked daily reviews.
Neither step reads the sealed insider list; 'decide' never prints a detection result."""
import sys,hashlib; sys.path[:0]=['../ro3_variation','../ro3_stage1']
from pipeline import *; import evaluate as V; from ro3_core import *; import q18
ORIGIN=14611  # day 0 of the r6.2 counts = 2 January 2010
class T(V.R):
    """A cohort without labels."""
    def __init__(s,path):
        keep=V.np.load; z=dict(keep(path)); z['y']=np.zeros(len(z['day']),int); np.load=lambda *_a,**_k:z
        try: V.R.__init__(s,'r52',0,0)
        finally: np.load=keep
def average(r,path):
    """Simple average: standardise SABM on days 150-174, add the autoencoder score (already standardised), take the mean."""
    z=V.np.load(path); d=z['day']; o=np.lexsort((z['user'],d)); a,b,d=z['sabm'][o],z['ae'][o],d[o]; c=(d>=150)&(d<175); k=d>=200; assert (z['user'][o][k]==r.user).all()
    return (((a-a[c].mean())/a[c].std()+b)/2)[k]
def policies(r,path):
    return {'Q09':r.d.Q09.to_numpy(),'Q13':r.d.Q13.to_numpy(),'Average':topk(r,average(r,path)),'Rule_max':topk(r,r.rmax),'Rule_z':topk(r,r.rz),'Rule_max_4':allocate(r,r.rmax),'Rule_z_4':allocate(r,r.rz)}
if __name__=='__main__':
    torch.set_num_threads(2); step=sys.argv[1]
    if step=='score':
        g=pd.read_csv(sys.argv[2],dtype={'user':str,'pc':str}); g['day']+=ORIGIN; P=pd.read_csv(U+'PhD-Thesis/RO3_STAGE2_2026-12-24/inputs/profiles_r62.csv',dtype=str).fillna('UNKNOWN')
        w=windows(g); c=pd.read_csv(sys.argv[4],dtype={'user':str}); assert c.day.between(150,174).all(); y=pd.MultiIndex.from_frame(w[['user','day']]).isin(pd.MultiIndex.from_arrays([c.user,c.day+ORIGIN])).astype(int); assert y.sum()==len(c)
        s,_=score(w,g,P,None,y,lambda *a:print(*a,flush=True)); np.savez_compressed(sys.argv[3],**s)
    if step=='decide':
        r=T(sys.argv[2]); names,Q=q18.policies(np.load(sys.argv[2])); j=np.searchsorted(names,r.user.astype(str)); assert (names[j]==r.user.astype(str)).all()
        d=pd.DataFrame(dict(day=r.day,user=r.user,**{k:np.asarray(v).astype(int) for k,v in policies(r,sys.argv[2]).items()},**{k:f[r.day-150,j].astype(int) for k,f in Q.items()})); d=d[d.iloc[:,2:].any(axis=1)]
        d.to_csv(sys.argv[3],index=False); print('employee-days',len(r.day),'days',len(r.groups),'reviews',d.iloc[:,2:].sum().to_dict(),hashlib.sha256(open(sys.argv[3],'rb').read()).hexdigest())
