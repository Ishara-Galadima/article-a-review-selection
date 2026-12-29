"""Compare ATBIF with simple rules at each variation level (see PROTOCOL_VARIATION.md)."""
import sys,json,importlib.util,numpy as np,pandas as pd,torch
sys.path.insert(0,'../ro3_stage1'); U='/mnt/user-data/uploads/'
from ro3_core import *; from ro3_models import Method
sys.path.insert(0,U+'Downloads/ATBIF_R41_TRANSFER/ATBIF_R41_FROZEN_TRANSFER/historical_source')
sp=importlib.util.spec_from_file_location('p14c',U+'PhD-Thesis/ATBIF_ADAPTIVE_V1/phase14c_20261219_081105/run_phase14c.py'); p14=importlib.util.module_from_spec(sp); sp.loader.exec_module(p14)
class R:
    grid=Release.grid
    def __init__(s,t,level,seed):
        z=np.load(f'/tmp/v_{t}_{level}_{seed}.npz'); o=np.lexsort((z['user'],z['day'])); day,user=z['day'][o],z['user'][o]; C=z['C'][o]; ref=day<200; k=~ref
        s.C=np.clip((C-C[ref].mean(0,dtype=float))/np.maximum(C[ref].std(0,dtype=float),1e-3),-8,8).astype(np.float32)[k]; s.day,s.user,s.y=day[k],user[k],z['y'][o][k].astype(int); a,b=z['sabm'][o][k],z['ae'][o][k]
        s.groups=np.split(np.arange(len(s.day)),np.flatnonzero(np.diff(s.day))+1); s.sabm=np.empty(len(s.day)); s.ae=s.sabm.copy()
        for g in s.groups: s.sabm[g]=pct(a[g],s.user[g]); s.ae[g]=pct(b[g],s.user[g])
        s.fused=(s.sabm+s.ae)/2; s.names,s.ui=np.unique(s.user,return_inverse=True); s.D=s.day-200; s.nd=s.D.max()+1; s.R0=np.column_stack([s.sabm,s.ae,s.fused,np.minimum(s.sabm,s.ae),np.maximum(s.sabm,s.ae)])
        code=pd.Series(np.arange(len(s.names)),index=s.names).reindex(user).to_numpy(); ok=~np.isnan(code); obs=np.zeros((len(s.names),day.max()-150+2),int); obs[code[ok].astype(int),day[ok]-149]=1; cum=obs.cumsum(1); j=s.day-150; s.elig=cum[s.ui,j]-cum[s.ui,np.maximum(j-14,0)]>=3
        m=pd.read_csv(U+f'ATBIF_Phase187_Package_20261223_184724/ATBIF_Q16_Phase187/{t}/markers.csv',dtype={'user':str}).set_index('user').marker_day; mk=pd.Series(s.user).map(m).to_numpy(float)
        s.later=(s.y==1)&(s.day>=mk); s.long=np.intersect1d(s.user[(s.y==1)&(s.day<mk)],s.user[s.later]); s.later&=np.isin(s.user,s.long)
        q9=p14.allocate(a,b,s.day,s.user,20,'equal')[0]; q13=p14.allocate(a,b,s.day,s.user,20,'integrated')[0]; s.d=pd.DataFrame(dict(Q09=q9,Q13=q13)); s.ab=(a,b)
        # label-free rules, reference period = the employee's own days 0-199
        cd,cu,x=z['count_day'],z['count_user'],z['counts'].astype(float); l=np.log1p(x); r=cd<200; P=lambda v,f:getattr(pd.DataFrame(v[r]).groupby(cu[r]),f)()
        mx,mu,sd=P(x,'max'),P(l,'mean'),P(l,'std').fillna(0); e=np.flatnonzero(~r); e=e[np.lexsort((cu[e],cd[e]))]; assert (cu[e]==s.user).all() and (cd[e]==s.day).all()
        s.rmax=(x[e]>mx.reindex(s.user).fillna(0).to_numpy()).sum(1).astype(float)
        s.rz=np.maximum(0,(l[e]-mu.reindex(s.user).fillna(0).to_numpy())/np.maximum(sd.reindex(s.user).fillna(0).to_numpy(),.25)).sum(1)
def macro(r,f):
    p=r.y==1; return pd.Series(f[p].astype(float)).groupby(r.user[p]).mean()
if __name__=='__main__':
    level,seed=int(sys.argv[1]),int(sys.argv[2]); torch.set_num_threads(1); X={t:R(t,level,seed) for t in ('r42','r52')}; rows=[]; acc=[]
    for te,tr in (('r42','r52'),('r52','r42')):
        r=X[te]; m5=Method('M5',int(sys.argv[3])).fit(X[tr],np.arange(len(X[tr].y))); s5=m5.predict(r)
        F={'Q09':r.d.Q09.to_numpy(),'Q13':r.d.Q13.to_numpy(),'M5_4':allocate(r,s5),'M5_20':topk(r,s5),'Rule_max':topk(r,r.rmax),'Rule_z':topk(r,r.rz),'Rule_max_4':allocate(r,r.rmax),'Rule_z_4':allocate(r,r.rz)}
        for k,f in F.items():
            a=macro(r,f); rows.append(dict(level=level,seed=seed,release=te,method=k,macro_all_pct=100*a.mean(),**summary(r,f))); q=accounts(r,f).reindex(a.index)
            acc+=[dict(level=level,seed=seed,release=te,method=k,user=u,share=v,later=w,found=v>0) for u,v,w in zip(a.index,a,q)]
    pd.DataFrame(rows).to_csv(f'/tmp/res_{level}_{seed}.csv',index=False); pd.DataFrame(acc).to_csv(f'/tmp/acc_{level}_{seed}.csv',index=False)
    print(pd.DataFrame(rows)[['level','release','method','insiders','malicious_days','macro_all_pct','later_hits','FPR_pct']].round(2).to_string(index=False))
