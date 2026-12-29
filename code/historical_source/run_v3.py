"""Development-only contextual SABM. Run against local ATBIF workspace."""
import argparse, sys, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import rankdata
MODES=['frozen','ema','clipped','single','context','context_anchor']
def replay(x,u,g,d,train,mode):
    n=u.max()+1; m=g.max()+1; p=np.zeros((n,x.shape[1])); b=np.zeros((m,x.shape[1]))
    for state,idx in [(p,u),(b,g)]:
        np.add.at(state,idx[train],x[train]); state/=np.maximum(np.bincount(idx[train],minlength=len(state))[:,None],1)
    anchor=p.copy(); slow=p.copy(); bs=b.copy(); c=max(1e-6,np.quantile(np.linalg.norm(x[train]-p[u[train]],axis=1),.95))
    out=np.zeros((len(x),5)); trace=np.zeros((len(x),2)); dist=lambda a:np.sqrt(np.mean(a*a,axis=1)); e=lambda a:1-np.exp(-a)
    def clip(a):return a*np.minimum(1,c/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9))
    for day in np.unique(d[d>=150]):
        j=np.flatnonzero(d==day); a=u[j]; k=g[j]; v=x[j]; dp=v-p[a]; dg=v-b[k]; D,G,F,H,A=dist(dp),dist(dg),dist(p[a]-slow[a]),dist(b[k]-bs[k]),dist(v-anchor[a]); out[j]=np.column_stack([D,G,F,H,A if mode=='context_anchor' else np.zeros(len(j))]); q=e(D) if mode=='single' else .4*e(D)+.3*e(G)+.15*e(F)+.15*e(H)
        if mode=='context_anchor':q=.8*q+.2*e(A)
        w=np.clip((.7-q)/.4,0,1) if mode in ('single','context','context_anchor') else np.ones(len(j)); bounded=mode not in ('ema','frozen')
        if mode=='frozen':w[:]=0
        delta=.1*w[:,None]*(clip(dp) if bounded else dp); p[a]+=delta; residual=v-slow[a]; slow[a]+=.01*w[:,None]*(clip(residual) if bounded else residual)
        for state,rate in [(b,.05),(bs,.005)]:
            residual=v-state[k]; agg=np.zeros_like(state); np.add.at(agg,k,w[:,None]*(clip(residual) if bounded else residual)); state+=rate*agg/np.maximum(np.bincount(k,minlength=m)[:,None],1)
        trace[j]=np.column_stack([w,np.linalg.norm(delta,axis=1)])
    return out,trace

from scipy.optimize import minimize

def fit_residual(z,y,offset):
    sc=StandardScaler().fit(z); a=sc.transform(z)
    def loss(b):
        v=offset+a@b
        return np.mean(np.logaddexp(0,v)-y*v)+.01*np.sum(b*b)
    opt=minimize(loss,np.zeros(a.shape[1]),method='L-BFGS-B')
    if not opt.success: raise RuntimeError(opt.message)
    return sc,opt.x

def correction(z,sc,b):
    return np.clip(sc.transform(z)@b,-2,2)

def run(root,out):
    sys.path.insert(0,str(root)); sys.path.insert(0,str(root/'data/ro1B20261218/src')); os.chdir(root)
    from ro1 import load,js
    for r,t in [('r4.2','r42'),('r5.2','r52')]:
        dest=out/t; dest.mkdir(); w,_,u,d,train,cal,dev,role,ctx,base,hist,peer=load(r,t,dest)
        assert d.max()==199
        full=np.column_stack([base,hist,peer]); y=w.label.to_numpy(); x=np.clip(StandardScaler().fit(base[train]).transform(base),-10,10)
        # Prior-month department membership, matching RO1 source.
        folder=root/'data/fusionitd_full'/r; months=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str); dept=np.full(len(w),'UNKNOWN',object)
        files={p.stem:p for p in (Path(js(folder/'audit.json')['sources']['logon']['path']).parent/'LDAP').glob('*.csv')}
        for month in sorted(set(months)):
            older=[k for k in files if k<month]
            if older:
                profiles=pd.read_csv(files[max(older)],usecols=['user_id','department']).set_index('user_id'); mask=months==month; dept[mask]=w.user[mask].map(profiles.department).fillna('UNKNOWN')
        g=pd.factorize(dept,sort=True)[0]; rows=[]
        sc=StandardScaler().fit(full[cal]); model=LogisticRegression(C=1,max_iter=3000).fit(sc.transform(full[cal]),y[cal]); base_score=model.decision_function(sc.transform(full)); days=d[dev]; truth=y[dev]
        def record(name,score,tr):
            score=score[dev]; q=np.zeros(len(score))
            for day in np.unique(days):
                j=np.flatnonzero(days==day); q[j]=rankdata(score[j],method='min')/len(j)
            pred=q>=.99; tr=tr[dev]; rows.append(dict(mode=name,AP=average_precision_score(truth,q),AUC=roc_auc_score(truth,q),TPR=pred[truth==1].mean(),FPR=pred[truth==0].mean(),benign_weight=tr[truth==0,0].mean(),malicious_weight=tr[truth==1,0].mean(),malicious_norm=tr[truth==1,1].mean())); pd.DataFrame(dict(row_id=w.row_id[dev],day=days,user=w.user[dev],label=truth,score=score,rank=q,weight=tr[:,0],update_norm=tr[:,1])).to_csv(dest/(name+'.csv'),index=False)
        record('RO1_full',base_score,np.zeros((len(w),2)))
        for mode in MODES:
            z,tr=replay(x,u,g,d,train,mode)
            # Fit only on calibration; keep original scorer fixed.
            rs,b=fit_residual(z[cal],y[cal],base_score[cal]); delta=correction(z,rs,b)
            record(mode+'_residual',base_score+.5*delta,tr)
            if mode=='context_anchor':
                # Reliability: agreement between personal and peer deviations.
                gate=np.exp(-np.abs(z[:,0]-z[:,1])); record('SABM_V3',base_score+.5*gate*delta,tr)
                f=np.column_stack([full,z]); ss=StandardScaler().fit(f[cal]); mm=LogisticRegression(C=1,max_iter=3000).fit(ss.transform(f[cal]),y[cal]); record('SABM_V2',mm.decision_function(ss.transform(f)),tr)
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False); (dest/'protocol.json').write_text(json.dumps(dict(scope='development only',lambda_fixed=.5,clip=2,penalty=.01,gate='exp(-abs(personal-peer distance))',calibration='150-174',development='175-199'),indent=2)); print(t,pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=False); run(a.root.resolve(),a.out)
