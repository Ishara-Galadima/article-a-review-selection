"""Development-only matched residual experiment; no analyst feedback."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from pathlib import Path
import argparse, json, os, sys
from run_v3 import replay, fit_residual, correction

def fit_linear(z,y,offset,penalty,weighted=False):
    sc=StandardScaler().fit(z); a=sc.transform(z)
    w=np.where(y==1, min(20.,max(1.,(y==0).sum()/max(1,(y==1).sum()))),1.) if weighted else np.ones(len(y)); w=w/w.mean()
    def fun(b):
        v=offset+a@b
        return np.mean(w*(np.logaddexp(0,v)-y*v))+penalty*(b@b), a.T@(w*(expit(v)-y))/len(y)+2*penalty*b
    opt=minimize(fun,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B');
    if not opt.success: raise RuntimeError(opt.message)
    return lambda q: sc.transform(q)@opt.x, opt.x.tolist()

def fit_tree(z,y,offset):
    import xgboost as xgb
    m=xgb.DMatrix(z,label=y,base_margin=offset)
    model=xgb.train(dict(objective='binary:logistic',max_depth=2,eta=.05,min_child_weight=1,reg_lambda=5,seed=42,nthread=4,verbosity=0),m,num_boost_round=100)
    return lambda q: model.predict(xgb.DMatrix(q,base_margin=np.zeros(len(q))),output_margin=True), model

def ranks(s,d):
    q=np.empty(len(s))
    for day in np.unique(d):
        j=np.flatnonzero(d==day); q[j]=rankdata(s[j],method='min')/len(j)
    return q

def base_fit(full,y,mask):
    if len(np.unique(y[mask]))!=2: raise ValueError('Calibration partition lacks both classes')
    sc=StandardScaler().fit(full[mask]); m=LogisticRegression(C=1,max_iter=3000).fit(sc.transform(full[mask]),y[mask]); return m.decision_function(sc.transform(full))

def features(z,anchor):
    # Same dimensions for static and adaptive controls. Anchor is fixed in both.
    return np.column_stack([z[:,:4],anchor, z[:,0]-z[:,1],np.abs(z[:,0]-z[:,1])])

def experiment(full,y,d,cal,dev,zs,za,trace,record,dest):
    early=cal&(d<=164); val=cal&(d>=165)
    if len(np.unique(y[val]))!=2: raise ValueError('Inner validation lacks both classes; do not tune on development')
    base=base_fit(full,y,cal); inner=base_fit(full,y,early)
    record('RO1_full',base,np.zeros_like(trace))
    rs,b=fit_residual(za[cal],y[cal],base[cal]); gate=np.exp(-np.abs(za[:,0]-za[:,1])); record('SABM_V3',base+.5*gate*correction(za,rs,b),trace)
    f=np.column_stack([full,za]); sc=StandardScaler().fit(f[cal]); m=LogisticRegression(C=1,max_iter=3000).fit(sc.transform(f[cal]),y[cal]); record('SABM_V2',m.decision_function(sc.transform(f)),trace)
    static=features(zs,za[:,4]); adaptive=features(za,za[:,4]); configs=[]; diagnostics={}; grid=[]
    for learner in ['linear_weak','linear_weighted','xgb']:
        for mode,z in [('static',static),('adaptive',adaptive)]:
            def fit(mask,offset):
                return fit_tree(z[mask],y[mask],offset[mask]) if learner=='xgb' else fit_linear(z[mask],y[mask],offset[mask],.0001,learner=='linear_weighted')
            fn,_=fit(early,inner); raw=fn(z[val]); best=None
            for lam in [0,.25,.5,1,2]:
                for bound in [1,2,4]:
                    for gated in [False,True]:
                        g=np.exp(-np.abs(z[val,0]-z[val,1])) if gated else 1
                        ap=average_precision_score(y[val],ranks(inner[val]+lam*g*np.clip(raw,-bound,bound),d[val])); row=dict(learner=learner,mode=mode,lam=lam,bound=bound,gated=gated,inner_AP=float(ap)); grid.append(row)
                        if best is None or ap>best['inner_AP']: best=row
            configs.append(best)
            fn,obj=fit(cal,base); raw=fn(z); g=np.exp(-np.abs(z[:,0]-z[:,1])) if best['gated'] else 1
            delta=best['lam']*g*np.clip(raw,-best['bound'],best['bound']); name=learner+'_'+mode
            record(name,base+delta,trace if mode=='adaptive' else np.zeros_like(trace)); diagnostics[name]=dict(config=best,median_abs=float(np.median(np.abs(delta[dev]))),max_abs=float(np.max(np.abs(delta[dev]))),coefficients=obj if isinstance(obj,list) else None)
            if learner=='xgb': obj.save_model(str(dest/(name+'.json')))
    # Select by inner validation only, with zero contribution permitted.
    best=max((c for c in configs if c['mode']=='adaptive'),key=lambda c:c['inner_AP']); (dest/'selection.json').write_text(json.dumps(dict(selected=best,diagnostics=diagnostics),indent=2)); pd.DataFrame(grid).to_csv(dest/'inner_grid.csv',index=False)

from sklearn.metrics import roc_auc_score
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
        zs,_=replay(x,u,g,d,train,'frozen'); za,tr=replay(x,u,g,d,train,'context_anchor')
        experiment(full,y,d,cal,dev,zs,za,tr,record,dest)
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False); (dest/'protocol.json').write_text(json.dumps(dict(scope='development only',selection='150-164 fit; 165-174 select; refit 150-174',seed=42,calibration='150-174',development='175-199'),indent=2)); print(t,pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=False); run(a.root.resolve(),a.out)
