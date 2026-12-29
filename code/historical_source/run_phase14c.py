import argparse, hashlib, json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score,roc_auc_score
from atrp import prioritise
SEEDS=(7,19,42,73,101)
def ranks(s,u):
    r=np.empty(len(s));r[np.lexsort((u,s))]=(np.arange(len(s))+1)/len(s);return r

def allocate(s,a,d,u,k,mode):
    hit=np.zeros(len(s),bool); priority=np.zeros(len(s)); history={}; state={}
    for day in np.unique(d):
        j=np.flatnonzero(d==day); users=u[j]; r=ranks(s[j],users); v=ranks(a[j],users); m=min(k,len(j)); f=(r+v)/2; recent=[]; esc=[]
        for n,user in enumerate(users):
            prev,fast,slow=state.get(user,(day,f[n],f[n])); gap=max(1,day-prev); fast=2**(-gap/3)*fast+(1-2**(-gap/3))*f[n]; slow=2**(-gap/30)*slow+(1-2**(-gap/30))*f[n];state[user]=(day,fast,slow);esc.append(max(0,fast-slow));history[user]=[t for t in history.get(user,[]) if t>=day-7];recent.append(len(history[user])/7)
        recent=np.array(recent);esc=np.array(esc); order=np.lexsort((users,-f)); reserve=int(np.floor(.2*m)); q=v.copy()
        if mode=='equal': chosen=order[:m];q=f
        elif mode in ('preserve','preserve_temporal'):
            # Protect the top 80% of fused-risk alerts. Only swap near-boundary
            # alerts for complementary candidates with strictly higher AE rank.
            chosen=order[:m].copy()
            overlap=len(set(np.lexsort((users,-r))[:m]) & set(np.lexsort((users,-v))[:m]))/m
            limit=int(np.floor(.2*m*(1-overlap)))
            protected=int(np.ceil(.8*m))
            q=v if mode=='preserve' else v+.02*esc-.02*recent
            for pos in range(m-1,protected-1,-1):
                if limit<=0:break
                old=chosen[pos]
                candidates=np.setdiff1d(np.arange(len(j)),chosen)
                candidates=candidates[(f[candidates]>=f[old]-.005)&(v[candidates]>v[old])&(q[candidates]>q[old])]
                if len(candidates):
                    new=candidates[np.lexsort((users[candidates],-q[candidates]))[0]]
                    chosen[pos]=new;limit-=1
            q=f.copy()
        else:
            if mode in ('adaptive','integrated'):
                overlap=len(set(np.argsort(r)[-m:]) & set(np.argsort(v)[-m:]))/m;reserve=int(np.floor(.4*m*(1-overlap)))
            primary=np.lexsort((users,-r))[:m-reserve]
            if mode in ('protected','adaptive','integrated'):
                protected=np.flatnonzero(r>np.sort(r)[-m]+.005);primary=np.union1d(primary,protected)
            if mode=='integrated':q=v+.02*esc-.02*recent
            remaining=np.setdiff1d(np.arange(len(j)),primary);extra=remaining[np.lexsort((users[remaining],-q[remaining]))[:m-len(primary)]];chosen=np.r_[primary,extra];q=f.copy();q[chosen]+=2
        assert len(chosen)==m and len(set(chosen))==m
        hit[j[chosen]]=True;priority[j]=q
        for n in chosen:history[users[n]].append(day)
    return hit,priority

def run(source,out):
    out.mkdir(parents=True,exist_ok=False); metrics=[]; accounts=[]; stats=[]; hashes={}
    for rel in ('r42','r52'):
        ref=None; scores={}
        def load(stem):
            nonlocal ref
            p=source/rel/(stem+'.csv.gz');df=pd.read_csv(p).sort_values(['day','user','row_id']).reset_index(drop=True);ids=df[['row_id','day','user','label']];assert not df.duplicated(['day','user']).any() and np.isfinite(df.score).all() and df.day.min()>=200
            if ref is None:ref=ids
            else:pd.testing.assert_frame_equal(ref,ids)
            hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return df.score.to_numpy()
        for name,stem in [('Q01_frozen','G02_frozen_0'),('Q02_EMA','G03_EMA_0'),('Q03_SABM','G04_SABM_0')]:scores[name]=load(stem)
        d=ref.day.to_numpy();u=ref.user.to_numpy();y=ref.label.to_numpy()==1;onset=ref[y].groupby('user').day.min();s=scores['Q03_SABM']; discovered={}
        def record(name,seed,k,h,q):
            tp=h&y;first=ref[tp].groupby('user').day.min().reindex(onset.index);delay=first-onset;discovered[name,seed,k]=first.notna().to_numpy();metrics.append(dict(release=rel,method=name,seed=seed,K=k,AP=average_precision_score(y,q),AUC=roc_auc_score(y,q),hits=int(tp.sum()),distinct=int(first.notna().sum()),eligible=len(onset),coverage=first.notna().mean(),TPR=tp.sum()/y.sum(),FPR=(h&~y).sum()/(~y).sum(),precision=tp.sum()/h.sum(),alerts=int(h.sum()),FHR7=(delay<=7).mean(),median_detected_delay=delay.median()));accounts.extend(dict(release=rel,method=name,seed=seed,K=k,user=user,onset=onset[user],first=first[user],delay=delay[user]) for user in onset.index)
            if name in ('Q09_equal','Q13_integrated','R14_preserve','R15_preserve_temporal'):
                df=ref.copy();df['selected']=h;df['priority']=q;df.to_csv(out/f'{rel}_{name}_{seed}_K{k}.csv.gz',index=False)
        for k in (5,10,20,50):
            for name,v in scores.items():record(name,0,k,*prioritise(v,d,u,k,'risk'))
            for name,mode in [('Q07_ATRP','atrp'),('Q08_escalation','escalation')]:record(name,0,k,*prioritise(s,d,u,k,mode))
        for seed in SEEDS:
            a=load(f'G05_AE_{seed}');h07=load(f'H07_E08_{seed}');h08=load(f'G07_convex_{seed}')
            for k in (5,10,20,50):
                for name,v in [('Q04_AE',a),('Q05_H07',h07),('Q06_H08',h08)]:record(name,seed,k,*prioritise(v,d,u,k,'risk'))
                for name,mode in [('Q09_equal','equal'),('Q10_fixed','fixed'),('Q11_protected','protected'),('Q12_adaptive','adaptive'),('Q13_integrated','integrated'),('R14_preserve','preserve'),('R15_preserve_temporal','preserve_temporal')]:record(name,seed,k,*allocate(s,a,d,u,k,mode))
                b=discovered['R15_preserve_temporal',seed,k]
                for baseline,bs in [('Q03_SABM',0),('Q09_equal',seed),('Q04_AE',seed),('Q05_H07',seed),('Q06_H08',seed),('Q13_integrated',seed),('R14_preserve',seed)]:
                    c=discovered[baseline,bs,k];delta=b.astype(int)-c.astype(int);gain=int((delta==1).sum());loss=int((delta==-1).sum());rng=np.random.default_rng(42);boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);stats.append(dict(release=rel,seed=seed,K=k,baseline=baseline,gain=gain,loss=loss,difference=delta.mean(),p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.,ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    st=pd.DataFrame(stats);order=np.argsort(st.p.to_numpy());adj=np.empty(len(st));adj[order]=np.minimum(1,np.maximum.accumulate(st.p.to_numpy()[order]*(len(st)-np.arange(len(st)))));st['holm_all']=adj
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pd.DataFrame(accounts).to_csv(out/'accounts.csv',index=False);st.to_csv(out/'paired_discovery.csv',index=False);(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));(out/'protocol.json').write_text(json.dumps(dict(primary='R15 vs Q09 K20 per seed',scope='exploratory previously examined chronology',allocation='R15 protects top 80% fused risk; at most floor(0.2*K*disagreement) swaps, fused rank loss <=0.005 per swap; fixed exploratory; no calibration selection',warmup='none',AP='allocation priority includes selected indicator; not raw detector AP',statistics='conditional account bootstrap; Holm across all 280 comparisons; seeds not independent populations'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.source,a.out)
