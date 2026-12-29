"""Usage: python evaluate.py WORKDIR SEALED_ROOT OUT. Same rules and code as posthoc.py."""
import sys; from math import comb; from pathlib import Path; import numpy as np,pandas as pd; from scipy import stats
sys.path.insert(0,'/mnt/project-files/thesis/ro3_confirm2'); import q18
W,S,O=map(Path,sys.argv[1:4]); O.mkdir(exist_ok=True)
rank=lambda m:(pd.DataFrame(m).rank(axis=1,method='average').to_numpy(),np.maximum(np.isfinite(m).sum(1),1)[:,None])
R0='SBS'; allr=[]; H=[]
for D,nc in(('F',8),('H',4),('V',4)):
    T=pd.read_csv(S/D/'SEALED_malicious_days.csv',dtype={'user':str}); T=T[T.day>=200]; A=pd.read_csv(S/D/'SEALED_changed_accounts.csv',dtype={'user':str})
    for c in range(nc):
        z=np.load(W/f'{D}{c+1}.npz'); names,a,b,n=q18.matrices(z); s=sum(map(q18.surprise,(a,b,n))); ra,rb,rn=map(rank,(a,b,n)); q=[r/k for r,k in(ra,rb,rn)]; d=z['day']; cal=(d>=150)&(d<175)
        P={'SBS':q18.temporal(s),'Equal ranking':q[0]+q[1],'Average of scores':(a-z['sabm'][cal].mean())/z['sabm'][cal].std()+b,'RRF + time':q18.temporal(sum(1/(60+k-r+1) for r,k in(ra,rb,rn))),'Mean rank (3) + time':q18.temporal(sum(q)/3)}
        t=T[T.cohort==c]; i,j=t.day.to_numpy()-150,np.searchsorted(names,t.user); h=np.searchsorted(names,A[(A.cohort==c)&A.type.str.startswith('B')].user)
        for k,p in P.items():
            f=q18.top(p)&np.isfinite(a); allr.append(pd.DataFrame(dict(user=t.user.to_numpy(),type=t.type.to_numpy(),hit=f[i,j].astype(float))).groupby(['type','user']).hit.mean().reset_index().assign(draw=D,cohort=c,rule=k)); H.append((D,k,f[50:].sum(),f[50:,h].sum(),f[i,j].sum()))
r=pd.concat(allr); r.to_csv(O/'shares.csv',index=False); H=pd.DataFrame(H,columns=['draw','rule','reviews','harmless','hits']).groupby(['draw','rule']).sum(); out=[]
for D in 'FHV':
    for g in('main','further'):
        q=r[(r.draw==D)&((r.type.str[0]=='N')==(g=='further'))]; X=q.pivot(index=['cohort','user'],columns='rule',values='hit')
        for k in X:
            x,y=X[R0],X[k]; v=x-y; ga,lo=int(((x>0)&(y==0)).sum()),int(((x==0)&(y>0)).sum()); m=min(1,2*sum(comb(ga+lo,e) for e in range(min(ga,lo)+1))/2**(ga+lo)) if ga+lo else 1; e=dict(draw=D,group=g,rule=k,n=len(X),reached=int((y>0).sum()),share=100*y.mean(),gained=ga,lost=lo,p_reach=m)
            if v.any():
                w=stats.ttest_1samp(v,0); e|=dict(lead=100*v.mean(),lo95=100*w.confidence_interval(.95)[0],hi95=100*w.confidence_interval(.95)[1],lo90=100*w.confidence_interval(.9)[0],hi90=100*w.confidence_interval(.9)[1],p_share=w.pvalue,p_cohort=stats.ttest_1samp(v.groupby('cohort').mean(),0).pvalue)
            e['harmless_pct']=100*H.harmless[D,k]/H.reviews[D,k]; e['precision_pct']=100*H.hits[D,k]/H.reviews[D,k]; out.append(e)
out=pd.DataFrame(out); out.to_csv(O/'summary.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',30); print(out.round(4).to_string(index=False))
