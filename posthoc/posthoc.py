"""Post hoc analyses for Article A, see PLAN.md. Usage: python posthoc.py SCORES_DIR OUT_DIR (needs s1..s8.npz and p1..p8.npz)."""
import sys,time; from math import comb; from pathlib import Path; import numpy as np,pandas as pd; from scipy import stats; from scipy.special import ndtri
sys.path.insert(0,'/mnt/project-files/thesis/ro3_confirm2'); import q18
S,O=map(Path,sys.argv[1:3]); R=Path('/mnt/project-files/thesis/ro3_confirm2/run1'); BUD=(5,10,20,50,100)
T=pd.read_csv(R/'SEALED_malicious_days.csv',dtype={'user':str}); T=T[(T.day>=200)&T.type.str[0].isin(['K','U'])]
A=pd.read_csv(R/'SEALED_changed_accounts.csv',dtype={'user':str})
rank=lambda m:(pd.DataFrame(m).rank(axis=1,method='average').to_numpy(),np.maximum(np.isfinite(m).sum(1),1)[:,None])
def temporal(s,w=.5,a=3,b=30): return s+w*q18.earlier(s,a)-w*q18.earlier(s,b)
def order(p):  # position of each employee on the day, 0 = first
    o=np.argsort(-np.where(np.isfinite(p),p,-1e9),axis=1,kind='stable'); r=np.empty_like(o); np.put_along_axis(r,o,np.arange(p.shape[1])[None].repeat(len(p),0),1); return r
rows,extra,tm,ov=[],[],[],[]
for c in range(8):
    z=np.load(S/f's{c+1}.npz'); names,a,b,n=q18.matrices(z); t0=time.perf_counter(); s=sum(map(q18.surprise,(a,b,n))); P={'SBS':temporal(s)}; order(P['SBS']); tm.append((time.perf_counter()-t0)/len(a)*1000)
    ra,rb,rn=[rank(m) for m in(a,b,n)]; q=[r/k for r,k in(ra,rb,rn)]; no=[ndtri((r-.5)/k) for r,k in(ra,rb,rn)]; m3=sum(q)/3; st=sum(no)
    d=z['day'];cal=(d>=150)&(d<175); av=(a-z['sabm'][cal].mean())/z['sabm'][cal].std()+b
    P|={'Equal ranking (2 scores)':q[0]+q[1],'Average of scores':av,'Maximum rule':n,'Mean rank (3)':m3,'Maximum rank (3)':np.maximum.reduce(q),'Reciprocal rank (3)':sum(1/(60+k-r+1) for r,k in(ra,rb,rn)),'Stouffer (3)':st,'Sum of surprises (3)':s,'Mean rank (3) + time':temporal(m3),'Stouffer (3) + time':temporal(st)}; P['Reciprocal rank (3) + time']=temporal(P['Reciprocal rank (3)'])
    P|={f'SBS {k}':temporal(s,*v) for k,v in{'short 2':(.5,2,30),'short 7':(.5,7,30),'long 15':(.5,3,15),'long 60':(.5,3,60),'weight 0.25':(.25,3,30),'weight 1':(1,3,30)}.items()}
    f=S/f'p{c+1}.npz'
    if f.exists():
        p=np.load(f); j=np.searchsorted(names,p['user'].astype(str)); assert (names[j]==p['user'].astype(str)).all()
        for k in('ISFL','BRITD'): m=np.full(a.shape,np.nan); m[p['day']-150,j]=p[k]; P[k]=m
    D=pd.read_csv(R/f'decisions{c+1}.csv',dtype={'user':str}); sel=set(zip(D.day[D.Q18==1],D.user[D.Q18==1])); o=order(P['SBS'])<20; o&=np.isfinite(a); i,j=np.nonzero(o[50:]); ov.append(len(set(zip(i+200,names[j]))&sel)/len(sel))
    t=T[T.cohort==c]; j=np.searchsorted(names,t.user); i=t.day.to_numpy()-150; h=np.searchsorted(names,A[(A.cohort==c)&A.type.str.startswith('B')].user); fin=np.isfinite(a)
    for k,p in P.items():
        o=order(p)
        for B in BUD: rows.append(pd.DataFrame(dict(user=t.user.to_numpy(),hit=(o[i,j]<B).astype(float))).groupby('user').hit.mean().reset_index().assign(cohort=c,rule=k,budget=B)); f_=(o[50:]<B)&fin[50:]; extra.append((c,k,B,f_.sum(),f_[:,h].sum()))
    print('cohort',c+1,'SBS selections shared with the first run %.3f'%ov[-1],flush=True)
r=pd.concat(rows); O.mkdir(exist_ok=True); r.to_csv(O/'shares.csv',index=False); e=pd.DataFrame(extra,columns=['cohort','rule','budget','reviews','harmless']); e.to_csv(O/'reviews.csv',index=False)
X=r.pivot(index=['cohort','user'],columns=['rule','budget'],values='hit'); out=[]
for B in BUD:
    for k in X.columns.get_level_values(0).unique():
        x,y=X['SBS',B],X[k,B]; v=x-y; g,l=int(((x>0)&(y==0)).sum()),int(((x==0)&(y>0)).sum()); mc=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)) if g+l else 1; q=stats.ttest_1samp(v,0) if v.any() else None; ci=q.confidence_interval(.95) if q else (0,0); h=e[(e.rule==k)&(e.budget==B)]
        out.append((B,k,int((y>0).sum()),100*y.mean(),g,l,mc,100*v.mean(),100*ci[0],100*ci[1],q.pvalue if q else 1,stats.ttest_1samp(v.groupby('cohort').mean(),0).pvalue if q else 1,100*h.harmless.sum()/h.reviews.sum()))
out=pd.DataFrame(out,columns='budget rule reached share gained lost p_reach lead low high p_share p_cohort harmless_pct'.split()); out.to_csv(O/'summary.csv',index=False); pd.set_option('display.width',220); print(len(X)); print(out.round(4).to_string(index=False)); print('ms per day',np.round(tm,2),'employees',a.shape[1])
for B in BUD:
    x,y=X['Sum of surprises (3)',B],X['Reciprocal rank (3)',B]; v=x-y; q=stats.ttest_1samp(v,0); print('sum of surprises v reciprocal rank, no time',B,'%.2f p=%.4f cohort p=%.4f'%(100*v.mean(),q.pvalue,stats.ttest_1samp(v.groupby('cohort').mean(),0).pvalue))
