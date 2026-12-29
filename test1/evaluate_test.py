"""Second RO3 confirmation test, evaluation. Run once, after the decision files are locked and the sealed list is released.
Usage: python evaluate_test.py DECISIONS_DIR SEALED_DIR OUT_DIR"""
import sys; from pathlib import Path; from math import comb; import numpy as np, pandas as pd; from scipy.stats import ttest_1samp
D,S,O=map(Path,sys.argv[1:4]); O.mkdir(exist_ok=True,parents=True); T=pd.read_csv(S/'SEALED_malicious_days.csv',dtype={'user':str}); A=pd.read_csv(S/'SEALED_changed_accounts.csv',dtype={'user':str}); T=T[T.day>=200]
P=['Q18','Q09','Q13','Average','Rule_max','Rule_z','Rule_max_4','Rule_z_4','Q18_no_time','Q18_no_counts','Counts_with_time']
X=pd.concat([pd.read_csv(D/f'decisions{c+1}.csv',dtype={'user':str}).assign(cohort=c) for c in sorted(T.cohort.unique())])
t=T.merge(X,on=['cohort','user','day'],how='left').fillna({p:0 for p in P}); s=t.groupby(['type','cohort','user'])[P].mean()
def mcnemar(g,l): return min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)) if g+l else 1.
def ci(x): b=x[np.random.default_rng(42).integers(len(x),size=(10000,len(x)))].mean(1); return 100*x.mean(),*(100*np.quantile(b,[.025,.975]))
def holm(p):
    o=np.argsort(p); a=np.empty(len(p)); m=0
    for i,j in enumerate(o): m=max(m,min(1,(len(p)-i)*p[j])); a[j]=m
    return a
def table(q,name):
    r=[]
    for b in P[1:]:
        g,l=int(((q.Q18>0)&(q[b]==0)).sum()),int(((q.Q18==0)&(q[b]>0)).sum()); x=(q.Q18-q[b]).to_numpy(); r.append((name,b,g,l,mcnemar(g,l),*ci(x),ttest_1samp(x,0).pvalue if x.any() else 1.))
    r=pd.DataFrame(r,columns=['group','Q18_against','gained','lost','p_reach','share_difference','share_low95','share_high95','p_share']); r['p_both']=r[['p_reach','p_share']].max(axis=1); r['ahead_on_both']=(r.gained>r.lost)&(r.share_difference>0); return r
k=s.index.get_level_values(0).str[0]; G={'main':s[k!='N'],'known':s[k=='K'],'other':s[k=='U'],'new':s[k=='N']}; G={n:q for n,q in G.items() if len(q)}; R=pd.concat([table(q,n) for n,q in G.items()])
for n,q in G.items():
    m=pd.DataFrame(dict(insiders_found=(q>0).sum(),mean_share_pct=100*q.mean())).round(1); m.to_csv(O/f'summary_{n}.csv'); print(n,len(q),'insiders\n',m.to_string())
a=R[R.group=='main'].set_index('Q18_against'); first=a.p_both['Q09']<.01 and a.ahead_on_both['Q09']; print('MAIN QUESTION, Q18 beats Q09 on both measures:','PASSED' if first else 'NOT PASSED','p =',a.p_both['Q09'])
f=['Average','Rule_max','Rule_z']; h=holm(a.p_both[f].to_numpy())
for b,x in zip(f,h): print('SECOND STEP, against',b,'Holm p =',round(x,5),'supported' if first and x<.05 and a.ahead_on_both[b] else 'not supported')
if 'new' in G:
    n=R[(R.group=='new')&(R.Q18_against=='Q09')].iloc[0]; print('NEW TYPES, against Q09: p =',round(n.p_both,5),'supported' if first and n.p_both<.05 and n.ahead_on_both else 'not supported')
R.to_csv(O/'comparisons.csv',index=False); print(R.round(4).to_string(index=False)); s.gt(0).groupby('type').sum().join(s.groupby('type').mean().mul(100).round(1),rsuffix='_share').to_csv(O/'by_type.csv')
h=A[A.type.str.startswith('B')].merge(X.groupby(['cohort','user'])[P].sum().reset_index(),on=['cohort','user'],how='left').fillna(0).groupby('type')[P].mean().round(1); h.to_csv(O/'harmless_reviews_per_account.csv'); print('reviews per harmless account\n',h.to_string())
