"""Opens the list of test insiders once. Usage: python evaluate.py SELECTIONS_DIR SEALED_DIR OUT_DIR [COHORTS]"""
import sys; from pathlib import Path; from math import comb; import numpy as np,pandas as pd; from scipy import stats
S,L,O=map(Path,sys.argv[1:4]); n=int(sys.argv[4]) if len(sys.argv)>4 else 8; O.mkdir(exist_ok=True)
T=pd.read_csv(L/'SEALED_malicious_days.csv',dtype={'user':str}); H=pd.read_csv(L/'SEALED_changed_accounts.csv',dtype={'user':str}); R=[];E=[]
for c in range(n):
    z=np.load(S/f'c{c+1}.npz'); t=T[T.cohort==c]; assert t.day.min()>=200; j=np.searchsorted(z['names'],t.user); assert (z['names'][j]==t.user).all(); h=np.searchsorted(z['names'],H[(H.cohort==c)&H.type.str.startswith('B')].user)
    for k,s in zip(z['keys'],z['sel']): R.append(pd.DataFrame(dict(user=t.user.to_numpy(),type=t.type.to_numpy(),hit=s[t.day.to_numpy()-200,j].astype(float))).groupby(['type','user']).hit.mean().reset_index().assign(cohort=c,method=k)); q=s&z['active']; E.append((c,k,q.sum(),q[:,h].sum()))
R=pd.concat(R); R.to_csv(O/'shares.csv',index=False); E=pd.DataFrame(E,columns=['cohort','method','reviews','harmless']); E.to_csv(O/'reviews.csv',index=False)
X=R.pivot(index=['cohort','type','user'],columns='method',values='hit'); kind=X.index.get_level_values('type'); kinds=sorted(set(kind)); N=len(X); print('insiders',N)
pick=lambda m,pre:pd.Series(np.select([kind==k for k in kinds],[X[f'{m}|{pre} {k}'] for k in kinds]),X.index)
one=lambda m:pd.Series(np.select([kind==k for k in kinds],[X[[f'{m}|only {q}' for q in kinds if q!=k]].mean(axis=1) for k in kinds]),X.index)
def test(name,x,y):
    v=x-y; q=stats.ttest_1samp(v,0); ci=q.confidence_interval(.95); g,l=int(((x>0)&(y==0)).sum()),int(((x==0)&(y>0)).sum()); mc=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)) if g+l else 1
    print(f'{name}: {100*x.mean():.1f} v {100*y.mean():.1f}, lead {100*v.mean():.1f} ({100*ci[0]:.1f} to {100*ci[1]:.1f}), p={q.pvalue:.2g}, cohort p={stats.ttest_1samp(v.groupby("cohort").mean(),0).pvalue:.2g}, reached {(x>0).sum()} v {(y>0).sum()} (+{g} -{l}, p={mc:.2g})'); return v.mean(),q.pvalue,100*ci[1],100*ci[0]
D=('Logistic','Random forest'); print('\nC1 one kind labelled, other kinds tested'); a=[test(m,one('ATBIF'),one(m)) for m in D]; c1=all(v>0 for v,*_ in a) and max(q for _,q,*_ in a)<.01; print('C1','PASS' if c1 else 'FAIL')
print('\nC2 own kind missing, five kinds labelled'); W=pick('ATBIF','without'); a=[test(m,W,pick(m,'without')) for m in D]; c2=all(v>0 for v,*_ in a) and max(q for _,q,*_ in a)<.01; print('C2','PASS' if c2 else 'FAIL')
print('\nC3 own kind missing, against methods without labels'); F=('Autoencoder alone','ISFL-AE','BRITD'); a=[test(m,W,X[m]) for m in F]; o=np.argsort([q for _,q,*_ in a]); adj=np.zeros(3); m_=0
for i,k in enumerate(o): m_=max(m_,min(1,a[k][1]*(3-i))); adj[k]=m_
c3=all(v>0 for v,*_ in a) and max(adj)<.05; print('Holm p',dict(zip(F,adj)),'C3','PASS' if c3 else 'FAIL')
print('\nC4 loss when the own kind is missing'); v=test('all kinds v own kind missing',X['ATBIF|all'],W); print('C4','PASS' if v[2]<5 else 'FAIL','upper end %.2f'%v[2])
print('\nOther comparisons'); [test('ATBIF v '+m,W,y) for m,y in(('equal ranking',pick('Equal ranking','without')),('RRF + time',pick('RRF + time','without')),('ATBIF without its labelled score',X['ATBIF without its labelled score']))]
[test(f'own kind only: ATBIF v {m}',pick('ATBIF','only'),pick(m,'only')) for m in D]
tab={}
for m in('ATBIF','Logistic','Random forest','Equal ranking','RRF + time'): tab|={m+' | one other kind':one(m),m+' | own kind only':pick(m,'only'),m+' | own kind missing':pick(m,'without'),m+' | all kinds':X[m+'|all']}
tab|={m:X[m] for m in F+('ATBIF without its labelled score',)}; tab=pd.DataFrame(tab); q=100*tab.groupby('type').mean().T; q['mean']=100*tab.mean(); q['weakest']=q[kinds].min(axis=1); q['reached']=(tab>0).sum(); q.to_csv(O/'by_kind.csv'); pd.set_option('display.width',250); print('\nBy kind, share %\n',q.round(1).to_string())
full={m:pd.DataFrame({k:100*X[f'{m}|only {k}'].groupby('type').mean() for k in kinds}).T for m in('ATBIF',)+D}; [(v.to_csv(O/f'matrix_{m.replace(" ","_")}.csv'),print(f'\n{m}: rows = labelled kind, columns = tested kind\n',v.round(1).to_string())) for m,v in full.items()]
e=E.groupby('method')[['reviews','harmless']].sum(); e['pct']=100*e.harmless/e.reviews; print('\nHarmless changes, % of reviews\n',e.pct.round(1).to_string())
print('\nMulti-scenario claim raised:', c1 and c2 and c3)
