"""Opens the list of test insiders once. Usage: python evaluate.py SELECTIONS_DIR SEALED_DIR OUT_DIR"""
import sys; from pathlib import Path; from math import comb; import numpy as np,pandas as pd; from scipy import stats
S,L,O=map(Path,sys.argv[1:4]); O.mkdir(exist_ok=True,parents=True); T=pd.read_csv(L/'SEALED_malicious_days.csv',dtype={'user':str}); H=pd.read_csv(L/'SEALED_changed_accounts.csv',dtype={'user':str}); R=[];E=[]
for c in sorted(T.cohort.unique()):
    z=np.load(S/f'c{c+1}.npz'); t=T[T.cohort==c]; assert t.day.min()>=200; j=np.searchsorted(z['names'],t.user); assert (z['names'][j]==t.user).all(); h=np.searchsorted(z['names'],H[(H.cohort==c)&H.type.str.startswith('B')].user)
    for k,s in zip(z['keys'],z['sel']): R.append(pd.DataFrame(dict(user=t.user.to_numpy(),type=t.type.to_numpy(),hit=s[t.day.to_numpy()-200,j].astype(float))).groupby(['type','user']).hit.mean().reset_index().assign(cohort=c,method=k)); q=s&z['active']; E.append((c,k,q.sum(),q[:,h].sum()))
R=pd.concat(R); R.to_csv(O/'shares.csv',index=False); E=pd.DataFrame(E,columns=['cohort','method','reviews','harmless']); E.to_csv(O/'reviews.csv',index=False); X=R.pivot(index=['cohort','type','user'],columns='method',values='hit'); print('insiders',len(X))
def test(name,v,x=None,y=None):
    q=stats.ttest_1samp(v,0); ci=q.confidence_interval(.95); s=f'{name}: {100*v.mean():.1f} points ({100*ci[0]:.1f} to {100*ci[1]:.1f}), p={q.pvalue:.2g}, cohort p={stats.ttest_1samp(v.groupby("cohort").mean(),0).pvalue:.2g}'
    if x is not None: g,l=int(((x>0)&(y==0)).sum()),int(((x==0)&(y>0)).sum()); mc=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)) if g+l else 1; s+=f'; {100*x.mean():.1f} v {100*y.mean():.1f}; reached {(x>0).sum()} v {(y>0).sum()} (+{g} -{l}, p={mc:.2g})'
    print(s); return v.mean(),q.pvalue
P=lambda a,b,n:test(n,X[a]-X[b],X[a],X[b]); A,B,C,D=X['SBS|GNN'],X['SBS|no GNN'],X['Equal ranking|GNN'],X['Equal ranking|no GNN']
v=P('SBS|GNN','SBS|no GNN','G1, G2 GNN inside ATBIF (SBS)'); g,l=int(((A>0)&(B==0)).sum()),int(((A==0)&(B>0)).sum()); mc=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)) if g+l else 1
print('G1','PASS' if v[0]>0 and v[1]<.01 else 'FAIL'); print('G2','PASS' if g>l and mc<.05 else 'FAIL'); v=P('SBS|no GNN','Equal ranking|no GNN','G3 SBS without the GNN'); print('G3','PASS' if v[0]>0 and v[1]<.01 else 'FAIL')
a,b=P('SBS|GNN','Equal ranking|GNN','SBS with the GNN'),P('SBS|GNN','Equal ranking|no GNN','both parts against neither'); P('Equal ranking|GNN','Equal ranking|no GNN','GNN under equal ranking'); test('interaction (more than the sum)',(A-B)-(C-D))
P('Adaptive score|GNN','Adaptive score|no GNN','GNN in the adaptive score alone'); P('Autoencoder|GNN','Autoencoder|no GNN','GNN in the autoencoder alone')
q=100*X.groupby('type').mean().T; q['mean']=100*X.mean(); q['reached']=(X>0).sum(); e=E.groupby('method')[['reviews','harmless']].sum(); q['harmless']=100*e.harmless/e.reviews; q.to_csv(O/'by_kind.csv'); pd.set_option('display.width',250); print(q.round(1).to_string())
