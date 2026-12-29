import pandas as pd,numpy as np
q=pd.read_csv('/tmp/q18v/q18.csv'); q[['release','level','seed']]=q.run.str.split('_',expand=True); q=q.astype({'level':int,'seed':int})
q=q.rename(columns={'policy':'method'})[['level','seed','release','method','user','share']]
s=pd.read_csv('/mnt/project-files/thesis/ro3_variation/insider_shares.csv.gz')[['level','seed','release','method','user','share']]
print(s.method.unique()); a=pd.concat([s,q]); a=a[~((a.level==0)&(a.seed!=0))]
a['found']=a.share>0
t=a.groupby(['release','level','method']).agg(share=('share','mean'),n=('user','size'),found=('found','sum')); t['share']*=100; t['found']/=a.groupby(['release','level','method']).seed.nunique()
print(t[['share','found']].unstack('method').round(1).to_string())
m=a.groupby(['release','level','user','method']).share.mean().unstack('method'); g=np.random.default_rng(1); R=[]
for (r,l),x in m.groupby(level=[0,1]):
    for b in('Rule_max','Rule_z','Q09'):
        d=(x.Q18-x[b]).to_numpy()*100; assert not np.isnan(d).any(); B=d[g.integers(0,len(d),(5000,len(d)))].mean(1); R.append((r,l,b,len(d),d.mean(),*np.percentile(B,[2.5,97.5])))
R=pd.DataFrame(R,columns='release level versus n diff lo hi'.split()); print(R.round(1).to_string()); R.to_csv('/tmp/q18v/diff.csv',index=False); t.to_csv('/tmp/q18v/means.csv')
x=a[(a.seed==3)].groupby(['release','level','method']).share.mean().unstack()[['Q18','Rule_max','Rule_z','Q13','Q09']]*100; print('draw 3 only (not used in development)');print(x.round(1))
