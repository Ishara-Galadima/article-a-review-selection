"""Apply the locked decision rule."""
import glob,numpy as np,pandas as pd
res=pd.concat(map(pd.read_csv,sorted(glob.glob('/tmp/res_[0-4]_[0-3].csv')))); acc=pd.concat(map(pd.read_csv,sorted(glob.glob('/tmp/acc_[0-4]_[0-3].csv')))); res.to_csv('results_by_draw.csv',index=False)
C=['insiders','malicious_days','macro_all_pct','later_hits','macro_later_pct','FPR_pct']; m=res.groupby(['level','release','method'],sort=False)[C].mean().reset_index(); m.to_csv('results_mean.csv',index=False); print(res.groupby('level').seed.nunique().to_dict()); print(m.round(1).to_string(index=False))
a=acc.groupby(['level','release','method','user']).share.mean().unstack('method'); out=[]
for l in sorted(acc.level.unique()):
    for c in ('Q13','M5_4','M5_20'):
        ok=[]
        for r in ('r42','r52'):
            for b in ('Rule_max','Rule_z'):
                x=(a.loc[l,r][c]-a.loc[l,r][b]).to_numpy(); g=np.random.default_rng(42); q=100*np.quantile(x[g.integers(len(x),size=(10000,len(x)))].mean(1),[.05/6,1-.05/6]); i=m[(m.level==l)&(m.release==r)].set_index('method').insiders; d=i[c]-i[b]
                ok.append(q[0]>0 and d>=-2); out.append(dict(level=l,candidate=c,release=r,rule=b,diff=100*x.mean(),low=q[0],high=q[1],insider_diff=d,passed=ok[-1]))
        print('level',l,c,'ADDS VALUE' if all(ok) else 'no',ok)
o=pd.DataFrame(out); o.to_csv('decisions.csv',index=False); print(o.round(1).to_string(index=False))
