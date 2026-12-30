"""Daily selections of every method for one cohort. Reads no list of test insiders.
Usage: python choose.py SCORES.npz PUBLISHED.npz CONFIRMED_DAYS.csv CONFIRMED_TYPES.csv OUT.npz"""
import sys,os; os.chdir('/root/ph/ro3_confirm2'); sys.path[:0]=['/root/ph/ro3_confirm2']
from pipeline import *; import q18
from sklearn.ensemble import RandomForestClassifier
A=sys.argv[1:6]; z=np.load(A[0]); C=z['C'].astype(float); X,Z=C[:,:131],C[:,131:136]; d,u=z['day'],z['user'].astype(str); cal=d<175
conf=pd.read_csv(A[2],dtype={'user':str}); typ=pd.read_csv(A[3],dtype={'user':str}).set_index('user').type; kinds=list(dict.fromkeys(typ)); assert len(kinds)==6
pos=pd.MultiIndex.from_arrays([u,d]).isin(pd.MultiIndex.from_frame(conf[['user','day']])); own=pd.Series(u).map(typ).fillna('').to_numpy(str)
cfg=json.load(open(H+'locked_configs.json'))['r42']['linear_weighted_adaptive']; f=features(Z,Z[:,4])
def rows(T):  # calibration rows: every normal employee plus the labelled incidents of the set
    return np.flatnonzero(cal&np.isin(own,['']+list(T)))
def sabm(T):
    i=rows(T); y=pos[i].astype(int); sc=StandardScaler().fit(X[i]); lr=LogisticRegression(C=1,tol=1e-8,max_iter=3000).fit(sc.transform(X[i]),y); b=lr.decision_function(sc.transform(X)); fn,_=fit_linear(f[i],y,b[i],.0001,True); return b+cfg['lam']*np.clip(fn(f),-cfg['bound'],cfg['bound'])
def trained(T,seed):
    i=rows(T); y=pos[i]; p=i[y]; n=np.random.default_rng(seed).choice(i[~y],20000,replace=False); I=np.r_[n,p]; t=np.r_[np.zeros(len(n)),np.ones(len(p))]; S=StandardScaler().fit(X[n]); q=lambda v:np.clip(S.transform(v),-10,10); k=d>=200; o=np.full((2,len(d)),np.nan)
    lr=LogisticRegression(C=1,max_iter=2000,class_weight='balanced').fit(q(X[I]),t); o[0,k]=lr.decision_function(q(X[k]))
    rf=RandomForestClassifier(300,class_weight='balanced',random_state=seed,n_jobs=1).fit(X[I],t); o[1,k]=rf.predict_proba(X[k])[:,1]+1e-9*lr.decision_function(q(X[k])); return o   # ties of the forest broken by the logistic score
s_all=sabm(kinds); print('refit against the stored score, largest difference',np.abs(s_all-z['sabm']).max(),flush=True)
names,a0,b,n=q18.matrices(z); shape=a0.shape; ui=np.searchsorted(names,u)
def M(v): m=np.full(shape,np.nan); m[d-150,ui]=v; return m
sb,sn=q18.surprise(b),q18.surprise(n); r=lambda m:pd.DataFrame(m).rank(axis=1,method='average').to_numpy(); K=np.maximum(np.isfinite(b).sum(1),1)[:,None]; rb,rn=r(b),r(n); out={}
top=lambda p:q18.top(p)[50:]
sets={'only '+k:[k] for k in kinds}|{'without '+k:[j for j in kinds if j!=k] for k in kinds}|{'all':kinds}
for j,(name,T) in enumerate(sets.items()):
    a=M(s_all if name=='all' else sabm(T)); ra=r(a); out['ATBIF|'+name]=top(q18.temporal(q18.surprise(a)+sb+sn)); out['Equal ranking|'+name]=top(ra/K+rb/K); out['RRF + time|'+name]=top(q18.temporal(sum(1/(60+K-q+1) for q in(ra,rb,rn))))
    lr,rf=trained(T,42+j); out['Logistic|'+name]=top(M(lr)); out['Random forest|'+name]=top(M(rf)); print(name,flush=True)
out['ATBIF without its labelled score']=top(q18.temporal(sb+sn)); out['Autoencoder alone']=top(b)
p=np.load(A[1]); j=np.searchsorted(names,p['user'].astype(str)); assert (names[j]==p['user'].astype(str)).all()
for k,v in(('ISFL-AE','ISFL'),('BRITD','BRITD')): m=np.full(shape,np.nan); m[p['day']-150,j]=p[v]; out[k]=top(m)
np.savez_compressed(A[4],names=names,active=np.isfinite(b)[50:],keys=np.array(list(out)),sel=np.stack(list(out.values())))
