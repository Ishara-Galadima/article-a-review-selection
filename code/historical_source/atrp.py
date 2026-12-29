import numpy as np

def prioritise(s,days,users,k,mode,seed=42):
    # Daily batch ranks; no labels or future scores. State is policy-specific.
    rng=np.random.default_rng(seed); hit=np.zeros(len(s),bool); score=np.zeros(len(s)); state={}; alerts={}
    for day in np.unique(days):
        j=np.flatnonzero(days==day); order=np.lexsort((users[j],s[j])); r=np.empty(len(j));r[order]=(np.arange(len(j))+1)/len(j)
        q=r.copy(); recent=np.zeros(len(j)); escalation=np.zeros(len(j)); smooth=np.zeros(len(j)); multi=np.zeros(len(j)); rolling=np.zeros(len(j))
        for n,i in enumerate(j):
            u=users[i]; prev,fast,slow,hist=state.get(u,(day,r[n],r[n],[])); gap=max(1,day-prev)
            fast=2**(-gap/3)*fast+(1-2**(-gap/3))*r[n];slow=2**(-gap/30)*slow+(1-2**(-gap/30))*r[n]
            hist=[(t,v) for t,v in hist if t>=day-6]+[(day,r[n])];state[u]=(day,fast,slow,hist)
            rolling[n]=np.mean([v for t,v in hist]);smooth[n]=fast;multi[n]=.5*r[n]+.3*fast+.2*slow;escalation[n]=max(0,fast-slow)
            alerts[u]=[t for t in alerts.get(u,[]) if t>=day-7];recent[n]=len(alerts[u])/7
        if mode=='random':q=rng.random(len(j))
        elif mode=='rolling':q=rolling
        elif mode=='ema':q=smooth
        elif mode=='multi':q=multi
        elif mode=='cooldown':q=r-.05*recent
        elif mode=='escalation':q=r+.05*escalation
        elif mode in ('protected','atrp'):
            cutoff=np.sort(r)[-min(k,len(j))]; protected=r>cutoff+.005
            q=r-.02*recent
            if mode=='atrp':q+=.02*escalation
            q[protected]=2+r[protected]
        elif mode!='risk':raise ValueError(mode)
        # Preserve raw risk ordering on ties; account ID is final tie breaker.
        chosen=np.lexsort((users[j],-s[j],-q))[:k];hit[j[chosen]]=True;score[j]=q
        for i in j[chosen]:alerts[users[i]].append(day)
    return hit,score
