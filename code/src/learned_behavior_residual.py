"""Training-only personalized deviations and causal feedback-learned residual."""
import numpy as np
from scipy.special import expit
from src.v6.stream import day_groups,analyst_uniform,StreamResult


def behavioral_features(context,users,training):
    x=np.asarray(context,np.float64);u=np.asarray(users);training=np.asarray(training,bool)
    if x.ndim!=2 or x.shape[1]!=5 or u.shape!=(len(x),) or training.shape!=u.shape or not np.isfinite(x).all():
        raise ValueError('Aligned finite five-count context required')
    count=np.bincount(u[training],minlength=int(u.max())+1).astype(float)
    total=np.zeros((len(count),5));second=np.zeros_like(total)
    np.add.at(total,u[training],x[training]);np.add.at(second,u[training],x[training]**2)
    mean=total/(count[:,None]+20.)
    variance=np.maximum((second+20.)/(count[:,None]+20.)-mean**2,.25)
    personal=(x-mean[u])/np.sqrt(variance[u])
    z=np.column_stack([np.clip(x,-5,5),np.clip(personal,-5,5)])/np.sqrt(10.)
    z/=np.maximum(1.,np.linalg.norm(z,axis=1)/3.)[:,None]
    return z,dict(training_rows=int(training.sum()),pseudo_days=20,variance_floor=.25,
                  mean=mean,variance=variance)


def replay_residual(base,features,context,days,users,labels,rows,*,rate,margin_threshold,
                    seed=42,asymmetric=False,delay=1,capacity=20,miss=.10,false_confirm=.02):
    base,features,context=map(lambda x:np.asarray(x,np.float64),(base,features,context))
    days,users,labels,rows=map(np.asarray,(days,users,labels,rows))
    n=len(base)
    if features.shape!=(n,10) or context.shape!=(n,5) or any(a.shape!=(n,) for a in (days,users,labels,rows)):
        raise ValueError('Aligned behavioral features required')
    if rate<0 or not np.isfinite(rate) or delay<1 or capacity<1 or not np.isfinite(margin_threshold):raise ValueError('Invalid feedback settings')
    if not all(np.isfinite(a).all() for a in (base,features,context)) or not np.isin(labels,[0,1]).all():raise ValueError('Invalid score/features/labels')
    theta=np.zeros(10);pending=[];benign=[];audit=[];updates=0
    scores=np.empty(n);priority=np.empty(n);reviewed=np.zeros(n,bool)
    verdict=np.full(n,-1,np.int8);available=np.full(n,-1,np.int64);credit=np.full(n,-1,np.int64);version=np.zeros(n,np.int32)
    for group in day_groups(days):
        day=int(days[group[0]]);due=[v for v in pending if v[0]<=day];pending=[v for v in pending if v[0]>day]
        gradients=[]
        if rate:
            theta*=.99
            for _,i,v,prob in due:
                if asymmetric and not v:
                    benign.append((i,-rate*prob));del benign[:-256]
                else:gradients.append((prob-v)*features[i])
                updates+=1
            if gradients:
                gradient=np.mean(gradients,axis=0);gradient/=max(1.,np.linalg.norm(gradient))
                theta-=rate*gradient;theta/=max(1.,np.linalg.norm(theta))
        local=np.zeros(len(group))
        if rate and asymmetric and benign:
            indices=np.array([v[0] for v in benign]);deltas=np.array([v[1] for v in benign])
            for user in np.unique(users[group]):
                q=np.flatnonzero(users[group]==user);bank=np.flatnonzero(users[indices]==user)
                if not len(bank):continue
                d2=np.mean((context[group[q],None,:]-context[indices[bank]][None,:,:])**2,axis=2)
                local[q]=np.exp(-.5*d2)@deltas[bank]
        scores[group]=base[group]+2*np.tanh((features[group]@theta+local)/2)
        priority[group]=expit(scores[group]);version[group]=updates
        selected=group[np.argsort(-scores[group],kind='stable')[:capacity]];reviewed[selected]=True
        draw=analyst_uniform(rows[selected],days[selected],seed+999)
        values=np.where(labels[selected]==1,draw>miss,draw<false_confirm).astype(np.int8)
        verdict[selected]=values;available[selected]=day+delay;credit[selected]=rows[selected]
        probs=expit(scores[selected]-margin_threshold)
        pending.extend((day+delay,int(i),int(v),float(p)) for i,v,p in zip(selected,values,probs))
        audit.append(dict(day=day,delivered_updates=updates,weight_norm=float(np.linalg.norm(theta)),local_cases=len(benign)))
    return StreamResult(scores,priority,reviewed,verdict,available,credit,version),audit
