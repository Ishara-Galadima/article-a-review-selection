"""ISFL-AE architecture adaptation: shared encoder and independent user decoders.

Kim and Kim (2026), DOI 10.1109/TIFS.2026.3659000, Sections III-C/IV-B.
This module does not reproduce their feature extraction or original split.
"""
from copy import deepcopy
import numpy as np
import torch
from torch import nn


def encoder(d):
    return nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())


def decoder(d):
    return nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,d),nn.Sigmoid())


class Autoencoder(nn.Module):
    def __init__(self,d):
        super().__init__();self.encoder=encoder(d);self.decoder=decoder(d)

    def forward(self,x):
        return self.decoder(self.encoder(x))


class IndependentDecoders(nn.Module):
    """Batched matrix multiplication; no parameters are shared between users."""
    def __init__(self,n,d):
        super().__init__()
        models=[decoder(d) for _ in range(n)]
        for i,index in enumerate((0,2,4)):
            self.register_parameter(f'w{i}',nn.Parameter(torch.stack([m[index].weight.detach().T for m in models])))
            self.register_parameter(f'b{i}',nn.Parameter(torch.stack([m[index].bias.detach() for m in models])))

    def forward(self,z):
        for i in range(3):
            z=torch.bmm(z,getattr(self,f'w{i}'))+getattr(self,f'b{i}')[:,None,:]
            z=torch.sigmoid(z) if i==2 else torch.relu(z)
        return z


def fit_scaler(x,train):
    if not len(train):raise ValueError('No training observations')
    lo=x[train].min(0);span=x[train].max(0)-lo;span=np.where(span>0,span,1.)
    return lo,span


def global_fit(x,train,valid,*,epochs=300,seed=42,device='cpu',progress=None):
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=Autoencoder(x.shape[1]).to(device);optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    xt=torch.as_tensor(x[train],device=device);xv=torch.as_tensor(x[valid],device=device)
    if not len(xv):raise ValueError('Global checkpoint selection needs validation observations')
    best=float('inf');state=None;history=[]
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(xt),device=device)
        total=0.
        for batch in order.split(1024):
            loss=(model(xt[batch])-xt[batch]).square().mean()
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.detach())*len(batch)
        model.eval()
        with torch.no_grad():
            val=sum(float((model(v)-v).square().sum()) for v in xv.split(8192))/(len(xv)*x.shape[1])
        history.append({'epoch':epoch+1,'training_MSE':total/len(xt),'validation_MSE':val})
        if val<best:best=val;state=deepcopy(model.state_dict());best_epoch=epoch+1
        if progress and ((epoch+1)%50==0 or epoch==0):progress('global',epoch+1,val)
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_epoch,'best_validation_MSE':best,'history':history}


def infer_global(model,x,rows,device):
    z=[];scores=[]
    with torch.no_grad():
        for ids in np.array_split(rows,max(1,int(np.ceil(len(rows)/8192)))):
            if not len(ids):continue
            xx=torch.as_tensor(x[ids],device=device);zz=model.encoder(xx)
            z.append(zz.cpu().numpy());scores.append((model.decoder(zz)-xx).square().mean(1).cpu().numpy())
    return np.concatenate(z),np.concatenate(scores)


def personalized_fit(model,x,z,users,train,valid,predict,output,*,epochs=300,device='cpu',progress=None,group_size=32):
    """Train independent decoders and persist each best user checkpoint.

    Users with equal ceil(n_train/32) are grouped, so all users receive an Adam
    step on every minibatch. Masked padding never contributes to loss.
    """
    output.mkdir(parents=True,exist_ok=True);scores=np.full(len(predict),np.nan);audit=[]
    groups={};train_map={};val_map={}
    for u in np.unique(users[predict]):
        ti=train[users[train]==u];vi=valid[users[valid]==u]
        train_map[int(u)]=ti;val_map[int(u)]=vi
        if len(ti):groups.setdefault(int(np.ceil(len(ti)/32)),[]).append(int(u))
        else:
            target=np.flatnonzero(users[predict]==u)
            with torch.no_grad():
                xx=torch.as_tensor(x[predict[target]],device=device)
                scores[target]=(model(xx)-xx).square().mean(1).cpu().numpy()
            audit.append({'user_index':int(u),'train_rows':0,'validation_rows':len(vi),'fallback':'global_AE'})
    completed=0
    for steps,all_users in sorted(groups.items()):
        for start in range(0,len(all_users),group_size):
            uu=all_users[start:start+group_size];n=len(uu)
            nt=max(len(train_map[u]) for u in uu);nv=max(1,max(len(val_map[u]) for u in uu))
            tx=np.zeros((n,nt,x.shape[1]),np.float32);tz=np.zeros((n,nt,32),np.float32);mask=np.zeros((n,nt),bool)
            vx=np.zeros((n,nv,x.shape[1]),np.float32);vz=np.zeros((n,nv,32),np.float32);vm=np.zeros((n,nv),bool)
            for i,u in enumerate(uu):
                a=train_map[u];b=val_map[u];tx[i,:len(a)]=x[a];tz[i,:len(a)]=z[a];mask[i,:len(a)]=True
                vx[i,:len(b)]=x[b];vz[i,:len(b)]=z[b];vm[i,:len(b)]=True
            tx,tz,mask,vx,vz,vm=[torch.as_tensor(a,device=device) for a in (tx,tz,mask,vx,vz,vm)]
            dec=IndependentDecoders(n,x.shape[1]).to(device);opt=torch.optim.Adam(dec.parameters(),lr=.002)
            best=torch.full((n,),float('inf'),device=device);best_epoch=np.zeros(n,int);best_state=deepcopy(dec.state_dict())
            for epoch in range(epochs):
                # Move real entries first, in an independent random order for each user.
                keys=torch.rand(mask.shape,device=device)+2*(~mask)
                order=keys.argsort(1);batch_users=torch.arange(n,device=device)[:,None]
                dec.train()
                for k in range(steps):
                    ix=order[:,32*k:32*(k+1)];mm=mask[batch_users,ix]
                    losses=(dec(tz[batch_users,ix])-tx[batch_users,ix]).square().mean(2)
                    per_user=(losses*mm).sum(1)/mm.sum(1).clamp_min(1)
                    opt.zero_grad();per_user.sum().backward();opt.step()
                dec.eval()
                with torch.no_grad():
                    val=((dec(vz)-vx).square().mean(2)*vm).sum(1)/vm.sum(1).clamp_min(1)
                    improve=(val<best)&vm.any(1)
                    if epoch==epochs-1:improve|=~vm.any(1)
                    best[improve]=val[improve]
                    for key,param in dec.state_dict().items():best_state[key][improve]=param[improve]
                    best_epoch[improve.cpu().numpy()]=epoch+1
            dec.load_state_dict(best_state)
            torch.save({'users':uu,'state_dict':{k:v.cpu() for k,v in best_state.items()}},output/f'group_{completed:04d}.pt')
            with torch.no_grad():
                for i,u in enumerate(uu):
                    target=np.flatnonzero(users[predict]==u);ids=predict[target]
                    value=torch.as_tensor(z[ids],device=device)
                    for k in range(3):
                        value=value@getattr(dec,f'w{k}')[i]+getattr(dec,f'b{k}')[i]
                        value=torch.sigmoid(value) if k==2 else torch.relu(value)
                    scores[target]=(value-torch.as_tensor(x[ids],device=device)).square().mean(1).cpu().numpy()
                    audit.append({'user_index':u,'train_rows':len(train_map[u]),'validation_rows':len(val_map[u]),
                                  'best_epoch':int(best_epoch[i]),'fallback':'final_epoch_no_validation' if not len(val_map[u]) else None})
            completed+=n
            if progress:progress('personalized_users',completed,len(np.unique(users[predict])))
    if not np.isfinite(scores).all():raise ValueError('Missing or invalid personalized predictions')
    return scores,audit
