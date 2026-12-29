"""Past-only calendar-window deviations and lagged-profile peer residuals."""
import numpy as np
import pandas as pd
from src.report_common_detection_metrics import sha256

COUNTS=['n_logon','n_device','n_file','n_http','n_email']


def temporal_features(values,users,days):
    x=np.asarray(values,np.float64);u=np.asarray(users);d=np.asarray(days)
    if x.shape!=(len(u),5) or d.shape!=u.shape or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Five aligned nonnegative event counts required')
    out=np.zeros((len(u),26),np.float32)
    for user in np.unique(u):
        ix=np.flatnonzero(u==user);ix=ix[np.argsort(d[ix],kind='stable')]
        if np.any(np.diff(d[ix])<=0):raise ValueError('Unique chronological user-days required')
        frame=pd.DataFrame(x[ix],index=pd.to_datetime(d[ix],unit='D'))
        roll=frame.rolling('30D',closed='left',min_periods=5)
        med=roll.median().to_numpy();iqr=(roll.quantile(.75)-roll.quantile(.25)).to_numpy()
        enough=np.isfinite(med).all(axis=1)
        robust=np.divide(x[ix]-med,iqr+1)
        robust[~enough]=0
        m3=frame.rolling('3D',closed='left',min_periods=1).mean().fillna(0).to_numpy()
        m21=frame.rolling('21D',closed='left',min_periods=1).mean().fillna(0).to_numpy()
        ewm=np.zeros_like(x[ix]);sx=np.zeros(5);ss=np.zeros(5);weight=0.;last=None
        for j,position in enumerate(ix):
            day=int(d[position])
            if last is not None:
                decay=np.exp(-np.log(2)*(day-last)/7.);sx*=decay;ss*=decay;weight*=decay
            if weight>1e-12:
                mean=sx/weight;variance=np.maximum(ss/weight-mean**2,0)
                ewm[j]=(x[position]-mean)/(np.sqrt(variance)+1)
            sx+=x[position];ss+=x[position]**2;weight+=1;last=day
        out[ix]=np.column_stack([np.clip(robust,-20,20),np.clip(ewm,-20,20),
            np.log1p(m3),np.log1p(m21),np.log1p(m3)-np.log1p(m21),enough.astype(float)])
    return out


def peer_residuals(values,days,roles,departments):
    x=np.asarray(values,np.float64)
    frame=pd.DataFrame(x,columns=COUNTS)
    frame['day']=days;frame['role']=roles;frame['department']=departments
    group=frame.groupby(['day','role','department'],dropna=False,sort=False)
    med=group[COUNTS].transform('median').to_numpy();size=group.day.transform('size').to_numpy()
    known=(frame.role!='UNKNOWN')&(frame.department!='UNKNOWN')
    eligible=(size>=5)&known.to_numpy()
    global_median=frame.groupby('day')[COUNTS].transform('median').to_numpy()
    med[~eligible]=global_median[~eligible]
    return np.column_stack([np.log1p(x)-np.log1p(med),eligible.astype(float),
        np.log1p(np.where(eligible,size,0))]).astype(np.float32)


def load(root,release):
    import json
    from pathlib import Path
    root=Path(root);folder=root/'data/fusionitd_full'/release
    w=pd.read_parquet(folder/'window_features.parquet').sort_values('row_id').reset_index(drop=True)
    # This source intentionally excludes evaluation label columns.
    if 'label' in w.columns:raise ValueError('Use label-free window_features source')
    audit=json.loads((folder/'audit.json').read_text())
    ldap=Path(audit['sources']['logon']['path']).parent/'LDAP'
    snapshots={p.stem:p for p in ldap.glob('*.csv')}
    date=pd.to_datetime(w.day.to_numpy(),unit='D');months=date.to_period('M').astype(str)
    roles=np.full(len(w),'UNKNOWN',object);departments=roles.copy();hashes={}
    for month in sorted(set(months)):
        # Require a snapshot from a strictly earlier month to avoid assuming
        # that a file named for this month was available at its start.
        candidates=[key for key in snapshots if key<month]
        if not candidates:continue
        path=snapshots[max(candidates)];hashes[str(path)]=sha256(path)
        profile=pd.read_csv(path,usecols=['user_id','role','department']).fillna('UNKNOWN')
        if profile.user_id.duplicated().any():raise ValueError('Unique LDAP users required')
        profile=profile.set_index('user_id');ix=np.flatnonzero(months==month)
        roles[ix]=w.user.iloc[ix].map(profile.role).fillna('UNKNOWN').to_numpy()
        departments[ix]=w.user.iloc[ix].map(profile.department).fillna('UNKNOWN').to_numpy()
    x=w[COUNTS].to_numpy(np.float64)
    temporal=temporal_features(x,w.user.to_numpy(),w.day.to_numpy())
    peer=peer_residuals(x,w.day.to_numpy(),roles,departments)
    names=[]
    for prefix in ['robust_30D','ewm_7D_deviation','prior_3D_mean_log','prior_21D_mean_log','momentum_3D_21D']:
        names += [prefix+'_'+c for c in COUNTS]
    names+=['robust_history_available']
    peer_names=['peer_residual_'+c for c in COUNTS]+['peer_group_available','peer_log_group_size']
    return w,temporal,peer,dict(temporal_feature_names=names,peer_feature_names=peer_names,
        temporal_dimensions=26,peer_dimensions=7,labels_used=False,
        historical_window='Calendar days, excludes current user-day',
        peer_context='Same-day role/department median; >=5 members else global median; end-of-day batch',
        profile_availability='Strictly prior-month snapshot only; no profile values supplied to learner',
        source_sha256=sha256(folder/'window_features.parquet'),ldap_sha256=hashes)
