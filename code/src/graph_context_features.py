"""Current user-day graph statistics with training-only user/host novelty."""
import numpy as np
import pandas as pd

COUNTS=['n_logon','n_device','n_file','n_http','n_email']


def graph_context_features(windows,edges):
    w=windows;g=edges
    key=pd.MultiIndex.from_frame(w[['day','user']])
    if not key.is_unique:raise ValueError('Unique user-day windows required')
    origin=int(w.day.min())
    train=w[(w.day-origin<150)&(w.label==0)]
    train_key=pd.MultiIndex.from_frame(train[['day','user']])
    edge_key=pd.MultiIndex.from_frame(g[['day','user']])
    known=g.loc[edge_key.isin(train_key),['user','pc']].drop_duplicates()
    known_pairs=pd.MultiIndex.from_frame(known)
    novel=~pd.MultiIndex.from_frame(g[['user','pc']]).isin(known_pairs)
    if not np.isfinite(g[COUNTS].to_numpy()).all() or (g[COUNTS].to_numpy()<0).any():raise ValueError('Invalid event counts')
    def counts(part):
        return part.groupby(['day','user'])[COUNTS].sum().reindex(key,fill_value=0).to_numpy(np.float64)
    def hosts(part):
        return part.groupby(['day','user']).pc.nunique().reindex(key,fill_value=0).to_numpy(np.float64)
    total=counts(g);work=counts(g[g.work==1]);rest=counts(g[g.work==0]);new=counts(g[novel])
    blocks=[np.log1p(work),np.log1p(rest),rest/(total+1),
            np.log1p(np.column_stack([hosts(g[g.work==1]),hosts(g[g.work==0]),hosts(g)])),
            np.log1p(hosts(g[novel]))[:,None],new/(total+1)]
    x=np.column_stack(blocks).astype(np.float32)
    if x.shape!=(len(w),24) or not np.isfinite(x).all():raise ValueError('Graph context shape/finite check failed')
    names=['work_log_'+c for c in COUNTS]+['rest_log_'+c for c in COUNTS]+['rest_fraction_'+c for c in COUNTS]
    names+=['work_log_hosts','rest_log_hosts','all_log_hosts','novel_log_hosts']+['novel_fraction_'+c for c in COUNTS]
    return x,dict(feature_names=names,known_user_host_pairs=len(known),training_user_days=len(train),
                  fit_end_exclusive=150,feature_dimensions=24)
