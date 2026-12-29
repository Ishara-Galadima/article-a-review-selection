"""Q18: allocation by surprise, with a short memory and a long baseline. Label-free. Fixed before the second confirmation test.
For each employee and day, three ranks are taken among that day's employees: SABM score, autoencoder score and the number of
daily counts above the employee's own maximum on days 0-199. Each rank becomes a surprise, -log(1 - rank + 0.5/n).
Priority = S + 0.5 * mean of S on earlier days (half-life 3 active days) - 0.5 * the same mean with half-life 30. The top 20 are reviewed."""
import numpy as np, pandas as pd
K, SHORT, LONG, WEIGHT = 20, 3, 30, .5
def matrices(z):
    """Days 150 onwards by employee. Counts on days 0-199 give each employee's own maximum and mean."""
    d, u = z['day'], z['user'].astype(str); names, i = np.unique(u, return_inverse=True); shape = (d.max() - 149, len(names))
    def M(v): m = np.full(shape, np.nan); m[d - 150, i] = v; return m
    cd, cu, x = z['count_day'], z['count_user'].astype(str), z['counts'].astype(float); r = cd < 200; l = np.log1p(x)
    P = lambda v, f: getattr(pd.DataFrame(v[r]).groupby(cu[r]), f)().reindex(names).fillna(0).to_numpy()
    mx, mu, sd = P(x, 'max'), P(l, 'mean'), P(l, 'std'); e = cd >= 150; j = np.searchsorted(names, cu[e]); m = np.full(shape, np.nan)
    m[cd[e] - 150, j] = (x[e] > mx[j]).sum(1) + 1e-6 * np.maximum(0, (l[e] - mu[j]) / np.maximum(sd[j], .25)).sum(1)
    return names, M(z['sabm']), M(z['ae']), m
def surprise(m):
    r = pd.DataFrame(m).rank(axis=1, method='average').to_numpy(); n = np.maximum(np.isfinite(m).sum(1), 1)[:, None]; return -np.log(1 - r / n + .5 / n)
def earlier(x, half):
    """Exponential mean of the employee's earlier active days; today is not included."""
    q = 2 ** (-1 / half); m = np.zeros(x.shape[1]); w = np.zeros(x.shape[1]); out = np.zeros_like(x)
    for t, v in enumerate(x):
        out[t] = m / np.maximum(w, 1e-9); a = np.isfinite(v); m = np.where(a, q * m + (1 - q) * np.nan_to_num(v), m); w = np.where(a, q * w + 1 - q, w)
    return out
def temporal(s): return s + WEIGHT * earlier(s, SHORT) - WEIGHT * earlier(s, LONG)
def top(p):
    p = np.where(np.isfinite(p), p, -1e9); f = np.zeros(p.shape, bool); np.put_along_axis(f, np.argsort(-p, axis=1, kind='stable')[:, :K], True, 1); return f
def policies(z):
    """Q18 and its parts, as {name: day x employee selections}, for days 150 onwards."""
    names, a, b, c = matrices(z); a, b, c = map(surprise, (a, b, c))
    return names, {'Q18': top(temporal(a + b + c)), 'Q18_no_time': top(a + b + c), 'Q18_no_counts': top(temporal(a + b)), 'Counts_with_time': top(temporal(c))}
