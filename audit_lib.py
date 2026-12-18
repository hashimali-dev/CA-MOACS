"""Shared helpers of audit.py and analyze_extra.py (selection rule, effect size, Holm)."""
import numpy as np
from camoacs.algorithms import nondominated_mask
REF = np.array([1.1, 1.1, 1.1])


def front(r):
    """Forecast front (archive returned by the algorithm) and the matching actual objectives."""
    Ff = np.asarray(r['F_fc'], float); Fa = np.asarray(r['F_act'], float)
    m = nondominated_mask(Ff)
    return Ff[m], Fa[m]


def act_nd(r):
    Fa = np.asarray(r['F_act'], float)
    return Fa[nondominated_mask(Fa)]


def pick(Ff, Fa, rule, budget=None):
    if rule == 'knee':
        lo, hi = Ff.min(0), Ff.max(0); Fn = (Ff - lo) / np.maximum(hi - lo, 1e-12)
        i = int(np.argmin(np.sqrt((Fn ** 2).sum(1))))
    elif rule == 'min':
        i = int(np.argmin(Ff[:, 0]))
    else:
        ok = np.flatnonzero(Ff[:, 2] <= budget + 1e-9)
        if not ok.size:
            return None
        i = ok[np.argmin(Ff[ok, 0])]
    return Fa[i]


def a12(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (a.size * b.size))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def mean_pt(P):
    P = [p for p in P if p is not None]
    return (np.mean(P, 0).tolist(), len(P)) if P else (None, 0)


