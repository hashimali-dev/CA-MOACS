"""Exact MILP (HiGHS via SciPy) for the min-carbon and delay-constrained min-carbon problems (forecast objectives)."""
import numpy as np, time, json, sys
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from camoacs.instance import make_instance

def solve(inst, delay_budget=None, tl=300):
    N, H = inst.N, inst.H
    I, J = np.nonzero(np.isfinite(inst.C1fc))
    n = I.size; cC = inst.C1fc[I, J]; cD = inst.C3[I, J]
    r, c, v = [I], [np.arange(n)], [np.ones(n)]
    for t in range(int(inst.l.max())):
        m = inst.l[I] > t
        r.append(N + inst.base[I[m], J[m]] + t); c.append(np.arange(n)[m]); v.append(inst.c[I[m]].astype(float))
    nr = N + inst.D * H
    lb = np.r_[np.ones(N), np.full(inst.D * H, -np.inf)]; ub = np.r_[np.ones(N), np.repeat(inst.cap, H).astype(float)]
    if delay_budget is not None:
        r.append(np.full(n, nr)); c.append(np.arange(n)); v.append(cD / N); nr += 1
        lb = np.r_[lb, -np.inf]; ub = np.r_[ub, delay_budget]
    A = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(nr, n)).tocsr()
    t = time.time()
    res = milp(cC, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(n), bounds=Bounds(0, 1),
               options={'time_limit': tl, 'mip_rel_gap': 1e-4})
    return dict(obj=float(res.fun) if res.x is not None else None, status=int(res.status), time=time.time() - t,
                bound=float(res.mip_dual_bound) if getattr(res, 'mip_dual_bound', None) is not None else None,
                gap=float(res.mip_gap) if getattr(res, 'mip_gap', None) is not None else None)

out = {}
for N, s in [(200, 11), (500, 22), (1000, 33)]:
    inst = make_instance(N, s)
    for db in [None, 1.0]:
        if N == 1000 and db is not None:
            continue
        key = f'{N}|{db}'; out[key] = solve(inst, db); print(key, out[key], flush=True)
        json.dump(out, open('results/milp.json', 'w'), indent=1)
