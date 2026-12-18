"""Published multi-objective ACO baselines adapted to the CA-MOACS construction graph (revision round 2).

All variants share with CA-MOACS: the option set Omega_i, the task order, capacity-feasible candidate lists,
the per-task normalised heuristics eta_k (Common.logeta), the four greedy seeds, the external archive of 50
(crowding truncation), the evaluation counting (every constructed or locally searched schedule counts) and,
in the "+CALS" variants, the same carbon-aware local search on n_LS = 3 archive members per iteration.
Only the multi-objective ACO mechanism differs:

MACS  (Baran and Schaerer, 2003): ONE pheromone matrix shared by all objectives; ant m weights the
      heuristics only, p ~ tau * prod_k eta_k^(beta*lambda_k); ACS local update towards tau0; when the
      Pareto set changes, tau0' = 1 / prod_k mean_k(f) over the Pareto set; if tau0' > tau0 the matrix is
      re-initialised to tau0', otherwise every Pareto member s deposits tau <- (1-rho) tau + rho / prod_k f_k(s).
P-ACO (Doerner et al., 2004): one matrix per objective, aggregated by a WEIGHTED SUM
      tau_agg = sum_k w_k tau_k (heuristics aggregated the same way), w drawn uniformly from the simplex per
      ant and iteration (Dirichlet(1), instead of the original weight-region scheme); global update of tau_k by the best (+rho*1.0) and second-best (+rho*0.5)
      schedule of the iteration for objective k, with evaporation (1-rho) on the updated elements (ACS style).
CA-MOACS-free: CA-MOACS without any pheromone computation (no log tau, no updates), for the equal-time test.

Note: the final CA-MOACS (algorithms.camoacs, pheromone='shared') uses the MACS pheromone model; MACS with
CALS in this module is therefore the same algorithm (kept for the reproduction of the comparison that led to
that choice). The first CA-MOACS version (pheromone='multi', ablation CA-MOACS-MP) used one matrix per objective
aggregated by a weighted product and a per-objective quality deposit min f_k / f_k.
"""
import time
import numpy as np
from .algorithms import Common, Archive, _seeds, cals, simplex_lattice, window_max
from .instance import evaluate


def moaco(inst, variant='MACS', seed=0, budget=1500, n_ants=15, q0=0.9, beta=3.0, rho=0.1, xi=None,
          archive_size=50, use_ls=False, ls_per_iter=3, ls_frac=0.2, time_limit=None, common=None):
    rng = np.random.default_rng(seed)
    cm = common or Common(inst)
    N, Om = inst.N, inst.base.shape[1]
    xi = rho if xi is None else xi
    eta = np.exp(cm.logeta)                     # (3,N,Om), 0 where invalid
    lattice = simplex_lattice(4)[:n_ants]
    arch = Archive(archive_size); evals = 0; idx = np.arange(N); t0 = time.time()

    for sol, lam in zip(_seeds(inst), [(1, 0, 0), (0, 0, 1), (0, 1, 0), (0.5, 0, 0.5)]):
        f, cv = evaluate(inst, sol); evals += 1
        if cv == 0:
            arch.add([sol], [f], [np.array(lam, float)])

    if variant == 'MACS':
        fm = arch.F.mean(0) if len(arch.F) else np.ones(3)
        tau0 = 1.0 / np.prod(np.maximum(fm, 1e-9)); tau = np.full((N, Om), tau0)
    elif variant == 'P-ACO':
        tau0 = 0.1; tau = np.full((3, N, Om), tau0)
    elif variant == 'free':
        tau = None
    else:
        raise ValueError(variant)

    def construct(w):
        Uf = np.zeros(inst.D * inst.H); sol = np.zeros(N, int); cv = 0.0
        for i in inst.order:
            n = inst.nopt[i]; b = inst.base[i, :n]; l = inst.l[i]; c = inst.c[i]
            W = window_max(Uf, b, l)
            feas = W + c <= inst.capo[i, :n]
            if feas.any():
                cand = np.flatnonzero(feas)
                if variant == 'MACS':
                    sc = np.log(tau[i, cand]) + beta * (w[0] * cm.logeta[0, i, cand] + w[1] * cm.logeta[1, i, cand]
                                                         + w[2] * cm.logeta[2, i, cand])
                elif variant == 'P-ACO':
                    ta = w[0] * tau[0, i, cand] + w[1] * tau[1, i, cand] + w[2] * tau[2, i, cand]
                    ea = w[0] * eta[0, i, cand] + w[1] * eta[1, i, cand] + w[2] * eta[2, i, cand]
                    sc = np.log(ta) + beta * np.log(ea)
                else:   # free: CA-MOACS transition rule with the pheromone terms removed
                    sc = beta * (w[0] * cm.logeta[0, i, cand] + w[1] * cm.logeta[1, i, cand] + w[2] * cm.logeta[2, i, cand])
                if rng.random() < q0:
                    j = cand[np.argmax(sc)]
                else:
                    p = np.exp(sc - sc.max()); p /= p.sum()
                    j = cand[min(np.searchsorted(np.cumsum(p), rng.random()), cand.size - 1)]
            else:
                over = W + c - inst.capo[i, :n]; j = int(np.argmin(over)); cv += over[j] * l
            sol[i] = j
            bj = b[j]; Uf[bj:bj + l] += c
            if variant == 'MACS':
                tau[i, j] = (1 - xi) * tau[i, j] + xi * tau0
            elif variant == 'P-ACO':
                tau[:, i, j] = (1 - xi) * tau[:, i, j] + xi * tau0
        return sol

    def done():
        return evals >= budget or (time_limit is not None and time.time() - t0 >= time_limit)

    while not done():
        it_s, it_f, it_w = [], [], []
        for a in rng.permutation(n_ants):
            w = rng.dirichlet(np.ones(3)) if variant == 'P-ACO' else lattice[a]
            s = construct(w); f, cv = evaluate(inst, s); evals += 1
            if cv == 0:
                it_s.append(s); it_f.append(f); it_w.append(np.asarray(w, float))
            if done():
                break
        changed = arch.add(it_s, it_f, it_w) if it_s else False
        if use_ls and len(arch.S) and not done():
            ls_s, ls_f, ls_l = [], [], []
            for k in rng.choice(len(arch.S), min(ls_per_iter, len(arch.S)), replace=False):
                s = cals(inst, cm, arch.S[k], arch.L[k], rng, ls_frac, True); f, cv = evaluate(inst, s); evals += 1
                if cv == 0:
                    ls_s.append(s); ls_f.append(f); ls_l.append(arch.L[k])
                if done():
                    break
            if ls_s:
                changed = arch.add(ls_s, ls_f, ls_l) or changed
        if variant == 'MACS' and len(arch.S):
            if changed:
                t_new = 1.0 / np.prod(np.maximum(arch.F.mean(0), 1e-9))
                if t_new > tau0:
                    tau0 = t_new; tau[:] = tau0
                    continue
            for s, f in zip(arch.S, arch.F):      # deposit rho / prod_k f_k(s) (Baran and Schaerer, 2003)
                tau[idx, s] = (1 - rho) * tau[idx, s] + rho / np.prod(np.maximum(f, 1e-9))
        elif variant == 'P-ACO' and it_s:
            F = np.array(it_f)
            for k in range(3):
                o = np.argsort(F[:, k])
                for rank, dep in [(0, 1.0), (1, 0.5)]:
                    if rank < len(o):
                        s = it_s[o[rank]]
                        tau[k, idx, s] = (1 - rho) * tau[k, idx, s] + rho * dep
    return arch.S, arch.F, evals
