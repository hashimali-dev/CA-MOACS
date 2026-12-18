"""CA-MOACS and comparison algorithms (NSGA-II, MOEA/D, greedy baselines)."""
import numpy as np
from .instance import evaluate

# ---------------------------------------------------------------- utilities

def simplex_lattice(h, m=3):
    out = []
    for a in range(h + 1):
        for b in range(h + 1 - a):
            out.append((a / h, b / h, (h - a - b) / h))
    return np.array(out)


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def nondominated_mask(F):
    n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
        if dom.any():
            keep[i] = False
            continue
        dominated_by_i = np.all(F[i] <= F, 1) & np.any(F[i] < F, 1)
        keep[dominated_by_i] = False
    # remove exact duplicates
    _, first = np.unique(np.round(F, 9), axis=0, return_index=True)
    dup = np.ones(n, bool); dup[first] = False
    keep &= ~dup
    return keep


def fast_nd_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]; cnt = np.zeros(n, int); fronts = [[]]
    for p in range(n):
        le = np.all(F[p] <= F, 1) & np.any(F[p] < F, 1)
        ge = np.all(F <= F[p], 1) & np.any(F < F[p], 1)
        S[p] = list(np.flatnonzero(le)); cnt[p] = ge.sum()
        if cnt[p] == 0:
            fronts[0].append(p)
    k = 0
    while fronts[k]:
        nxt = []
        for p in fronts[k]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        k += 1; fronts.append(nxt)
    return fronts[:-1]


def crowding(F):
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(F[:, k]); rng = F[o[-1], k] - F[o[0], k]
        cd[o[0]] = cd[o[-1]] = np.inf
        if rng > 0:
            cd[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / rng
    return cd


def truncate(F, size):
    """indices to keep (crowding-distance truncation of a non-dominated set)."""
    idx = np.arange(len(F))
    while len(idx) > size:
        cd = crowding(F[idx])
        idx = np.delete(idx, np.argmin(cd))
    return idx


def window_max(Uf, b, l):
    W = Uf[b]
    for k in range(1, l):
        W = np.maximum(W, Uf[b + k])
    return W


class Common:
    """Per-instance pre-computations shared by the algorithms."""
    def __init__(self, inst):
        self.inst = inst
        N = inst.N
        C = np.stack([inst.C1fc, inst.C2, inst.C3])          # (3,N,Omax)
        valid = np.isfinite(C[0])
        self.valid = valid
        Cm = np.where(valid, C, np.nan)
        mn = np.nanmin(Cm, 2, keepdims=True); mx = np.nanmax(Cm, 2, keepdims=True)
        mean = np.nanmean(Cm, 2, keepdims=True)
        eps = 0.05 * mean + np.array([1e-6, 1e-6, 0.5])[:, None, None]
        eta = (mn + eps) / (np.where(valid, C, 1.0) + eps)
        self.logeta = np.where(valid, np.log(eta), -np.inf)   # (3,N,Omax)
        self.Nrm = np.where(valid, (np.where(valid, C, 0) - mn) / (mx - mn + 1e-12), np.inf)
        self.dt = np.flatnonzero(~inst.ls)                     # delay-tolerant tasks
        self.capf = np.repeat(inst.cap, inst.H).astype(float)


# ---------------------------------------------------------------- greedy baselines

def greedy(inst, key, spatial_only=False, rng=None):
    """Assign tasks in order to the feasible option with minimum key (N,Omax)."""
    Uf = np.zeros(inst.D * inst.H)
    sol = np.zeros(inst.N, int)
    for i in inst.order:
        n = inst.nopt[i]; b = inst.base[i, :n]; l = inst.l[i]; c = inst.c[i]
        W = window_max(Uf, b, l)
        feas = W + c <= inst.capo[i, :n]
        if feas.any():
            cand = np.flatnonzero(feas)
            if spatial_only:
                s = inst.os[i, cand]; cand = cand[s == s.min()]
            if rng is not None:
                j = rng.choice(cand)
            else:
                j = cand[np.argmin(key[i, cand])]
        else:
            j = int(np.argmin(W + c - inst.capo[i, :n]))
        sol[i] = j
        bj = inst.base[i, j]; Uf[bj:bj + l] += c
    return sol


def baseline_fcfs_nearest(inst):
    key = (inst.os - inst.arr[:, None]) * 1e4 + inst.rtt[inst.origin[:, None], inst.od]
    return greedy(inst, key)


def baseline_carbon_spatial(inst):
    return greedy(inst, inst.C1fc, spatial_only=True)


def baseline_carbon_st(inst):
    return greedy(inst, inst.C1fc)


def baseline_cost(inst):
    return greedy(inst, inst.C2)


def baseline_random(inst, seed):
    return greedy(inst, None, rng=np.random.default_rng(seed))


# ---------------------------------------------------------------- CA-MOACS

def cals(inst, cm, sol, lam, rng, ls_frac=0.2, temporal=True):
    """Carbon-aware local search (Sec. 4.3): relocate a sample of delay-tolerant tasks to the
    capacity-feasible option that minimises the weighted, per-task normalised contribution."""
    sol = sol.copy(); idx = np.arange(inst.N)
    Uf = np.zeros(inst.D * inst.H)
    b0 = inst.base[idx, sol]
    for k in range(int(inst.l.max())):
        m = inst.l > k
        np.add.at(Uf, b0[m] + k, inst.c[m])
    K = max(1, int(ls_frac * cm.dt.size))
    for i in rng.choice(cm.dt, K, replace=False):
        n = inst.nopt[i]; b = inst.base[i, :n]; l = inst.l[i]; c = inst.c[i]
        bj = b[sol[i]]; Uf[bj:bj + l] -= c
        W = window_max(Uf, b, l)
        cand = np.flatnonzero(W + c <= inst.capo[i, :n])
        if not temporal:
            cand = cand[inst.os[i, cand] == inst.os[i, sol[i]]] if cand.size else cand
        if cand.size:
            g = lam[0] * cm.Nrm[0, i, cand] + lam[1] * cm.Nrm[1, i, cand] + lam[2] * cm.Nrm[2, i, cand]
            sol[i] = cand[np.argmin(g)]
        bj = b[sol[i]]; Uf[bj:bj + l] += c
    return sol


class Archive:
    def __init__(self, size):
        self.size = size; self.S = []; self.F = np.zeros((0, 3)); self.L = []

    def add(self, sols, Fs, lams):
        S = self.S + list(sols); F = np.vstack([self.F] + [np.atleast_2d(f) for f in Fs]); L = self.L + list(lams)
        keep = np.flatnonzero(nondominated_mask(F))
        if len(keep) > self.size:
            keep = keep[truncate(F[keep], self.size)]
        changed = set(map(id, (S[k] for k in keep))) != set(map(id, self.S))
        self.S = [S[k] for k in keep]; self.F = F[keep]; self.L = [L[k] for k in keep]
        return changed


def camoacs(inst, seed=0, budget=1500, n_ants=15, q0=0.98, beta=3.0, xi=None, rho=0.2, tau0=0.1,
            archive_size=50, ls_per_iter=3, ls_frac=0.2, temporal=True, use_ls=True,
            fixed_lambda=None, snapshots=10, common=None, seed_greedy=True, pheromone='shared'):
    """CA-MOACS. pheromone='shared' (final version, Sec. 4.4): one pheromone matrix shared by all objectives,
    ant m weights only the heuristics, p ~ tau * prod_k eta_k^(beta*lambda_k); ACS local update towards tau0;
    after each iteration, if the archive changed and tau0' = 1/prod_k mean_k(f) over the archive exceeds tau0,
    the matrix is re-initialised to tau0', otherwise every archive member s deposits rho / prod_k f_k(s)
    (the pheromone model of MACS, Baran and Schaerer 2003). pheromone='multi': the first version, one matrix per
    objective, weighted-product aggregation and per-objective quality min f_k / f_k (CA-MOACS-MP ablation).
    Defaults are the settings tuned on the separate tuning instance (q0=0.98, beta=3, rho=xi=0.2)."""
    xi = rho if xi is None else xi
    rng = np.random.default_rng(seed)
    cm = common or Common(inst)
    N, Om = inst.N, inst.base.shape[1]
    shared = pheromone == 'shared'
    tau = None if shared else np.full((3, N, Om), tau0)
    lam_set = simplex_lattice(4) if fixed_lambda is None else np.tile(fixed_lambda, (n_ants, 1))
    lam_set = lam_set[:n_ants] if len(lam_set) >= n_ants else lam_set[rng.integers(0, len(lam_set), n_ants)]
    arch = Archive(archive_size)
    evals = 0; snaps = []; marks = set(np.linspace(budget / snapshots, budget, snapshots).astype(int))
    idx = np.arange(N)
    if seed_greedy:   # same four heuristic seeds that the evolutionary baselines receive
        seeds = _seeds(inst) if temporal else [greedy(inst, inst.C1fc, spatial_only=True), baseline_fcfs_nearest(inst),
                                               greedy(inst, inst.C2, spatial_only=True)]   # spatial-only seeds
        for sol, lam in zip(seeds, [(1, 0, 0), (0, 0, 1), (0, 1, 0), (0.5, 0, 0.5)]):
            f, cv = evaluate(inst, sol); evals += 1
            if cv == 0:
                arch.add([sol], [f], [np.array(lam, float)])
    if shared:
        fm = arch.F.mean(0) if len(arch.F) else np.ones(3)
        tau0 = 1.0 / np.prod(np.maximum(fm, 1e-9)); tau = np.full((N, Om), tau0)

    def construct(lam):
        Uf = np.zeros(inst.D * inst.H); sol = np.zeros(N, int); cv = 0.0
        for i in inst.order:
            n = inst.nopt[i]; b = inst.base[i, :n]; l = inst.l[i]; c = inst.c[i]
            W = window_max(Uf, b, l)
            feas = W + c <= inst.capo[i, :n]
            if feas.any():
                cand = np.flatnonzero(feas)
                if not temporal:
                    s = inst.os[i, cand]; cand = cand[s == s.min()]
                if shared:
                    sc = np.log(tau[i, cand]) + beta * (lam[0] * cm.logeta[0, i, cand] + lam[1] * cm.logeta[1, i, cand]
                                                        + lam[2] * cm.logeta[2, i, cand])
                else:
                    sc = (lam[0] * (np.log(tau[0, i, cand]) + beta * cm.logeta[0, i, cand]) +
                          lam[1] * (np.log(tau[1, i, cand]) + beta * cm.logeta[1, i, cand]) +
                          lam[2] * (np.log(tau[2, i, cand]) + beta * cm.logeta[2, i, cand]))
                if rng.random() < q0:
                    j = cand[np.argmax(sc)]
                else:
                    p = np.exp(sc - sc.max()); p /= p.sum()
                    j = cand[min(np.searchsorted(np.cumsum(p), rng.random()), cand.size - 1)]
            else:
                over = W + c - inst.capo[i, :n]; j = int(np.argmin(over)); cv += over[j] * l
            sol[i] = j
            bj = b[j]; Uf[bj:bj + l] += c
            if shared:
                tau[i, j] = (1 - xi) * tau[i, j] + xi * tau0               # ACS local update
            else:
                tau[:, i, j] = (1 - xi) * tau[:, i, j] + xi * tau0
        return sol

    def local_search(sol, lam):
        return cals(inst, cm, sol, lam, rng, ls_frac, temporal)

    while evals < budget:
        perm = rng.permutation(len(lam_set))
        new_s, new_f, new_l = [], [], []
        for a in perm:
            lam = lam_set[a]
            s = construct(lam); f, cv = evaluate(inst, s); evals += 1
            if cv == 0:
                new_s.append(s); new_f.append(f); new_l.append(lam)
            if evals in marks:
                snaps.append((evals, arch.F.copy() if len(arch.F) else np.atleast_2d(f)))
            if evals >= budget:
                break
        changed = arch.add(new_s, new_f, new_l) if new_s else False
        if use_ls and len(arch.S) and evals < budget:
            ls_s, ls_f, ls_l = [], [], []
            for k in rng.choice(len(arch.S), min(ls_per_iter, len(arch.S)), replace=False):
                s = local_search(arch.S[k], arch.L[k]); f, cv = evaluate(inst, s); evals += 1
                if cv == 0:
                    ls_s.append(s); ls_f.append(f); ls_l.append(arch.L[k])
                if evals in marks:
                    snaps.append((evals, arch.F.copy()))
                if evals >= budget:
                    break
            if ls_s:
                changed = arch.add(ls_s, ls_f, ls_l) or changed
        if shared:
            if len(arch.S):
                if changed:
                    t_new = 1.0 / np.prod(np.maximum(arch.F.mean(0), 1e-9))
                    if t_new > tau0:
                        tau0 = t_new; tau[:] = tau0
                        continue
                for s, f in zip(arch.S, arch.F):
                    tau[idx, s] = (1 - rho) * tau[idx, s] + rho / np.prod(np.maximum(f, 1e-9))
            continue
        # first version: ACS global update of every matrix by archive members (per-objective quality)
        if len(arch.S):
            fmin = arch.F.min(0)
            for s, f in zip(arch.S, arch.F):
                q = fmin / np.maximum(f, 1e-12)
                for k in range(3):
                    tau[k, idx, s] = (1 - rho) * tau[k, idx, s] + rho * q[k]
    return arch.S, arch.F, snaps


# ---------------------------------------------------------------- evolutionary baselines

def repair(inst, genes):
    """Sequential decoder: keep gene if feasible, else nearest feasible option (same DC, closest start)."""
    Uf = np.zeros(inst.D * inst.H); out = genes.copy()
    for i in inst.order:
        n = inst.nopt[i]; b = inst.base[i, :n]; l = inst.l[i]; c = inst.c[i]; g = out[i]
        bg = b[g]
        if Uf[bg:bg + l].max() + c > inst.capo[i, g]:
            W = window_max(Uf, b, l)
            feas = W + c <= inst.capo[i, :n]
            if feas.any():
                cand = np.flatnonzero(feas)
                dist = np.abs(inst.os[i, cand] - inst.os[i, g]) + 100 * (inst.od[i, cand] != inst.od[i, g])
                g = cand[np.argmin(dist)]
            else:
                g = int(np.argmin(W + c - inst.capo[i, :n]))
            out[i] = g
        bg = b[g]; Uf[bg:bg + l] += c
    return out


def _seeds(inst):
    return [baseline_carbon_st(inst), baseline_fcfs_nearest(inst), baseline_cost(inst), baseline_carbon_spatial(inst)]


def _variation(inst, p1, p2, rng, pc=0.9, pm=0.02):
    child = p1.copy()
    if rng.random() < pc:
        m = rng.random(inst.N) < 0.5; child[m] = p2[m]
    mm = rng.random(inst.N) < pm
    child[mm] = (rng.random(mm.sum()) * inst.nopt[mm]).astype(int)
    return child


def _eval_pop(inst, P):
    out = [evaluate(inst, s) for s in P]
    F = np.array([o[0] for o in out]); CV = np.array([o[1] for o in out])
    return F, CV


def nsga2(inst, seed=0, budget=1500, pop=50, snapshots=10, pc=0.9, pm=0.02, n_ls=0, ls_frac=0.2):
    """NSGA-II; with n_ls > 0 a memetic variant that applies CALS to n_ls random first-front members per
    generation, each with a random simplex-lattice weight vector (every CALS call counts as one evaluation)."""
    rng = np.random.default_rng(seed)
    cm = Common(inst) if n_ls else None; lat = simplex_lattice(4)
    P = _seeds(inst) + [repair(inst, (rng.random(inst.N) * inst.nopt).astype(int)) for _ in range(pop - 4)]
    F, CV = _eval_pop(inst, P); evals = pop; snaps = []
    marks = list(np.linspace(budget / snapshots, budget, snapshots).astype(int))

    def rank_crowd(F, CV):
        # constraint-domination: feasible first, then by CV
        n = len(F); rank = np.zeros(n); cd = np.zeros(n)
        feas = np.flatnonzero(CV == 0); inf = np.flatnonzero(CV > 0)
        r = 0
        if feas.size:
            for fr in fast_nd_sort(F[feas]):
                ids = feas[fr]; rank[ids] = r; cd[ids] = crowding(F[ids]); r += 1
        if inf.size:
            rank[inf] = r + np.argsort(np.argsort(CV[inf]))
        return rank, cd

    rank, cd = rank_crowd(F, CV)
    while evals < budget:
        kids = []
        for _ in range(pop - (n_ls if n_ls else 0)):
            a, b = rng.integers(0, pop, 2); p1 = a if (rank[a], -cd[a]) < (rank[b], -cd[b]) else b
            a, b = rng.integers(0, pop, 2); p2 = a if (rank[a], -cd[a]) < (rank[b], -cd[b]) else b
            kids.append(repair(inst, _variation(inst, P[p1], P[p2], rng, pc, pm)))
        if n_ls:
            f0 = np.flatnonzero(rank == 0)
            for k in rng.choice(f0, min(n_ls, f0.size), replace=False):
                kids.append(cals(inst, cm, P[k], lat[rng.integers(len(lat))], rng, ls_frac))
        Fk, CVk = _eval_pop(inst, kids); evals += len(kids)
        P = P + kids; F = np.vstack([F, Fk]); CV = np.concatenate([CV, CVk])
        rank, cd = rank_crowd(F, CV)
        sel = np.lexsort((-cd, rank))[:pop]
        P = [P[k] for k in sel]; F = F[sel]; CV = CV[sel]; rank = rank[sel]; cd = cd[sel]
        while marks and evals >= marks[0]:
            fe = F[CV == 0]; snaps.append((marks.pop(0), fe[nondominated_mask(fe)] if len(fe) else fe))
    fe = np.flatnonzero(CV == 0)
    nd = fe[nondominated_mask(F[fe])]
    return [P[k] for k in nd], F[nd], snaps


def moead(inst, seed=0, budget=1500, h=8, T=10, nr=2, delta=0.9, snapshots=10, pc=0.9, pm=0.02):
    rng = np.random.default_rng(seed)
    Wt = np.maximum(simplex_lattice(h), 1e-6); pop = len(Wt)
    B = np.argsort(((Wt[:, None, :] - Wt[None]) ** 2).sum(-1), 1)[:, :T]
    P = _seeds(inst) + [repair(inst, (rng.random(inst.N) * inst.nopt).astype(int)) for _ in range(pop - 4)]
    F, CV = _eval_pop(inst, P); evals = pop
    feas0 = np.flatnonzero(CV == 0)
    z = F[feas0].min(0) if feas0.size else F.min(0); arch = Archive(100)
    arch.add([P[k] for k in feas0], list(F[feas0]), [None] * feas0.size)   # only feasible schedules enter the archive
    snaps = []; marks = list(np.linspace(budget / snapshots, budget, snapshots).astype(int))

    def gte(f, w, z, nad):
        return np.max(w * np.abs((f - z) / np.maximum(nad - z, 1e-12)), -1)

    while evals < budget:
        nad = F.max(0)
        for p in rng.permutation(pop):
            pool = B[p] if rng.random() < delta else np.arange(pop)
            a, b = rng.choice(pool, 2, replace=False)
            child = repair(inst, _variation(inst, P[a], P[b], rng, pc, pm))
            fc, cvc = evaluate(inst, child); evals += 1
            if cvc == 0:
                z = np.minimum(z, fc); arch.add([child], [fc], [None])
                c = 0
                for q in rng.permutation(pool):
                    if gte(fc, Wt[q], z, nad) <= gte(F[q], Wt[q], z, nad) or CV[q] > 0:
                        P[q] = child; F[q] = fc; CV[q] = 0; c += 1
                        if c >= nr:
                            break
            while marks and evals >= marks[0]:
                snaps.append((marks.pop(0), arch.F.copy()))
            if evals >= budget:
                break
    return arch.S, arch.F, snaps
