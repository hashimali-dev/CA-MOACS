"""Revision round 2 experiments (requested by reviewers before IJIES submission).

E12 Published MOACO baselines (MACS, P-ACO), pure and with CALS, on the same construction graph:
    T  tuning of MACS+CALS and P-ACO+CALS on the separate tuning instance (N=200, seed 7):
       q0 in {0.8,0.9,0.95} x beta in {2,3,4} x rho in {0.05,0.1,0.2}, 5 runs each (27 settings; CA-MOACS had 25);
       the pure variants use the setting tuned for their +CALS variant.
    M  main instances (20 runs) and the 18 E8 instances (5 runs, tuned settings), plus CA-MOACS-noLS on the
       18 instances (tuned q0, beta) as the reference for the pure variants.
E13 Two-day arrivals: N real jobs on day 1 plus N on day 2 with the day-1 capacities (no idle second day);
    CA-MOACS, WS-ACS, NSGA-II, MOEA/D (tuned settings) and the heuristics, 10 runs per main instance.
E14 (timed phase, run serially so that timings are comparable) for every instance and run: CA-MOACS is
    run first and timed; then CA-MOACS-free (no pheromone computation at all, with CALS) and, on the main
    500/1000-task instances, MACS+CALS and P-ACO+CALS receive exactly that wall-clock time.

Usage: python run_round2.py --phase=T | M | X
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
from camoacs.instance import make_instance, evaluate
from camoacs import algorithms as A
from camoacs.moaco import moaco

EXTRA = '--beta1' in sys.argv
OUT = 'results'; BUDGET = 1500; TUNE_SEED = 7
INST_SEEDS = {200: [11, 211, 212, 213, 214, 215], 500: [22, 521, 522, 523, 524, 525], 1000: [33, 1031, 1032, 1033, 1034, 1035]}
MAIN = {200: 11, 500: 22, 1000: 33}


def run_alg(inst, alg, seed, p, budget=BUDGET, time_limit=None):
    q0, beta = p.get('q0', 0.98), p.get('beta', 3.0)
    if alg in ('MACS', 'MACS+CALS', 'P-ACO', 'P-ACO+CALS'):
        S, F, ev = moaco(inst, alg.split('+')[0], seed=seed, budget=budget if time_limit is None else 10 ** 9,
                         q0=q0, beta=beta, rho=p.get('rho', 0.1), use_ls=alg.endswith('+CALS'), time_limit=time_limit)
        return S, F, ev
    if alg == 'CA-MOACS-free':
        return moaco(inst, 'free', seed=seed, budget=budget if time_limit is None else 10 ** 9, q0=q0, beta=beta,
                     use_ls=True, time_limit=time_limit)
    if alg == 'CA-MOACS':
        S, F, _ = A.camoacs(inst, seed=seed, budget=budget, q0=q0, beta=beta); return S, F, budget
    if alg == 'CA-MOACS-noLS':
        S, F, _ = A.camoacs(inst, seed=seed, budget=budget, q0=q0, beta=beta, use_ls=False); return S, F, budget
    if alg == 'WS-ACS':
        S, F, _ = A.camoacs(inst, seed=seed, budget=budget, q0=q0, beta=beta, fixed_lambda=np.array([1 / 3, 1 / 3, 1 / 3]))
        return S, F, budget
    if alg == 'NSGA-II':
        S, F, _ = A.nsga2(inst, seed=seed, budget=budget, pc=p.get('pc', 0.9), pm=p.get('pm', 0.02)); return S, F, budget
    if alg == 'MOEA/D':
        S, F, _ = A.moead(inst, seed=seed, budget=budget, pc=p.get('pc', 0.9), pm=p.get('pm', 0.02), T=p.get('T', 10))
        return S, F, budget
    raise ValueError(alg)


def cohort(inst, s, n1):
    """Actual carbon (kg) and mean delay (h) of the day-1 cohort (tasks < n1) and of all tasks."""
    i = np.arange(inst.N); c1 = inst.C1[i, s]; d = inst.C3[i, s]
    return [float(c1[:n1].sum()), float(d[:n1].mean()), float(c1.sum()), float(d.mean())]


def job(a):
    exp, alg, N, iseed, run, p, budget = a
    two = exp in ('E13', 'E13C')
    inst = make_instance(N, seed=iseed, two_day=('control' if exp == 'E13C' else two), H=72 if two else 48)
    t = time.time()
    S, F, ev = run_alg(inst, alg, 3000 + run, p, budget)
    rt = time.time() - t
    Fa = np.array([evaluate(inst, s, actual=True)[0] for s in S])
    out = dict(exp=exp, alg=alg, N=N, iseed=iseed, run=run, p=p, budget=budget, evals=ev, F_fc=np.asarray(F).tolist(),
               F_act=Fa.tolist(), runtime=rt)
    if two:
        out['cohort'] = [cohort(inst, s, N) for s in S]
    return out


def greedy_job(a):
    exp, N, iseed = a
    two = exp in ('E13', 'E13C')
    inst = make_instance(N, seed=iseed, two_day=('control' if exp == 'E13C' else two), H=72 if two else 48); out = {}
    for g, fn in [('FCFS-Nearest', A.baseline_fcfs_nearest), ('Greedy-Carbon-S', A.baseline_carbon_spatial),
                  ('Greedy-Carbon-ST', A.baseline_carbon_st)]:
        s = fn(inst)
        out[g] = dict(F_act=evaluate(inst, s, actual=True)[0].tolist(), F_fc=evaluate(inst, s)[0].tolist(),
                      cohort=cohort(inst, s, N) if two else None)
    return dict(exp=exp, N=N, iseed=iseed, greedy=out)


def phase_T():
    jobs = []
    for alg in ['MACS+CALS', 'P-ACO+CALS']:
        for q0 in [0.8, 0.9, 0.95]:
            for beta in ([1.0] if EXTRA else [2.0, 3.0, 4.0]):
                for rho in [0.05, 0.1, 0.2]:
                    jobs += [('E12T', alg, 200, TUNE_SEED, r, dict(q0=q0, beta=beta, rho=rho), BUDGET) for r in range(5)]
    return jobs, [], ('raw_E12T_b1.pkl' if EXTRA else 'raw_E12T.pkl')


def phase_M():
    tun = json.load(open(f'{OUT}/tuning.json')); t2 = json.load(open(f'{OUT}/tuning_moaco.json'))
    P = {'MACS': t2['MACS+CALS'], 'MACS+CALS': t2['MACS+CALS'], 'P-ACO': t2['P-ACO+CALS'], 'P-ACO+CALS': t2['P-ACO+CALS']}
    jobs = []
    for alg, p in P.items():
        jobs += [('E12M', alg, N, s, r, p, BUDGET) for N, s in MAIN.items() for r in range(20)]
        jobs += [('E12X', alg, N, s, r, p, BUDGET) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    jobs += [('E12X', 'CA-MOACS-noLS', N, s, r, tun['CA-MOACS'], BUDGET) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    for alg in ['CA-MOACS', 'WS-ACS', 'NSGA-II', 'MOEA/D']:
        jobs += [('E13', alg, N, s, r, tun.get(alg, tun['CA-MOACS']), BUDGET) for N, s in MAIN.items() for r in range(10)]
    gj = [('E12X', N, s) for N, ss in INST_SEEDS.items() for s in ss] + [('E13', N, s) for N, s in MAIN.items()]
    return jobs, gj, 'raw_E12_E13.pkl'


def phase_X():
    """Serial timed phase (one process)."""
    tun = json.load(open(f'{OUT}/tuning.json')); t2 = json.load(open(f'{OUT}/tuning_moaco.json'))
    res = []; t0 = time.time(); fn = f'{OUT}/raw_E14.pkl'
    plan = [(N, s, r) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    if os.path.exists(fn):
        res = pickle.load(open(fn, 'rb')); done = {(r['N'], r['iseed'], r['run']) for r in res}
        res = [r for r in res if sum((q['N'], q['iseed'], q['run']) == (r['N'], r['iseed'], r['run']) for q in res) >= 2]
        plan = [p for p in plan if p not in done]; print('resuming', len(res), 'rows,', len(plan), 'left', flush=True)
    for k, (N, s, r) in enumerate(plan):
        inst = make_instance(N, seed=s)
        A.Common(inst)  # warm-up
        t = time.time(); S, F, _ = run_alg(inst, 'CA-MOACS', 3000 + r, tun['CA-MOACS']); tc = time.time() - t
        rows = [('CA-MOACS', S, F, BUDGET, tc)]
        others = [('CA-MOACS-free', tun['CA-MOACS'])]
        if s == MAIN[N] and N in (500, 1000):
            others += [('P-ACO+CALS', t2['P-ACO+CALS'])]
        for alg, p in others:
            t = time.time(); S2, F2, ev = run_alg(inst, alg, 3000 + r, p, time_limit=tc); rows.append((alg, S2, F2, ev, time.time() - t))
        for alg, S_, F_, ev, rt in rows:
            Fa = np.array([evaluate(inst, x, actual=True)[0] for x in S_])
            res.append(dict(exp='E14', alg=alg, N=N, iseed=s, run=r, evals=int(ev), F_fc=np.asarray(F_).tolist(),
                            F_act=Fa.tolist(), runtime=rt, time_limit=tc))
        if True:
            print(f'{k + 1}/{len(plan)} {time.time() - t0:.0f}s', flush=True); pickle.dump(res, open(fn, 'wb'))
    pickle.dump(res, open(fn, 'wb')); print('finished', len(res), f'{time.time() - t0:.0f}s', flush=True)


def phase_T2():
    """Round-2b tuning after the MACS deposit fix: MACS+CALS on a grid extended to q0 = 0.98 and rho = 0.3;
    P-ACO+CALS additionally with rho = 0.3 (its earlier best rho, 0.2, was at the grid edge)."""
    jobs = []
    for q0 in [0.9, 0.95, 0.98]:
        for beta in [1.0, 2.0, 3.0]:
            for rho in [0.05, 0.1, 0.2, 0.3]:
                jobs += [('E12T2', 'MACS+CALS', 200, TUNE_SEED, r, dict(q0=q0, beta=beta, rho=rho), BUDGET) for r in range(5)]
    for q0 in [0.8, 0.9, 0.95]:
        for beta in [1.0, 2.0, 3.0, 4.0]:
            jobs += [('E12T2', 'P-ACO+CALS', 200, TUNE_SEED, r, dict(q0=q0, beta=beta, rho=0.3), BUDGET) for r in range(5)]
    return jobs, [], 'raw_E12T2.pkl'


def phase_M2():
    """Reruns after the MACS fix (and P-ACO if its tuned setting changed) and the E13 day-1-only control."""
    tun = json.load(open(f'{OUT}/tuning.json')); t2 = json.load(open(f'{OUT}/tuning_moaco.json'))
    redo = json.load(open(f'{OUT}/redo_algs.json'))
    P = {a: t2[a.split('+')[0] + '+CALS'] for a in redo}
    jobs = []
    for alg, p in P.items():
        jobs += [('E12M', alg, N, s, r, p, BUDGET) for N, s in MAIN.items() for r in range(20)]
        jobs += [('E12X', alg, N, s, r, p, BUDGET) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    jobs += [('E13C', 'CA-MOACS', N, s, r, tun['CA-MOACS'], BUDGET) for N, s in MAIN.items() for r in range(10)]
    gj = [('E13C', N, s) for N, s in MAIN.items()]
    return jobs, gj, 'raw_E12_E13.pkl'


def phase_X2():
    """Equal wall-clock time for the MOACO+CALS variants on all 18 instances (MACS+CALS) and the main
    500/1000-task instances (P-ACO+CALS); serial, CA-MOACS timed first in each pair."""
    tun = json.load(open(f'{OUT}/tuning.json')); t2 = json.load(open(f'{OUT}/tuning_moaco.json'))
    fn = f'{OUT}/raw_E14b.pkl'; res = []; t0 = time.time()
    plan = [(N, s, r) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    if os.path.exists(fn):
        res = pickle.load(open(fn, 'rb')); done = {(r['N'], r['iseed'], r['run']) for r in res}
        plan = [p for p in plan if p not in done]
    for k, (N, s, r) in enumerate(plan):
        inst = make_instance(N, seed=s); cm = A.Common(inst)
        t = time.time(); S, F, _ = run_alg(inst, 'CA-MOACS', 3000 + r, tun['CA-MOACS']); tc = time.time() - t
        rows = [('CA-MOACS', S, F, BUDGET, tc)]
        others = [('MACS+CALS', t2['MACS+CALS'])]
        if s == MAIN[N] and N in (500, 1000):
            others.append(('P-ACO+CALS', t2['P-ACO+CALS']))
        for alg, p in others:
            t = time.time(); S2, F2, ev = run_alg(inst, alg, 3000 + r, p, time_limit=tc); rows.append((alg, S2, F2, ev, time.time() - t))
        for alg, S_, F_, ev, rt in rows:
            Fa = np.array([evaluate(inst, x, actual=True)[0] for x in S_])
            res.append(dict(exp='E14b', alg=alg, N=N, iseed=s, run=r, evals=int(ev), F_fc=np.asarray(F_).tolist(),
                            F_act=Fa.tolist(), runtime=rt, time_limit=tc))
        pickle.dump(res, open(fn, 'wb')); print(f'{k + 1}/{len(plan)} {time.time() - t0:.0f}s', flush=True)
    print('finished', len(res), flush=True)


def phase_T3():
    """Fairness check: CA-MOACS at q0 = 0.98 (its tuning grid stopped at 0.95, MACS was tuned up to 0.98)."""
    jobs = [('E12T3', 'CA-MOACS', 200, TUNE_SEED, r, dict(q0=0.98, beta=b), BUDGET) for b in [1.0, 2.0, 3.0, 4.0, 5.0] for r in range(5)]
    jobs += [('E12T3', 'CA-MOACS', 200, TUNE_SEED, r, dict(q0=0.95, beta=3.0), BUDGET) for r in range(5)]
    jobs += [('E12T3', 'MACS+CALS', 200, TUNE_SEED, r, dict(q0=0.98, beta=3.0, rho=0.2), BUDGET) for r in range(5)]
    return jobs, [], 'raw_E12T3.pkl'


def main():
    phase = [a.split('=')[1] for a in sys.argv if a.startswith('--phase=')][0]
    if phase == 'X':
        return phase_X()
    if phase == 'X2':
        return phase_X2()
    jobs, gj, fn = {'T': phase_T, 'M': phase_M, 'T2': phase_T2, 'M2': phase_M2, 'T3': phase_T3}[phase]()
    jobs.sort(key=lambda j: -j[2] * (2 if j[0] == 'E13' else 1))
    t = time.time(); res = []
    if os.path.exists(f'{OUT}/{fn}'):            # resume after an interruption
        res = pickle.load(open(f'{OUT}/{fn}', 'rb'))
        done = {(r['exp'], r['alg'], r['N'], r['iseed'], r['run']) for r in res if 'greedy' not in r}
        jobs = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]
        have = {(r['exp'], r['N'], r['iseed']) for r in res if 'greedy' in r}
        gj = [g for g in gj if g not in have]
        print('resuming:', len(res), 'saved,', len(jobs), 'jobs left', flush=True)
    with Pool(int(os.environ.get('NPROC', 2))) as p:
        if gj:
            res += p.map(greedy_job, gj)
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r)
            if k % 8 == 0:
                print(f'{k + 1}/{len(jobs)} done, {time.time() - t:.0f}s', flush=True)
                pickle.dump(res, open(f'{OUT}/{fn}', 'wb'))
    pickle.dump(res, open(f'{OUT}/{fn}', 'wb'))
    print('finished', len(res), f'{time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
