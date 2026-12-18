"""Runs all experiments of the paper and stores raw results in results/.
Usage: python run_experiments.py [--quick]
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
from camoacs.instance import make_instance, evaluate
from camoacs import algorithms as A

QUICK = '--quick' in sys.argv
OUT = 'results'; os.makedirs(OUT, exist_ok=True)
BUDGET = 300 if QUICK else 1500
SIZES = [200, 500, 1000]
R_MAIN = 2 if QUICK else 20
R_ABL = 2 if QUICK else 10
INST_SEED = {200: 11, 500: 22, 1000: 33}

MO_ALGS = {
    'CA-MOACS':       lambda inst, s: A.camoacs(inst, seed=s, budget=BUDGET),
    'NSGA-II':        lambda inst, s: A.nsga2(inst, seed=s, budget=BUDGET),
    'MOEA/D':         lambda inst, s: A.moead(inst, seed=s, budget=BUDGET),
    'CA-MOACS-noLS':  lambda inst, s: A.camoacs(inst, seed=s, budget=BUDGET, use_ls=False),
    'CA-MOACS-S':     lambda inst, s: A.camoacs(inst, seed=s, budget=BUDGET, temporal=False),
    'WS-ACS':         lambda inst, s: A.camoacs(inst, seed=s, budget=BUDGET, fixed_lambda=np.array([1/3, 1/3, 1/3])),
    'NSGA-II-6x':     lambda inst, s: A.nsga2(inst, seed=s, budget=6 * BUDGET),
    'MOEA/D-6x':      lambda inst, s: A.moead(inst, seed=s, budget=6 * BUDGET),
}


def job(args):
    kind, alg, N, run, kw = args
    inst = make_instance(N, seed=kw.get('inst_seed', INST_SEED.get(N, 1)), load=kw.get('load', 0.55),
                         fc_err=kw.get('fc_err', 0.10), start=kw.get('start', '2024-04-15'))
    t = time.time()
    if kind == 'mo':
        if 'q0' in kw:
            S, F, snaps = A.camoacs(inst, seed=500 + run, budget=BUDGET, q0=kw['q0'], beta=kw['beta'])
        else:
            S, F, snaps = MO_ALGS[alg](inst, 1000 + run)
        rt = time.time() - t
        Fa = np.array([evaluate(inst, s, actual=True)[0] for s in S])
        return dict(kind=kind, alg=alg, N=N, run=run, kw=kw, F_fc=F.tolist(), F_act=Fa.tolist(), runtime=rt,
                    snaps=[(int(e), np.asarray(f).tolist()) for e, f in snaps])
    else:
        fns = {'FCFS-Nearest': A.baseline_fcfs_nearest, 'Greedy-Carbon-S': A.baseline_carbon_spatial,
               'Greedy-Carbon-ST': A.baseline_carbon_st}
        sol = A.baseline_random(inst, run) if alg == 'Random' else fns[alg](inst)
        rt = time.time() - t
        fa, cv = evaluate(inst, sol, actual=True); ff, _ = evaluate(inst, sol)
        return dict(kind=kind, alg=alg, N=N, run=run, kw=kw, F_fc=[ff.tolist()], F_act=[fa.tolist()], runtime=rt, cv=cv)


def main():
    jobs = []
    only = [a.split('=')[1] for a in sys.argv if a.startswith('--only=')]
    only = only[0].split(',') if only else None
    # E1 main comparison + ablation
    for N in SIZES:
        for alg in [a for a in MO_ALGS if not a.endswith('6x')]:
            R = R_MAIN if alg in ('CA-MOACS', 'NSGA-II', 'MOEA/D') else R_ABL
            jobs += [('mo', alg, N, r, {'exp': 'E1'}) for r in range(R)]
        for alg in ['FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST']:
            jobs.append(('greedy', alg, N, 0, {'exp': 'E1'}))
        jobs += [('greedy', 'Random', N, r, {'exp': 'E1'}) for r in range(R_MAIN)]
    # E2 forecast error, E3 load (N=500)
    for fe in [0.0, 0.1, 0.2, 0.3]:
        kw = {'exp': 'E2', 'fc_err': fe}
        jobs += [('mo', 'CA-MOACS', 500, r, kw) for r in range(2 if QUICK else 5)]
        jobs += [('greedy', g, 500, 0, kw) for g in ['FCFS-Nearest', 'Greedy-Carbon-ST']]
    for ld in [0.35, 0.55, 0.75]:
        kw = {'exp': 'E3', 'load': ld}
        jobs += [('mo', 'CA-MOACS', 500, r, kw) for r in range(2 if QUICK else 5)]
        jobs += [('greedy', g, 500, 0, kw) for g in ['FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST']]
    # E5 equal-run-time comparison: evolutionary baselines with 6x the evaluation budget
    for N in [500, 1000]:
        for alg in ['NSGA-II-6x', 'MOEA/D-6x']:
            jobs += [('mo', alg, N, r, {'exp': 'E5'}) for r in range(2 if QUICK else 10)]
    # E6 seasonal robustness on real 2024 carbon-intensity windows (N=500)
    for st in ['2024-01-15', '2024-07-15', '2024-10-14']:
        kw = {'exp': 'E6', 'start': st}
        for alg in ['CA-MOACS', 'NSGA-II', 'MOEA/D']:
            jobs += [('mo', alg, 500, r, kw) for r in range(2 if QUICK else 5)]
        jobs += [('greedy', g, 500, 0, kw) for g in ['FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST']]
    # E4 parameter sensitivity (N=200)
    for q0 in [0.5, 0.7, 0.8, 0.9]:
        for beta in [1.0, 2.0, 3.0, 4.0]:
            jobs += [('mo', 'CA-MOACS', 200, r, {'exp': 'E4', 'q0': q0, 'beta': beta}) for r in range(2 if QUICK else 5)]
    if only:
        jobs = [j for j in jobs if j[4]['exp'] in only]
    if '--fixS' in sys.argv:   # re-run the spatial-only ablation with spatial-only seeds
        jobs = [j for j in jobs if j[1] == 'CA-MOACS-S']; only = ['fixS']
    # longest first for load balance
    jobs.sort(key=lambda j: -j[2] if j[0] == 'mo' else 0)
    t = time.time(); res = []
    with Pool(2) as p:
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r)
            if k % 20 == 0:
                print(f'{k+1}/{len(jobs)} done, {time.time()-t:.0f}s', flush=True)
                pickle.dump(res, open(f'{OUT}/raw{"_quick" if QUICK else ""}{"_"+"_".join(only) if only else ""}.pkl', 'wb'))
    pickle.dump(res, open(f'{OUT}/raw{"_quick" if QUICK else ""}{"_"+"_".join(only) if only else ""}.pkl', 'wb'))
    print('finished', len(res), f'{time.time()-t:.0f}s')


if __name__ == '__main__':
    main()
