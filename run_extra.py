"""Additional experiments added in the revision.

E7  Parameter tuning of every multi-objective algorithm on a separate tuning instance (N=200, instance seed 7),
    so that no algorithm is tuned on a test instance.
E8  Generalisation over instances: 6 instances per size (the original one plus 5 new workload samples),
    CA-MOACS vs tuned NSGA-II, tuned MOEA/D and a memetic NSGA-II that uses the same CALS local search.
E9  Equal run-time comparison on the 500- and 1000-task instances (all algorithms timed in the same batch).
E10 CA-MOACS with a 4x budget (6000 evaluations) on 200 tasks, for the optimality-gap discussion.

Usage: python run_extra.py --phase=1   (E7)
       python run_extra.py --phase=2   (E8, E9, E10; reads results/tuning.json written by analyze_extra.py --tune)
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
from camoacs.instance import make_instance, evaluate
from camoacs import algorithms as A

OUT = 'results'; os.makedirs(OUT, exist_ok=True)
BUDGET = 1500
TUNE_SEED = 7
INST_SEEDS = {200: [11, 211, 212, 213, 214, 215], 500: [22, 521, 522, 523, 524, 525],
              1000: [33, 1031, 1032, 1033, 1034, 1035]}


def run_alg(inst, alg, seed, p, budget=BUDGET):
    if alg == 'CA-MOACS':
        return A.camoacs(inst, seed=seed, budget=budget, q0=p.get('q0', 0.98), beta=p.get('beta', 3.0), rho=p.get('rho', 0.2))
    if alg == 'CA-MOACS-noPher':
        return A.camoacs(inst, seed=seed, budget=budget, q0=p.get('q0', 0.98), beta=p.get('beta', 3.0), xi=0.0, rho=0.0)
    if alg == 'NSGA-II':
        return A.nsga2(inst, seed=seed, budget=budget, pc=p.get('pc', 0.9), pm=p.get('pm', 0.02))
    if alg == 'NSGA-II+CALS':
        return A.nsga2(inst, seed=seed, budget=budget, pc=p.get('pc', 0.9), pm=p.get('pm', 0.02), n_ls=3)
    if alg == 'MOEA/D':
        return A.moead(inst, seed=seed, budget=budget, pc=p.get('pc', 0.9), pm=p.get('pm', 0.02), T=p.get('T', 10))
    raise ValueError(alg)


def job(a):
    exp, alg, N, iseed, run, p, budget = a
    inst = make_instance(N, seed=iseed)
    t = time.time()
    S, F, _ = run_alg(inst, alg, (1000 if exp == 'E11' else 2000) + run, p, budget)
    rt = time.time() - t
    Fa = np.array([evaluate(inst, s, actual=True)[0] for s in S])
    return dict(exp=exp, alg=alg, N=N, iseed=iseed, run=run, p=p, budget=budget, F_fc=np.asarray(F).tolist(),
                F_act=Fa.tolist(), runtime=rt)


def greedy_job(a):
    exp, N, iseed = a
    inst = make_instance(N, seed=iseed); out = {}
    for g, fn in [('FCFS-Nearest', A.baseline_fcfs_nearest), ('Greedy-Carbon-S', A.baseline_carbon_spatial),
                  ('Greedy-Carbon-ST', A.baseline_carbon_st)]:
        s = fn(inst); out[g] = dict(F_act=evaluate(inst, s, actual=True)[0].tolist(), F_fc=evaluate(inst, s)[0].tolist())
    return dict(exp=exp, N=N, iseed=iseed, greedy=out)


def phase1():
    jobs = []
    for pc in [0.7, 0.9, 1.0]:
        for pm in [0.002, 0.005, 0.01, 0.02, 0.05]:
            jobs += [('E7', 'NSGA-II', 200, TUNE_SEED, r, dict(pc=pc, pm=pm), BUDGET) for r in range(5)]
    for T in [10, 20]:
        for pm in [0.002, 0.005, 0.01, 0.02, 0.05]:
            jobs += [('E7', 'MOEA/D', 200, TUNE_SEED, r, dict(pc=0.9, pm=pm, T=T), BUDGET) for r in range(5)]
    for q0 in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
        for beta in [1.0, 2.0, 3.0, 4.0, 5.0]:
            jobs += [('E7', 'CA-MOACS', 200, TUNE_SEED, r, dict(q0=q0, beta=beta, rho=0.2), BUDGET) for r in range(5)]
    return jobs, 'raw_E7.pkl'


def phase2():
    tun = json.load(open(f'{OUT}/tuning.json'))
    jobs = []
    for N, seeds in INST_SEEDS.items():
        for s in seeds:
            for alg in ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'NSGA-II+CALS']:
                jobs += [('E8', alg, N, s, r, tun[alg], BUDGET) for r in range(5)]
    for N in [500, 1000]:
        s = INST_SEEDS[N][0]
        for alg, k in [('NSGA-II', 6), ('NSGA-II', 9), ('MOEA/D', 6), ('NSGA-II+CALS', 6)]:
            jobs += [('E9', alg, N, s, r, tun[alg], k * BUDGET) for r in range(5)]
    jobs += [('E10', 'CA-MOACS', 200, 11, r, {}, 4 * BUDGET) for r in range(5)]
    jobs += [('E10', 'CA-MOACS', 200, 11, r, {}, BUDGET) for r in range(5)]
    return jobs, 'raw_E8_E9_E10.pkl'


def phase3():
    """E11 pheromone ablation (rho = xi = 0, so the transition rule uses the heuristic information only):
    main instances with the main settings and E1 seeds (10 runs), and the 18 E8 instances with tuned settings (5 runs)."""
    tun = json.load(open(f'{OUT}/tuning.json'))
    jobs = [('E11', 'CA-MOACS-noPher', N, INST_SEEDS[N][0], r, {}, BUDGET) for N in INST_SEEDS for r in range(10)]
    jobs += [('E8', 'CA-MOACS-noPher', N, s, r, tun['CA-MOACS'], BUDGET) for N, ss in INST_SEEDS.items() for s in ss for r in range(5)]
    return jobs, 'raw_E11.pkl'


def main():
    phase = [a.split('=')[1] for a in sys.argv if a.startswith('--phase=')][0]
    jobs, fn = {'1': phase1, '2': phase2, '3': phase3}[phase]()
    jobs.sort(key=lambda j: -j[2] * j[6])
    t = time.time(); res = []
    with Pool(2) as p:
        if phase == '2':
            res += p.map(greedy_job, [('E8', N, s) for N, ss in INST_SEEDS.items() for s in ss])
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r)
            if k % 20 == 0:
                print(f'{k + 1}/{len(jobs)} done, {time.time() - t:.0f}s', flush=True)
                pickle.dump(res, open(f'{OUT}/{fn}', 'wb'))
    pickle.dump(res, open(f'{OUT}/{fn}', 'wb'))
    print('finished', len(res), f'{time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
