"""Re-runs every CA-MOACS-family experiment with the final (shared-pheromone) CA-MOACS.
Baseline runs (NSGA-II, MOEA/D, NSGA-II+CALS, P-ACO, heuristics) are reused from the first version.
Writes results/v2_jobs.pkl; merge_v2.py writes them into the usual result files.
Settings: q0 = 0.98, beta = 3, rho = xi = 0.2 (tuned on the separate tuning instance, results/tuning_moaco.txt)."""
import os, pickle, sys, time, json
from multiprocessing import Pool
import numpy as np
import run_experiments as RE, run_extra as RX, run_round2 as R2

OUT = 'results/v2_jobs.pkl'
TUN = json.load(open('results/tuning.json'))['CA-MOACS']


def jobs():
    J = []
    for N in RE.SIZES:                                                         # E1
        for alg, R in [('CA-MOACS', 20), ('CA-MOACS-noLS', 10), ('CA-MOACS-S', 10), ('WS-ACS', 10)]:
            J += [('RE', ('mo', alg, N, r, {'exp': 'E1'})) for r in range(R)]
    for fe in [0.0, 0.1, 0.2, 0.3]:                                            # E2
        J += [('RE', ('mo', 'CA-MOACS', 500, r, {'exp': 'E2', 'fc_err': fe})) for r in range(5)]
    for ld in [0.35, 0.55, 0.75]:                                              # E3
        J += [('RE', ('mo', 'CA-MOACS', 500, r, {'exp': 'E3', 'load': ld})) for r in range(5)]
    for st in ['2024-01-15', '2024-07-15', '2024-10-14']:                      # E6
        J += [('RE', ('mo', 'CA-MOACS', 500, r, {'exp': 'E6', 'start': st})) for r in range(5)]
    for q0 in [0.5, 0.7, 0.8, 0.9]:                                            # E4 (main 200-task instance)
        for beta in [1.0, 2.0, 3.0, 4.0]:
            J += [('RE', ('mo', 'CA-MOACS', 200, r, {'exp': 'E4', 'q0': q0, 'beta': beta})) for r in range(5)]
    for q0 in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:                               # E7 tuning grid
        for beta in [1.0, 2.0, 3.0, 4.0, 5.0]:
            J += [('RX', ('E7', 'CA-MOACS', 200, RX.TUNE_SEED, r, dict(q0=q0, beta=beta, rho=0.2), RX.BUDGET)) for r in range(5)]
    for N, ss in RX.INST_SEEDS.items():                                        # E8 (+ noPher of E11, noLS of E12X)
        for s in ss:
            J += [('RX', ('E8', 'CA-MOACS', N, s, r, TUN, RX.BUDGET)) for r in range(5)]
            J += [('RX', ('E8', 'CA-MOACS-noPher', N, s, r, TUN, RX.BUDGET)) for r in range(5)]
            J += [('R2', ('E12X', 'CA-MOACS-noLS', N, s, r, TUN, R2.BUDGET)) for r in range(5)]
    J += [('RX', ('E11', 'CA-MOACS-noPher', N, ss[0], r, {}, RX.BUDGET)) for N, ss in RX.INST_SEEDS.items() for r in range(10)]
    J += [('RX', ('E10', 'CA-MOACS', 200, 11, r, {}, b * RX.BUDGET)) for r in range(5) for b in (1, 4)]
    tun = json.load(open('results/tuning.json'))                               # E9 competitors, same batch as E8
    for N in [500, 1000]:
        s = RX.INST_SEEDS[N][0]
        for alg, k in [('NSGA-II', 6), ('NSGA-II', 9), ('MOEA/D', 6), ('NSGA-II+CALS', 6)]:
            J += [('RX', ('E9', alg, N, s, r, tun[alg], k * RX.BUDGET)) for r in range(5)]
    for N, s in R2.MAIN.items():                                               # E13 and control
        for alg in ['CA-MOACS', 'WS-ACS']:
            J += [('R2', ('E13', alg, N, s, r, TUN, R2.BUDGET)) for r in range(10)]
        J += [('R2', ('E13C', 'CA-MOACS', N, s, r, TUN, R2.BUDGET)) for r in range(10)]
    return J


def run(j):
    mod, a = j
    r = {'RE': RE.job, 'RX': RX.job, 'R2': R2.job}[mod](a)
    r['_mod'] = mod
    return r


def cost(j):
    a = j[1]; N = a[2]; mult = 2 if a[0] in ('E13',) else 1
    b = a[6] / 1500 if j[0] != 'RE' and len(a) > 6 else 1
    return -N * mult * b


def main():
    J = jobs(); res = []
    if os.path.exists(OUT):
        res = pickle.load(open(OUT, 'rb'))
        done = {r['_key'] for r in res}
        J = [j for j in J if str(j) not in done]
    print(len(J), 'jobs to run;', len(res), 'saved', flush=True)
    J.sort(key=cost); t = time.time()
    with Pool(2) as p:
        for k, (j, r) in enumerate(zip(J, p.imap(run, J))):
            r['_key'] = str(j); res.append(r)
            if k % 5 == 0:
                pickle.dump(res, open(OUT, 'wb')); print(f'{k + 1}/{len(J)} {time.time() - t:.0f}s', flush=True)
    pickle.dump(res, open(OUT, 'wb')); print('finished', len(res), f'{time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
