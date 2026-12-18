"""Analysis of the revision experiments.
  --tune : E7 -> results/tuning.json (best configuration of each algorithm on the separate tuning instance)
  --main : E8, E9, E10 -> results/extra_summary.json / extra_summary.txt
Selection rule and statistics as in audit.py.
"""
import json, pickle, sys
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from camoacs.metrics import hv3d, igd, Normaliser
from audit_lib import act_nd, front, pick, a12, holm, sd, REF

R = 'results'

if '--tune' in sys.argv:
    res = pickle.load(open(f'{R}/raw_E7.pkl', 'rb'))
    nrm = Normaliser([act_nd(r) for r in res])
    grid = {}
    for r in res:
        grid.setdefault((r['alg'], json.dumps(r['p'], sort_keys=True)), []).append(hv3d(nrm(act_nd(r)), REF))
    best, table = {}, {}
    for (alg, p), v in sorted(grid.items()):
        table.setdefault(alg, []).append((p, float(np.mean(v)), sd(v), len(v)))
    lines = []
    for alg, rows in table.items():
        rows.sort(key=lambda x: -x[1]); best[alg] = json.loads(rows[0][0])
        lines.append(f'\n{alg}: best {rows[0][0]}  (worst/best HV ratio {rows[-1][1] / rows[0][1]:.3f})')
        lines += [f'  {p:40s} HV {m:.3f} ± {s:.3f} (n={n})' for p, m, s, n in rows]
    best['NSGA-II+CALS'] = best['NSGA-II']
    json.dump(dict(best=best, grid={a: rows for a, rows in table.items()}), open(f'{R}/tuning_grid.json', 'w'), indent=1)
    json.dump(best, open(f'{R}/tuning.json', 'w'), indent=1)
    txt = '\n'.join(lines); open(f'{R}/tuning.txt', 'w').write(txt); print(txt)

if '--main' in sys.argv:
    res = pickle.load(open(f'{R}/raw_E8_E9_E10.pkl', 'rb'))
    greedy = {(r['N'], r['iseed']): r['greedy'] for r in res if 'greedy' in r}
    runs = [r for r in res if 'greedy' not in r]
    ALGS = ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'NSGA-II+CALS']
    out = {'E8': {}, 'E9': {}, 'E10': {}}
    L = []
    # ---------------- E8: per instance, HV/IGD normalised over all runs + heuristics of that instance
    inst_mean = {a: [] for a in ALGS}; inst_keys = []
    per_inst_tests = []
    for (N, s) in sorted(greedy):
        rs = [r for r in runs if r['exp'] == 'E8' and r['N'] == N and r['iseed'] == s]
        g = greedy[(N, s)]
        nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g.values()])
        d = {}
        for a in ALGS:
            rr = [r for r in rs if r['alg'] == a]
            hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]; ig = [igd(nrm(act_nd(r)), nrm.ref_front) for r in rr]
            kn = [pick(*front(r), 'knee') for r in rr]; mc = [pick(*front(r), 'min') for r in rr]
            b1 = [pick(*front(r), 'budget', 1.0) for r in rr]
            fc = g['FCFS-Nearest']['F_act']
            d[a] = dict(n=len(rr), hv=float(np.mean(hv)), hv_sd=sd(hv), igd=float(np.mean(ig)), hv_all=hv, igd_all=ig,
                        rt=float(np.mean([r['runtime'] for r in rr])),
                        knee=np.mean(kn, 0).tolist(), mincarb=np.mean(mc, 0).tolist(),
                        b1=float(np.mean([p[0] for p in b1 if p is not None])) if any(p is not None for p in b1) else None,
                        red_knee=100 * (1 - np.mean(kn, 0)[0] / fc[0]), red_min=100 * (1 - np.mean(mc, 0)[0] / fc[0]))
            inst_mean[a].append(d[a]['hv'])
        for a in ALGS[1:]:
            p = mannwhitneyu(d['CA-MOACS']['hv_all'], d[a]['hv_all']).pvalue
            per_inst_tests.append(dict(N=N, iseed=s, alg=a, p=float(p), A12=a12(d['CA-MOACS']['hv_all'], d[a]['hv_all'])))
        d['greedy'] = {k: v['F_act'] for k, v in g.items()}
        out['E8'][f'{N}|{s}'] = d; inst_keys.append((N, s))
        L.append(f"E8 N={N} inst={s}: " + '  '.join(f"{a} HV {d[a]['hv']:.3f}±{d[a]['hv_sd']:.3f} IGD {d[a]['igd']:.3f} knee -{d[a]['red_knee']:.1f}%@{d[a]['knee'][2]:.2f}h min -{d[a]['red_min']:.1f}%@{d[a]['mincarb'][2]:.2f}h" for a in ALGS)
                 + f"  GST -{100*(1-g['Greedy-Carbon-ST']['F_act'][0]/g['FCFS-Nearest']['F_act'][0]):.1f}%@{g['Greedy-Carbon-ST']['F_act'][2]:.2f}h")
    adj = holm([t['p'] for t in per_inst_tests])
    for t, q in zip(per_inst_tests, adj):
        t['p_holm'] = float(q)
    out['E8_tests_per_instance'] = per_inst_tests
    # instance-level paired test (18 instances): Wilcoxon signed-rank on per-instance mean HV
    out['E8_instance_level'] = {}
    for a in ALGS[1:]:
        x = np.array(inst_mean['CA-MOACS']); y = np.array(inst_mean[a])
        w = wilcoxon(x, y, alternative='two-sided')
        out['E8_instance_level'][a] = dict(n_inst=len(x), wins=int((x > y).sum()), p=float(w.pvalue), mean_ratio=float(np.mean(x / y)))
        L.append(f"E8 instance-level CA-MOACS vs {a}: wins {int((x > y).sum())}/{len(x)}, Wilcoxon signed-rank p={w.pvalue:.2e}, mean HV ratio {np.mean(x / y):.3f}")
    L.append(f"E8 per-instance rank-sum tests: max Holm-adjusted p = {max(t['p_holm'] for t in per_inst_tests):.2e}, min A12 = {min(t['A12'] for t in per_inst_tests):.3f}, n tests = {len(per_inst_tests)}")
    for N in [200, 500, 1000]:
        ks = [k for k in out['E8'] if k.startswith(f'{N}|')]
        for a in ALGS:
            L.append(f"E8 N={N} {a:13s} mean over 6 instances: HV {np.mean([out['E8'][k][a]['hv'] for k in ks]):.3f} "
                     f"(range {min(out['E8'][k][a]['hv'] for k in ks):.3f}-{max(out['E8'][k][a]['hv'] for k in ks):.3f}); "
                     f"knee red {np.mean([out['E8'][k][a]['red_knee'] for k in ks]):.1f}% at {np.mean([out['E8'][k][a]['knee'][2] for k in ks]):.2f} h; "
                     f"min-carbon red {np.mean([out['E8'][k][a]['red_min'] for k in ks]):.1f}% at {np.mean([out['E8'][k][a]['mincarb'][2] for k in ks]):.2f} h; rt {np.mean([out['E8'][k][a]['rt'] for k in ks]):.1f}s")
        gst = [100 * (1 - out['E8'][k]['greedy']['Greedy-Carbon-ST'][0] / out['E8'][k]['greedy']['FCFS-Nearest'][0]) for k in ks]
        L.append(f"E8 N={N} Greedy-Carbon-ST red {np.mean(gst):.1f}% (range {min(gst):.1f}-{max(gst):.1f})")
    # ---------------- E9: equal time, original instances, same batch timing (CA-MOACS from E8 instance 0)
    for N in [500, 1000]:
        s = {500: 22, 1000: 33}[N]
        rs = [r for r in runs if r['N'] == N and r['iseed'] == s and (r['exp'] == 'E9' or (r['exp'] == 'E8' and r['alg'] == 'CA-MOACS'))]
        g = greedy[(N, s)]
        nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g.values()])
        groups = {}
        for r in rs:
            groups.setdefault((r['alg'], r['budget']), []).append(r)
        ca = [hv3d(nrm(act_nd(r)), REF) for r in groups[('CA-MOACS', 1500)]]
        for (a, b), rr in sorted(groups.items(), key=lambda x: (x[0][0] != 'CA-MOACS', x[0])):
            hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]
            row = dict(n=len(rr), evals=b, rt=float(np.mean([r['runtime'] for r in rr])), hv=float(np.mean(hv)), hv_sd=sd(hv),
                       p=None if a == 'CA-MOACS' else float(mannwhitneyu(ca, hv).pvalue), A12=None if a == 'CA-MOACS' else a12(ca, hv))
            out['E9'][f'{N}|{a}|{b}'] = row
            L.append(f"E9 N={N} {a:13s} evals {b:6d} rt {row['rt']:.1f}s HV {row['hv']:.3f}±{row['hv_sd']:.3f} p={row['p']} A12={row['A12']}")
    # ---------------- E10: 4x budget on 200 tasks (forecast objective, as Table 11)
    milp = json.load(open(f'{R}/milp.json'))
    for b in [1500, 6000]:
        rr = [r for r in runs if r['exp'] == 'E10' and r['budget'] == b]
        mins = [np.asarray(r['F_fc'])[:, 0].min() for r in rr]
        con = []
        for r in rr:
            F = np.asarray(r['F_fc']); ok = F[:, 2] <= 1.0 + 1e-9; con.append(F[ok, 0].min())
        out['E10'][b] = dict(n=len(rr), min=float(np.mean(mins)), min_sd=sd(mins), con1h=float(np.mean(con)), con1h_sd=sd(con),
                             gap_min=100 * (np.mean(mins) / milp['200|None']['obj'] - 1), gap_con=100 * (np.mean(con) / milp['200|1.0']['obj'] - 1),
                             rt=float(np.mean([r['runtime'] for r in rr])))
        L.append(f"E10 budget {b}: min carbon {np.mean(mins):.3f}±{sd(mins):.3f} (gap {out['E10'][b]['gap_min']:.1f}%), <=1h {np.mean(con):.3f}±{sd(con):.3f} (gap {out['E10'][b]['gap_con']:.1f}%), n={len(rr)}")
    json.dump(out, open(f'{R}/extra_summary.json', 'w'), indent=1, default=float)
    txt = '\n'.join(L); open(f'{R}/extra_summary.txt', 'w').write(txt); print(txt)
