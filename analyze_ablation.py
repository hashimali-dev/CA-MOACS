"""Analysis of the pheromone ablation (E11 and the noPher runs on the 18 E8 instances).
Writes results/ablation_summary.json and results/ablation_summary.txt."""
import json, pickle
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from camoacs.metrics import hv3d, igd, Normaliser
from audit_lib import act_nd, front, pick, a12, sd, REF

R = 'results'
main = pickle.load(open(f'{R}/raw.pkl', 'rb'))
E1 = [r for r in main if r['kw'].get('exp') == 'E1']
ab = pickle.load(open(f'{R}/raw_E11.pkl', 'rb'))
out, L = {'main': {}, 'E8': {}}, []

# ---------------- main instances: same normalisation set as Table 5 plus the new runs
for N, s in [(200, 11), (500, 22), (1000, 33)]:
    rs = [r for r in E1 if r['N'] == N]
    new = [r for r in ab if r['exp'] == 'E11' and r['N'] == N]
    n_old = Normaliser([act_nd(r) for r in rs])
    nrm = Normaliser([act_nd(r) for r in rs] + [act_nd(r) for r in new])
    same = bool(np.allclose(n_old.lo, nrm.lo) and np.allclose(n_old.hi, nrm.hi))
    fc = [r for r in rs if r['alg'] == 'FCFS-Nearest'][0]['F_act'][0]
    d = {}
    for a, rr in [('CA-MOACS', [r for r in rs if r['alg'] == 'CA-MOACS']), ('CA-MOACS-noLS', [r for r in rs if r['alg'] == 'CA-MOACS-noLS']),
                  ('CA-MOACS-noPher', new)]:
        hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]; ig = [igd(nrm(act_nd(r)), nrm.ref_front) for r in rr]
        kn = np.mean([pick(*front(r), 'knee') for r in rr], 0); mc = np.mean([pick(*front(r), 'min') for r in rr], 0)
        b1 = np.mean([pick(*front(r), 'budget', 1.0)[0] for r in rr])
        d[a] = dict(n=len(rr), hv=hv, igd=ig, knee=kn.tolist(), mincarb=mc.tolist(), b1=float(b1),
                    rt=float(np.mean([r['runtime'] for r in rr])))
    for a in ['CA-MOACS-noLS', 'CA-MOACS-noPher']:
        for m in ['hv', 'igd']:
            x, y = d['CA-MOACS'][m], d[a][m]
            d[a][f'p_{m}'] = float(mannwhitneyu(x, y).pvalue)
            d[a][f'A12_{m}'] = a12(x, y) if m == 'hv' else a12(y, x)
    out['main'][N] = dict(d, normaliser_unchanged=same, fcfs=fc)
    L.append(f"\nMain N={N} (normaliser unchanged by new runs: {same}); FCFS {fc[0]:.1f} kg")
    for a, v in d.items():
        extra = '' if a == 'CA-MOACS' else f"  p_hv={v['p_hv']:.1e} A12={v['A12_hv']:.3f}  p_igd={v['p_igd']:.1e} A12={v['A12_igd']:.3f}"
        L.append(f"  {a:16s} n={v['n']} HV {np.mean(v['hv']):.3f}±{sd(v['hv']):.3f} IGD {np.mean(v['igd']):.3f}±{sd(v['igd']):.3f} "
                 f"knee {v['knee'][0]:.1f} kg ({-100*(1-v['knee'][0]/fc[0]):+.1f}%) @ {v['knee'][2]:.2f} h  min {v['mincarb'][0]:.1f} kg "
                 f"({-100*(1-v['mincarb'][0]/fc[0]):+.1f}%) @ {v['mincarb'][2]:.2f} h  <=1h {v['b1']:.1f} kg  rt {v['rt']:.1f}s{extra}")

# ---------------- 18 instances: per-instance normalisation over all E8 runs, the heuristics and the noPher runs
e8 = pickle.load(open(f'{R}/raw_E8_E9_E10.pkl', 'rb'))
greedy = {(r['N'], r['iseed']): r['greedy'] for r in e8 if 'greedy' in r}
runs = [r for r in e8 if 'greedy' not in r and r['exp'] == 'E8'] + [r for r in ab if r['exp'] == 'E8']
ALGS = ['CA-MOACS', 'CA-MOACS-noPher', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']
inst_hv = {a: [] for a in ALGS}; changed = 0
for (N, s) in sorted(greedy):
    rs = [r for r in runs if r['N'] == N and r['iseed'] == s]; g = greedy[(N, s)]
    gpts = [np.array([v['F_act']]) for v in g.values()]
    old = Normaliser([act_nd(r) for r in rs if r['alg'] != 'CA-MOACS-noPher'] + gpts)
    nrm = Normaliser([act_nd(r) for r in rs] + gpts)
    changed += int(not (np.allclose(old.lo, nrm.lo) and np.allclose(old.hi, nrm.hi)))
    d = {}
    for a in ALGS:
        rr = [r for r in rs if r['alg'] == a]
        hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]
        kn = np.mean([pick(*front(r), 'knee') for r in rr], 0); mc = np.mean([pick(*front(r), 'min') for r in rr], 0)
        fc = g['FCFS-Nearest']['F_act']
        d[a] = dict(n=len(rr), hv=float(np.mean(hv)), hv_all=hv, red_knee=100 * (1 - kn[0] / fc[0]), knee_delay=float(kn[2]),
                    red_min=100 * (1 - mc[0] / fc[0]), min_delay=float(mc[2]), rt=float(np.mean([r['runtime'] for r in rr])))
        inst_hv[a].append(d[a]['hv'])
    d['A12_vs_noPher'] = a12(d['CA-MOACS']['hv_all'], d['CA-MOACS-noPher']['hv_all'])
    out['E8'][f'{N}|{s}'] = d
x = np.array(inst_hv['CA-MOACS']); y = np.array(inst_hv['CA-MOACS-noPher'])
w = wilcoxon(x, y)
out['E8_level'] = dict(wins=int((x > y).sum()), n=len(x), p=float(w.pvalue), mean_ratio=float(np.mean(x / y)),
                       normalisers_changed=changed, A12_min=min(v['A12_vs_noPher'] for v in out['E8'].values()),
                       A12_all_one=int(sum(v['A12_vs_noPher'] == 1.0 for v in out['E8'].values())))
L.append(f"\nE8 (18 instances; normalisers changed by adding noPher: {changed}/18): CA-MOACS beats noPher on {int((x > y).sum())}/18, "
         f"signed-rank p={w.pvalue:.2e}, mean HV ratio {np.mean(x / y):.3f}, per-instance A12 min {out['E8_level']['A12_min']:.2f}, A12=1 on {out['E8_level']['A12_all_one']}/18")
for N in [200, 500, 1000]:
    ks = [k for k in out['E8'] if k.startswith(f'{N}|')]
    for a in ALGS:
        L.append(f"  N={N} {a:16s} HV {np.mean([out['E8'][k][a]['hv'] for k in ks]):.3f} (range {min(out['E8'][k][a]['hv'] for k in ks):.3f}-"
                 f"{max(out['E8'][k][a]['hv'] for k in ks):.3f}) knee -{np.mean([out['E8'][k][a]['red_knee'] for k in ks]):.1f}% @ "
                 f"{np.mean([out['E8'][k][a]['knee_delay'] for k in ks]):.2f} h  min -{np.mean([out['E8'][k][a]['red_min'] for k in ks]):.1f}% @ "
                 f"{np.mean([out['E8'][k][a]['min_delay'] for k in ks]):.2f} h  rt {np.mean([out['E8'][k][a]['rt'] for k in ks]):.1f}s")
json.dump(out, open(f'{R}/ablation_summary.json', 'w'), indent=1, default=float)
txt = '\n'.join(L); open(f'{R}/ablation_summary.txt', 'w').write(txt); print(txt)
