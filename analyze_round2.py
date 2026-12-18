"""Analysis of the round-2 experiments (E12 MOACO baselines, E13 two-day arrivals, E14 equal-time pheromone-free).

python analyze_round2.py --tune   -> results/tuning_moaco.json, tuning_moaco.txt
python analyze_round2.py          -> results/round2_summary.json, round2_summary.txt
"""
import json, pickle, sys
from collections import defaultdict
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from camoacs.metrics import hv3d, igd, Normaliser
from audit_lib import act_nd, front, pick, a12, holm, sd, REF

R = 'results'


def tune():
    rs = pickle.load(open(f'{R}/raw_E12T.pkl', 'rb'))
    try:
        rs += pickle.load(open(f'{R}/raw_E12T_b1.pkl', 'rb'))
    except FileNotFoundError:
        pass
    nrm = Normaliser([act_nd(r) for r in rs])
    g = defaultdict(list)
    for r in rs:
        g[(r['alg'], tuple(sorted(r['p'].items())))].append(hv3d(nrm(act_nd(r)), REF))
    best, L = {}, []
    for alg in ['MACS+CALS', 'P-ACO+CALS']:
        items = sorted(((np.mean(v), k) for (a, k), v in g.items() if a == alg), reverse=True)
        best[alg] = dict(items[0][1])
        L.append(f'{alg}: best {dict(items[0][1])} HV {items[0][0]:.3f}; worst {dict(items[-1][1])} HV {items[-1][0]:.3f}')
        for m, k in items:
            L.append(f'   {dict(k)}  {m:.3f}')
    json.dump(best, open(f'{R}/tuning_moaco.json', 'w'), indent=1)
    open(f'{R}/tuning_moaco.txt', 'w').write('\n'.join(L)); print('\n'.join(L[:2]), '\n', '\n'.join(l for l in L if 'best' in l))


def tune2():
    """After the MACS fix: MACS+CALS from the new grid only; P-ACO+CALS from both grids."""
    old = json.load(open(f'{R}/tuning_moaco.json'))
    t1 = pickle.load(open(f'{R}/raw_E12T.pkl', 'rb')) + pickle.load(open(f'{R}/raw_E12T_b1.pkl', 'rb'))
    t2 = pickle.load(open(f'{R}/raw_E12T2.pkl', 'rb'))
    best, L = {}, []
    for alg, rs in [('MACS+CALS', [r for r in t2 if r['alg'] == 'MACS+CALS']),
                    ('P-ACO+CALS', [r for r in t1 + t2 if r['alg'] == 'P-ACO+CALS'])]:
        nrm = Normaliser([act_nd(r) for r in rs]); g = defaultdict(list)
        for r in rs:
            g[tuple(sorted(r['p'].items()))].append(hv3d(nrm(act_nd(r)), REF))
        items = sorted(((np.mean(v), k) for k, v in g.items()), reverse=True)
        best[alg] = dict(items[0][1])
        L.append(f'{alg}: {len(items)} settings; best {dict(items[0][1])} HV {items[0][0]:.3f}; 2nd {dict(items[1][1])} {items[1][0]:.3f}; worst {dict(items[-1][1])} HV {items[-1][0]:.3f}')
        L += [f'   {dict(k)}  {m:.3f}' for m, k in items]
    redo = ['MACS', 'MACS+CALS'] + (['P-ACO', 'P-ACO+CALS'] if best['P-ACO+CALS'] != old['P-ACO+CALS'] else [])
    json.dump(old, open(f'{R}/tuning_moaco_v1_buggyMACS.json', 'w'), indent=1)
    json.dump(best, open(f'{R}/tuning_moaco.json', 'w'), indent=1); json.dump(redo, open(f'{R}/redo_algs.json', 'w'))
    open(f'{R}/tuning_moaco.txt', 'w').write('\n'.join(L)); print('\n'.join(l for l in L if not l.startswith('   ')), '\nredo', redo)


def sel(rr, fc):
    kn = np.mean([pick(*front(r), 'knee') for r in rr], 0); mc = np.mean([pick(*front(r), 'min') for r in rr], 0)
    b1 = [pick(*front(r), 'budget', 1.0) for r in rr]; b1 = np.mean([b[0] for b in b1 if b is not None]) if any(b is not None for b in b1) else np.nan
    return dict(knee=kn.tolist(), mincarb=mc.tolist(), b1=float(b1), knee_red=float(100 * (1 - kn[0] / fc[0])),
                min_red=float(100 * (1 - mc[0] / fc[0])))


def main():
    out, L = {}, []
    main = pickle.load(open(f'{R}/raw.pkl', 'rb')); E1 = [r for r in main if r['kw'].get('exp') == 'E1']
    new = pickle.load(open(f'{R}/raw_E12_E13.pkl', 'rb'))
    runs = [r for r in new if 'greedy' not in r]; greedy = {(r['exp'], r['N'], r['iseed']): r['greedy'] for r in new if 'greedy' in r}

    # ------------------------------------------------ E12 main instances: Table 5 set + MOACOs, one normaliser per instance
    L.append('E12 main instances (normaliser = all E1 runs and heuristics + MOACO runs)')
    out['E12M'] = {}
    fam = ['P-ACO', 'P-ACO+CALS', 'CA-MOACS-MP']
    allp = []
    for N, s in [(200, 11), (500, 22), (1000, 33)]:
        rs = [r for r in E1 if r['N'] == N]; nw = [r for r in runs if r['exp'] == 'E12M' and r['N'] == N]
        nrm = Normaliser([act_nd(r) for r in rs] + [act_nd(r) for r in nw])
        fc = [r for r in rs if r['alg'] == 'FCFS-Nearest'][0]['F_act'][0]
        d = {}
        for a in ['CA-MOACS', 'CA-MOACS-noLS', 'NSGA-II', 'MOEA/D', 'WS-ACS'] + fam:
            rr = [r for r in rs if r['alg'] == a] or [r for r in nw if r['alg'] == a]
            hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]; ig = [igd(nrm(act_nd(r)), nrm.ref_front) for r in rr]
            d[a] = dict(n=len(rr), hv=hv, igd=ig, rt=float(np.mean([r['runtime'] for r in rr])), **sel(rr, fc))
        for a, ref in [('P-ACO', 'CA-MOACS-noLS'), ('P-ACO+CALS', 'CA-MOACS'), ('CA-MOACS-MP', 'CA-MOACS')]:
            for m in ['hv', 'igd']:
                x, y = d[ref][m], d[a][m]
                d[a][f'p_{m}'] = float(mannwhitneyu(x, y).pvalue); allp.append((N, a, m))
                d[a][f'A12_{m}'] = a12(x, y) if m == 'hv' else a12(y, x)
            d[a]['ref'] = ref
        out['E12M'][N] = dict(d, fcfs=fc)
    ps = [out['E12M'][N][a][f'p_{m}'] for N, a, m in allp]; hp = holm(ps)
    for (N, a, m), h in zip(allp, hp):
        out['E12M'][N][a][f'holm_{m}'] = float(h)
    for N in out['E12M']:
        d = out['E12M'][N]; fc = d['fcfs']
        L.append(f'\nN={N}  FCFS {fc[0]:.1f} kg')
        for a in ['CA-MOACS', 'CA-MOACS-noLS', 'WS-ACS', 'NSGA-II', 'MOEA/D'] + fam:
            v = d[a]
            ex = '' if 'p_hv' not in v else (f"  vs {v['ref']}: hv p={v['p_hv']:.1e} holm={v['holm_hv']:.1e} A12={v['A12_hv']:.3f}"
                                            f"  igd p={v['p_igd']:.1e} holm={v['holm_igd']:.1e} A12={v['A12_igd']:.3f}")
            L.append(f"  {a:14s} n={v['n']:2d} HV {np.mean(v['hv']):.3f}±{sd(v['hv']):.3f} IGD {np.mean(v['igd']):.3f}±{sd(v['igd']):.3f} "
                     f"knee {v['knee_red']:.1f}% @{v['knee'][2]:.2f}h min {v['min_red']:.1f}% @{v['mincarb'][2]:.2f}h <=1h {v['b1']:.1f}kg rt {v['rt']:.1f}s{ex}")

    # ------------------------------------------------ E12 18 instances
    e8 = pickle.load(open(f'{R}/raw_E8_E9_E10.pkl', 'rb')); ab = pickle.load(open(f'{R}/raw_E11.pkl', 'rb'))
    g8 = {(r['N'], r['iseed']): r['greedy'] for r in e8 if 'greedy' in r}
    old = [r for r in e8 if 'greedy' not in r and r['exp'] == 'E8'] + [r for r in ab if r['exp'] == 'E8']
    x12 = [r for r in runs if r['exp'] == 'E12X']
    ALGS = ['CA-MOACS', 'CA-MOACS-noLS', 'CA-MOACS-noPher', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D'] + fam
    ih = {a: [] for a in ALGS}; iA = {a: [] for a in fam}; L.append('\nE12 18 instances (5 runs; per-instance normaliser over all runs and heuristics)')
    knee = {a: [] for a in ALGS}
    for (N, s) in sorted(g8):
        rs = [r for r in old + x12 if r['N'] == N and r['iseed'] == s]
        nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g8[(N, s)].values()])
        fc = g8[(N, s)]['FCFS-Nearest']['F_act']
        hv = {a: [hv3d(nrm(act_nd(r)), REF) for r in rs if r['alg'] == a] for a in ALGS}
        for a in ALGS:
            ih[a].append(float(np.mean(hv[a])))
            knee[a].append(100 * (1 - np.mean([pick(*front(r), 'knee')[0] for r in rs if r['alg'] == a]) / fc[0]))
        for a in fam:
            iA[a].append(a12(hv['CA-MOACS-noLS' if a == 'P-ACO' else 'CA-MOACS'], hv[a]))
    out['E12X'] = dict(inst_hv=ih, A12=iA, knee=knee)
    sp, lines = [], []
    for a in fam + ['CA-MOACS-noLS', 'CA-MOACS-noPher', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']:
        ref = 'CA-MOACS-noLS' if a == 'P-ACO' else 'CA-MOACS'
        if a == ref:
            continue
        x, y = np.array(ih[ref]), np.array(ih[a])
        p = float(wilcoxon(x, y).pvalue); sp.append(p)
        lines.append((a, ref, int((x > y).sum()), float(np.mean(x / y)), p))
    hs = holm(sp)
    for (a, ref, w, ratio, p), h in zip(lines, hs):
        out['E12X'][f'{a}_vs_{ref}'] = dict(wins=w, ratio=ratio, p=p, holm=float(h))
        extra = f"  per-instance A12 min {min(iA[a]):.2f}, A12=1 on {sum(v == 1 for v in iA[a])}/18" if a in iA else ''
        L.append(f'  {ref} vs {a}: {ref} higher mean HV on {w}/18, mean ratio {ratio:.3f}, signed-rank p={p:.2e}, Holm {h:.2e}{extra}')
    for a in ALGS:
        L.append(f'  {a:15s} mean HV over instances {np.mean(ih[a]):.3f}; knee saving {np.mean(knee[a]):.1f}%')

    # ------------------------------------------------ E13 two-day arrivals
    L.append('\nE13 two-day arrivals (2N tasks, day-1 capacities; 10 runs). Savings vs FCFS-Nearest: day-1 cohort / all tasks')
    out['E13'] = {}
    for N, s in [(200, 11), (500, 22), (1000, 33)]:
        if ('E13', N, s) not in greedy or not [r for r in runs if r['exp'] == 'E13' and r['N'] == N]:
            continue
        g = greedy[('E13', N, s)]; fcc = g['FCFS-Nearest']['cohort']
        d = {'FCFS': fcc}
        L.append(f'N={N}+{N}: FCFS day-1 {fcc[0]:.1f} kg @{fcc[1]:.2f}h, all {fcc[2]:.1f} kg @{fcc[3]:.2f}h')
        for h in ['Greedy-Carbon-ST', 'Greedy-Carbon-S']:
            c = g[h]['cohort']
            L.append(f'  {h:16s} day-1 {100*(1-c[0]/fcc[0]):.1f}% @{c[1]:.2f}h  all {100*(1-c[2]/fcc[2]):.1f}% @{c[3]:.2f}h')
            d[h] = c
        rs = [r for r in runs if r['exp'] == 'E13' and r['N'] == N]
        nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g.values()])
        for a in ['CA-MOACS', 'WS-ACS', 'NSGA-II', 'MOEA/D']:
            rr = [r for r in rs if r['alg'] == a]
            hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]
            res = {}
            for rule in ['knee', 'min']:
                cs = []
                for r in rr:
                    Ff = np.asarray(r['F_fc']); Ca = np.asarray(r['cohort'])
                    from camoacs.algorithms import nondominated_mask
                    m = nondominated_mask(Ff); Ff, Ca = Ff[m], Ca[m]
                    if rule == 'knee':
                        lo, hi = Ff.min(0), Ff.max(0); i = int(np.argmin(np.sqrt((((Ff - lo) / np.maximum(hi - lo, 1e-12)) ** 2).sum(1))))
                    else:
                        i = int(np.argmin(Ff[:, 0]))
                    cs.append(Ca[i])
                c = np.mean(cs, 0); res[rule] = c.tolist()
                L.append(f'  {a:9s} {rule:4s} day-1 {100*(1-c[0]/fcc[0]):.1f}% @{c[1]:.2f}h  all {100*(1-c[2]/fcc[2]):.1f}% @{c[3]:.2f}h')
            d[a] = dict(hv=hv, sel=res, rt=float(np.mean([r['runtime'] for r in rr])))
            L.append(f'  {a:9s} HV {np.mean(hv):.3f}±{sd(hv):.3f} rt {d[a]["rt"]:.1f}s' +
                     ('' if a == 'CA-MOACS' else f'  p={mannwhitneyu(d["CA-MOACS"]["hv"], hv).pvalue:.1e} A12={a12(d["CA-MOACS"]["hv"], hv):.2f}'))
        out['E13'][N] = d

    # ------------------------------------------------ E14 equal wall-clock time
    try:
        e14 = pickle.load(open(f'{R}/raw_E14.pkl', 'rb'))
    except FileNotFoundError:
        e14 = []
    if e14:
        L.append('\nE14 equal wall-clock time (CA-MOACS timed first; others stopped at the same time)')
        ih14 = defaultdict(list); ev = defaultdict(list); eq = {}
        for (N, s) in sorted({(r['N'], r['iseed']) for r in e14}):
            rs = [r for r in e14 if r['N'] == N and r['iseed'] == s]
            nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g8[(N, s)].values()])
            for a in sorted({r['alg'] for r in rs}):
                rr = [r for r in rs if r['alg'] == a]
                hv = [hv3d(nrm(act_nd(r)), REF) for r in rr]
                ih14[a].append(float(np.mean(hv))); ev[a] += [r['evals'] for r in rr]
                if a == 'P-ACO+CALS':
                    ca = [hv3d(nrm(act_nd(r)), REF) for r in rs if r['alg'] == 'CA-MOACS']
                    eq[(N, a)] = dict(hv=float(np.mean(hv)), ca=float(np.mean(ca)), A12=a12(ca, hv), p=float(mannwhitneyu(ca, hv).pvalue),
                                      evals=float(np.mean([r['evals'] for r in rr])))
                    L.append(f'  N={N} {a}: HV {np.mean(hv):.3f} vs CA-MOACS {np.mean(ca):.3f}, A12={a12(ca, hv):.2f}, p={mannwhitneyu(ca, hv).pvalue:.3f}, evals {np.mean([r["evals"] for r in rr]):.0f}')
        x, y = np.array(ih14['CA-MOACS']), np.array(ih14['CA-MOACS-free'])
        p = float(wilcoxon(x, y).pvalue)
        out['E14'] = dict(inst_hv=dict(ih14), evals={a: float(np.mean(v)) for a, v in ev.items()}, p_free=p,
                          wins=int((x > y).sum()), ratio=float(np.mean(y / x)), eq={f'{k[0]}_{k[1]}': v for k, v in eq.items()})
        L.append(f'  CA-MOACS-free vs CA-MOACS on {len(x)} instances: CA-MOACS higher on {(x > y).sum()}, free reaches {np.mean(y / x) * 100:.1f}% of HV, '
                 f'signed-rank p={p:.2e}; mean evals free {np.mean(ev["CA-MOACS-free"]):.0f} vs 1500')
    # ------------------------------------------------ E14b equal time for MOACO+CALS (after the MACS fix)
    try:
        e14b = pickle.load(open(f'{R}/raw_E14b.pkl', 'rb'))
    except FileNotFoundError:
        e14b = []
    if e14b:
        L.append('\nE14b equal wall-clock time, MOACO+CALS vs CA-MOACS (per-instance normaliser over these runs and heuristics)')
        ihb = defaultdict(list); evb = defaultdict(list); eqb = {}
        for (N, s) in sorted({(r['N'], r['iseed']) for r in e14b}):
            rs = [r for r in e14b if r['N'] == N and r['iseed'] == s]
            nrm = Normaliser([act_nd(r) for r in rs] + [np.array([v['F_act']]) for v in g8[(N, s)].values()])
            hv = {a: [hv3d(nrm(act_nd(r)), REF) for r in rs if r['alg'] == a] for a in sorted({r['alg'] for r in rs})}
            for a_, v in hv.items():
                ihb[a_].append(float(np.mean(v))) if a_ != 'P-ACO+CALS' else None
                evb[a_] += [r['evals'] for r in rs if r['alg'] == a_]
            if 'P-ACO+CALS' in hv:
                for a_ in ['MACS+CALS', 'P-ACO+CALS']:
                    eqb[f'{N}_{a_}'] = dict(hv=float(np.mean(hv[a_])), ca=float(np.mean(hv['CA-MOACS'])), A12=a12(hv['CA-MOACS'], hv[a_]),
                                           p=float(mannwhitneyu(hv['CA-MOACS'], hv[a_]).pvalue),
                                           evals=float(np.mean([r['evals'] for r in rs if r['alg'] == a_])))
                    L.append(f"  main N={N} {a_}: HV {eqb[f'{N}_{a_}']['hv']:.3f} vs CA-MOACS {eqb[f'{N}_{a_}']['ca']:.3f}, A12={eqb[f'{N}_{a_}']['A12']:.2f}, p={eqb[f'{N}_{a_}']['p']:.3f}, evals {eqb[f'{N}_{a_}']['evals']:.0f}")
        x, y = np.array(ihb['CA-MOACS']), np.array(ihb['MACS+CALS'])
        p = float(wilcoxon(x, y).pvalue)
        out['E14b'] = dict(inst_hv=dict(ihb), evals={k: float(np.mean(v)) for k, v in evb.items()}, eq=eqb, p_macs=p,
                           wins=int((x > y).sum()), ratio=float(np.mean(x / y)), n=len(x))
        L.append(f'  18 instances: CA-MOACS higher mean HV than MACS+CALS on {(x > y).sum()}/{len(x)}, mean ratio {np.mean(x / y):.3f}, '
                 f'signed-rank p={p:.2e}; MACS+CALS evals {np.mean(evb["MACS+CALS"]):.0f}')

    # ------------------------------------------------ E13 control: same day-1 jobs and horizon, no day-2 cohort
    cr = [r for r in runs if r['exp'] == 'E13C']
    if cr:
        L.append('\nE13C control (day-1 jobs only, same sample and 72-h horizon as E13; 10 runs)')
        out['E13C'] = {}
        for N, s in [(200, 11), (500, 22), (1000, 33)]:
            g = greedy[('E13C', N, s)]; fcc = g['FCFS-Nearest']['cohort']; gst = g['Greedy-Carbon-ST']['cohort']
            rr = [r for r in cr if r['N'] == N]; res = {}
            for rule in ['knee', 'min']:
                cs = []
                for r in rr:
                    from camoacs.algorithms import nondominated_mask
                    Ff = np.asarray(r['F_fc']); Ca = np.asarray(r['cohort']); m = nondominated_mask(Ff); Ff, Ca = Ff[m], Ca[m]
                    lo, hi = Ff.min(0), Ff.max(0)
                    i = int(np.argmin(np.sqrt((((Ff - lo) / np.maximum(hi - lo, 1e-12)) ** 2).sum(1)))) if rule == 'knee' else int(np.argmin(Ff[:, 0]))
                    cs.append(Ca[i])
                c = np.mean(cs, 0); res[rule] = [float(100 * (1 - c[0] / fcc[0])), float(c[1])]
            out['E13C'][N] = dict(fcfs=fcc, gst=[float(100 * (1 - gst[0] / fcc[0])), gst[1]], **res)
            L.append(f"  N={N}: FCFS {fcc[0]:.1f} kg; CA-MOACS knee {res['knee'][0]:.1f}% @{res['knee'][1]:.2f}h, min {res['min'][0]:.1f}% @{res['min'][1]:.2f}h; GST {100*(1-gst[0]/fcc[0]):.1f}% @{gst[1]:.2f}h")
    json.dump(out, open(f'{R}/round2_summary.json', 'w'), indent=1, default=float)
    open(f'{R}/round2_summary.txt', 'w').write('\n'.join(L)); print('\n'.join(L))


if __name__ == '__main__':
    tune2() if '--tune2' in sys.argv else (tune() if '--tune' in sys.argv else main())
