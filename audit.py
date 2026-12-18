"""Revision audit: recomputes every number of Tables 5-11 from the raw results with ONE documented
selection rule, and writes results/revised_summary.json and results/revised_tables.md.

Selection rule (decision-maker view): an operator sees only its own front and only forecast carbon.
  * knee        : the member closest to the ideal point after min-max normalisation of THAT front's
                  forecast objectives (per-front normalisation);
  * min-carbon  : the member with the lowest forecast carbon;
  * delay budget: the member with the lowest forecast carbon among members whose mean delay
                  (deterministic, identical in forecast and actual) is within the budget.
The selected schedule is then reported with its ACTUAL carbon. Indicators (HV, IGD, SP) are computed
on actual objectives, normalised per instance over all runs of all algorithms shown.
Statistics: two-sided Mann-Whitney U (Wilcoxon rank-sum; scipy 'auto' method: exact without ties
for n <= 8, otherwise normal approximation), Holm-Bonferroni over each family of tests, Vargha-Delaney A12.
Standard deviations use ddof=1.
"""
import json, os, pickle
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from camoacs.metrics import hv3d, igd, spacing, Normaliser
from camoacs.algorithms import nondominated_mask

R = 'results'
REF = np.array([1.1, 1.1, 1.1])
SIZES = [200, 500, 1000]
BUDGETS = ['fcfs', 0.25, 0.5, 1.0, 2.0]
MO = ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'WS-ACS', 'CA-MOACS-MP', 'CA-MOACS-noLS', 'CA-MOACS-S']
OUT = {}


def front(r):
    """Forecast front (archive returned by the algorithm) and the matching actual objectives."""
    Ff = np.asarray(r['F_fc'], float); Fa = np.asarray(r['F_act'], float)
    m = nondominated_mask(Ff)
    return Ff[m], Fa[m]


def act_nd(r):
    Fa = np.asarray(r['F_act'], float)
    return Fa[nondominated_mask(Fa)]


def pick(Ff, Fa, rule, budget=None):
    if rule == 'knee':
        lo, hi = Ff.min(0), Ff.max(0); Fn = (Ff - lo) / np.maximum(hi - lo, 1e-12)
        i = int(np.argmin(np.sqrt((Fn ** 2).sum(1))))
    elif rule == 'min':
        i = int(np.argmin(Ff[:, 0]))
    else:
        ok = np.flatnonzero(Ff[:, 2] <= budget + 1e-9)
        if not ok.size:
            return None
        i = ok[np.argmin(Ff[ok, 0])]
    return Fa[i]


def a12(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (a.size * b.size))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def mean_pt(P):
    P = [p for p in P if p is not None]
    return (np.mean(P, 0).tolist(), len(P)) if P else (None, 0)


main = pickle.load(open(f'{R}/raw.pkl', 'rb'))

# ------------------------------------------------------------------ E1: Tables 5, 6, 7
E1 = [r for r in main if r['kw'].get('exp') == 'E1']
T5, T6, T7, tests = {}, {}, {}, []
for N in SIZES:
    rs = [r for r in E1 if r['N'] == N]
    norm = Normaliser([act_nd(r) for r in rs])   # all runs of all algorithms and heuristics (as in Sec. 5.5)
    g = {a: [r for r in rs if r['alg'] == a][0]['F_act'][0] for a in ['FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST']}
    fcfs_delay = g['FCFS-Nearest'][2]
    t5, t6, t7 = {}, {}, {}
    for alg in MO:
        rr = [r for r in rs if r['alg'] == alg]
        hv, ig, sp, sz, rt, kn, mc, b0, b1 = [], [], [], [], [], [], [], [], []
        for r in rr:
            Fa = act_nd(r); Fn = norm(Fa)
            hv.append(hv3d(Fn, REF)); ig.append(igd(Fn, norm.ref_front)); sp.append(spacing(Fn))
            sz.append(len(Fa)); rt.append(r['runtime'])
            Ff, Fam = front(r)
            kn.append(pick(Ff, Fam, 'knee')); mc.append(pick(Ff, Fam, 'min'))
            b0.append({b: pick(Ff, Fam, 'budget', fcfs_delay if b == 'fcfs' else b) for b in BUDGETS})
        t5[alg] = dict(n=len(rr), hv=hv, igd=ig, sp=sp, size=sz, rt=rt)
        t6[alg] = dict(knee=mean_pt(kn)[0], mincarb=mean_pt(mc)[0], mincarb_sd=sd([p[0] for p in mc]))
        t7[alg] = {str(b): mean_pt([d[b] for d in b0]) for b in BUDGETS}
    for alg in MO[1:]:
        for m in ['hv', 'igd']:
            a, b = t5['CA-MOACS'][m], t5[alg][m]
            p = mannwhitneyu(a, b, alternative='two-sided').pvalue
            eff = a12(a, b) if m == 'hv' else a12(b, a)   # probability that CA-MOACS is better
            tests.append(dict(N=N, alg=alg, metric=m, p=float(p), A12=eff,
                              better=bool(np.median(a) > np.median(b)) if m == 'hv' else bool(np.median(a) < np.median(b))))
    T5[N] = t5; T6[N] = dict(t6, **{k: v.tolist() if hasattr(v, 'tolist') else v for k, v in g.items()}); T7[N] = dict(t7, fcfs_delay=fcfs_delay)
adj = holm([t['p'] for t in tests])
for t, q in zip(tests, adj):
    t['p_holm'] = float(q)
OUT.update(T5=T5, T6=T6, T7=T7, tests_E1=tests)

# ------------------------------------------------------------------ E2/E3: robustness (Fig. 5)
def robustness(name, key):
    rows = {}
    for r in [r for r in main if r['kw'].get('exp') == name]:
        rows.setdefault(r['kw'][key], {}).setdefault(r['alg'], []).append(r)
    s = {}
    for v, d in sorted(rows.items()):
        fc = d['FCFS-Nearest'][0]['F_act'][0]; gst = d['Greedy-Carbon-ST'][0]['F_act'][0]
        kn, mc, gap = [], [], []
        for r in d['CA-MOACS']:
            Ff, Fa = front(r)
            kn.append(pick(Ff, Fa, 'knee')); mc.append(pick(Ff, Fa, 'min'))
            gap.append(float(np.mean(np.abs(Fa[:, 0] - Ff[:, 0]) / Fa[:, 0])))
        kn = np.mean(kn, 0); mc = np.mean(mc, 0)
        s[str(v)] = dict(fcfs=fc, gst=gst, knee=kn.tolist(), mincarb=mc.tolist(), fc_gap=float(np.mean(gap)),
                         red_knee=100 * (1 - kn[0] / fc[0]), red_min=100 * (1 - mc[0] / fc[0]), red_gst=100 * (1 - gst[0] / fc[0]))
    return s

OUT['E2'] = robustness('E2', 'fc_err'); OUT['E3'] = robustness('E3', 'load')

# ------------------------------------------------------------------ E4 (original grid, test instance) kept for reference
e4 = pickle.load(open(f'{R}/raw_E4.pkl', 'rb')); G = {}
for r in e4:
    G.setdefault((r['kw']['q0'], r['kw']['beta']), []).append(act_nd(r))
n4 = Normaliser([f for v in G.values() for f in v])
OUT['E4'] = {f'{q}|{b}': [float(np.mean([hv3d(n4(f), REF) for f in v])), sd([hv3d(n4(f), REF) for f in v])] for (q, b), v in G.items()}

# ------------------------------------------------------------------ E5: 6x budget (original)
e5 = pickle.load(open(f'{R}/raw_E5.pkl', 'rb')); E5 = {}
for N in [500, 1000]:
    rs = [r for r in E1 if r['N'] == N and r['alg'] in ('CA-MOACS', 'NSGA-II', 'MOEA/D')] + [r for r in e5 if r['N'] == N]
    rs += [r for r in E1 if r['N'] == N and r['kind'] == 'greedy']
    nrm = Normaliser([act_nd(r) for r in rs]); hv = {}
    for a in ['CA-MOACS', 'NSGA-II', 'NSGA-II-6x', 'MOEA/D', 'MOEA/D-6x']:
        rr = [r for r in rs if r['alg'] == a]; hv[a] = [hv3d(nrm(act_nd(r)), REF) for r in rr]
        E5.setdefault(N, {})[a] = dict(n=len(rr), hv=float(np.mean(hv[a])), hv_sd=sd(hv[a]), rt=float(np.mean([r['runtime'] for r in rr])),
                                       p=None if a == 'CA-MOACS' else float(mannwhitneyu(hv['CA-MOACS'], hv[a]).pvalue),
                                       A12=None if a == 'CA-MOACS' else a12(hv['CA-MOACS'], hv[a]))
OUT['E5'] = E5

# ------------------------------------------------------------------ E6: seasonal windows (Table 8)
e6 = pickle.load(open(f'{R}/raw_E6.pkl', 'rb'))
apr = [dict(r, kw=dict(r['kw'], start='2024-04-15')) for r in E1 if r['N'] == 500 and r['alg'] in
       ('CA-MOACS', 'NSGA-II', 'MOEA/D', 'FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST')]
E6 = {}
for st in sorted({r['kw']['start'] for r in e6 + apr}):
    rs = [r for r in e6 + apr if r['kw']['start'] == st]
    nrm = Normaliser([act_nd(r) for r in rs])
    fc = [r for r in rs if r['alg'] == 'FCFS-Nearest'][0]['F_act'][0]; gst = [r for r in rs if r['alg'] == 'Greedy-Carbon-ST'][0]['F_act'][0]
    hv = {a: [hv3d(nrm(act_nd(r)), REF) for r in rs if r['alg'] == a] for a in ['CA-MOACS', 'NSGA-II', 'MOEA/D']}
    kn, mc = [], []
    for r in [r for r in rs if r['alg'] == 'CA-MOACS']:
        Ff, Fa = front(r); kn.append(pick(Ff, Fa, 'knee')); mc.append(pick(Ff, Fa, 'min'))
    kn = np.mean(kn, 0); mc = np.mean(mc, 0)
    E6[st] = dict(n={a: len(v) for a, v in hv.items()}, fcfs=fc, gst=gst, hv={a: float(np.mean(v)) for a, v in hv.items()},
                  p={a: float(mannwhitneyu(hv['CA-MOACS'], hv[a]).pvalue) for a in ['NSGA-II', 'MOEA/D']},
                  A12={a: a12(hv['CA-MOACS'], hv[a]) for a in ['NSGA-II', 'MOEA/D']},
                  knee=kn.tolist(), mincarb=mc.tolist(), red_knee=100 * (1 - kn[0] / fc[0]), red_min=100 * (1 - mc[0] / fc[0]),
                  red_gst=100 * (1 - gst[0] / fc[0]))
OUT['E6'] = E6

# ------------------------------------------------------------------ Table 11: MILP gaps (forecast carbon)
milp = json.load(open(f'{R}/milp.json')); T11 = {}
for key, v in milp.items():
    N, db = key.split('|'); N = int(N); db = None if db == 'None' else float(db)
    vals = []
    for r in [r for r in E1 if r['N'] == N and r['alg'] == 'CA-MOACS']:
        Ff = np.asarray(r['F_fc'])
        ok = Ff[:, 2] <= (db if db is not None else np.inf) + 1e-9
        vals.append(Ff[ok, 0].min() if ok.any() else np.nan)
    gst = None
    T11[key] = dict(milp=v['obj'], status=v['status'], time=v['time'], milp_gap_to_bound=v['gap'], n=len(vals),
                    ca_mean=float(np.nanmean(vals)), ca_best=float(np.nanmin(vals)),
                    gap_mean=100 * (np.nanmean(vals) / v['obj'] - 1), gap_best=100 * (np.nanmin(vals) / v['obj'] - 1))
# Greedy-Carbon-ST forecast carbon vs MILP (200 tasks) for the text
for N in SIZES:
    r = [r for r in E1 if r['N'] == N and r['alg'] == 'Greedy-Carbon-ST'][0]
    T11[f'{N}|None']['gst_fc'] = r['F_fc'][0][0]; T11[f'{N}|None']['gst_gap'] = 100 * (r['F_fc'][0][0] / milp[f'{N}|None']['obj'] - 1)
OUT['T11'] = T11

json.dump(OUT, open(f'{R}/revised_summary.json', 'w'), indent=1, default=float)

# ------------------------------------------------------------------ human-readable dump
L = []
for N in SIZES:
    L.append(f'\n=== Table 5, N={N} ===')
    for a in MO:
        t = T5[N][a]
        tt = [x for x in tests if x['N'] == N and x['alg'] == a]
        st = ' '.join(f"{x['metric']}: p={x['p']:.1e} holm={x['p_holm']:.1e} A12={x['A12']:.3f}" for x in tt)
        L.append(f"{a:14s} n={t['n']} HV {np.mean(t['hv']):.3f}±{sd(t['hv']):.3f} IGD {np.mean(t['igd']):.3f}±{sd(t['igd']):.3f} "
                 f"SP {np.mean(t['sp']):.3f} |PF| {np.mean(t['size']):.1f} rt {np.mean(t['rt']):.1f}  {st}")
for N in SIZES:
    t6 = T6[N]; fc = t6['FCFS-Nearest']
    L.append(f'\n=== Table 6, N={N} (FCFS {fc[0]:.1f} kg, {fc[1]:.2f} USD, {fc[2]:.2f} h) ===')
    for g in ['Greedy-Carbon-S', 'Greedy-Carbon-ST']:
        p = t6[g]; L.append(f"{g:22s} {p[0]:.1f} kg ({-100*(1-p[0]/fc[0]):+.1f}%) {p[1]:.2f} USD ({-100*(1-p[1]/fc[1]):+.1f}%) {p[2]:.2f} h")
    for a in MO:
        for k in ['knee', 'mincarb']:
            p = t6[a][k]
            L.append(f"{a+' '+k:22s} {p[0]:.1f} kg ({-100*(1-p[0]/fc[0]):+.1f}%) {p[1]:.2f} USD ({-100*(1-p[1]/fc[1]):+.1f}%) {p[2]:.2f} h")
for N in SIZES:
    L.append(f"\n=== Table 7, N={N} (budget0 = FCFS delay {T7[N]['fcfs_delay']:.3f} h) ===")
    for a in MO:
        L.append(f"{a:14s} " + '  '.join(f"<={b}: {('%.1f' % T7[N][a][str(b)][0][0]) if T7[N][a][str(b)][0] else '-'} (n={T7[N][a][str(b)][1]})" for b in BUDGETS))
L.append('\n=== E2 / E3 ===')
for k in ['E2', 'E3']:
    for v, s in OUT[k].items():
        L.append(f"{k} {v}: knee -{s['red_knee']:.1f}% @ {s['knee'][2]:.2f} h, min -{s['red_min']:.1f}% @ {s['mincarb'][2]:.2f} h, GST -{s['red_gst']:.1f}%, fc_gap {100*s['fc_gap']:.1f}%")
L.append('\n=== E5 ===')
for N, d in E5.items():
    for a, s in d.items():
        L.append(f"{N} {a:12s} n={s['n']} HV {s['hv']:.3f}±{s['hv_sd']:.3f} rt {s['rt']:.1f} p={s['p']} A12={s['A12']}")
L.append('\n=== E6 ===')
for st, s in E6.items():
    L.append(f"{st} n={s['n']} FCFS {s['fcfs'][0]:.1f} HV {s['hv']} p {s['p']} A12 {s['A12']} knee -{s['red_knee']:.1f}% @ {s['knee'][2]:.2f} h  min -{s['red_min']:.1f}% @ {s['mincarb'][2]:.2f} h  GST -{s['red_gst']:.1f}% @ {s['gst'][2]:.2f} h")
L.append('\n=== Table 11 ===')
for k, s in T11.items():
    L.append(f"{k}: MILP {s['milp']:.3f} st={s['status']} t={s['time']:.0f}s gap2bound={100*s['milp_gap_to_bound']:.2f}%  CA mean {s['ca_mean']:.3f} best {s['ca_best']:.3f}  gap {s['gap_mean']:.1f}% / {s['gap_best']:.1f}%  {('GST gap %.1f%%' % s['gst_gap']) if 'gst_gap' in s else ''}")
txt = '\n'.join(L); open(f'{R}/revised_summary.txt', 'w').write(txt); print(txt)
