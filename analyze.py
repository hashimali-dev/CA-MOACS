"""Computes indicators, statistical tests, tables and figures from results/raw.pkl"""
import json, os, pickle, sys
import numpy as np
from scipy.stats import mannwhitneyu, friedmanchisquare
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from camoacs.metrics import hv3d, igd, spacing, Normaliser, knee
from camoacs.algorithms import nondominated_mask
from camoacs.instance import make_instance, DC_SPECS

QUICK = '--quick' in sys.argv
RAW = f'results/raw{"_quick" if QUICK else ""}.pkl'
FIG = 'figures'; os.makedirs(FIG, exist_ok=True)
res = pickle.load(open(RAW, 'rb'))
MO = ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-MP', 'CA-MOACS-noLS', 'CA-MOACS-S', 'WS-ACS']
GR = ['FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST', 'Random']
SIZES = [200, 500, 1000]
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Serif', 'axes.grid': True, 'grid.alpha': .3})
out = {}

def nd(F):
    F = np.asarray(F)
    return F[nondominated_mask(F)] if len(F) else F

# ------------------------------------------------ E1 main comparison
E1 = [r for r in res if r['kw'].get('exp') == 'E1']
table = {}
for N in SIZES:
    rs = [r for r in E1 if r['N'] == N]
    fronts = [nd(r['F_act']) for r in rs]
    norm = Normaliser(fronts)
    ref = np.array([1.1, 1.1, 1.1])
    tN = {}
    for alg in MO:
        rr = [r for r in rs if r['alg'] == alg]
        if not rr:
            continue
        hv, ig, sp, sz, rt, kn, mc, c0, c1 = [], [], [], [], [], [], [], [], []
        for r in rr:
            Fa = nd(r['F_act']); Fn = norm(Fa)
            hv.append(hv3d(Fn, ref)); ig.append(igd(Fn, norm.ref_front)); sp.append(spacing(Fn))
            sz.append(len(Fa)); rt.append(r['runtime'])
            kn.append(Fa[knee(Fn)]); mc.append(Fa[np.argmin(Fa[:, 0])])
            ok0 = Fa[:, 2] <= 0.05; ok1 = Fa[:, 2] <= 1.0
            c0.append(Fa[ok0, 0].min() if ok0.any() else np.nan); c1.append(Fa[ok1, 0].min() if ok1.any() else np.nan)
        tN[alg] = dict(hv=hv, igd=ig, sp=sp, size=sz, rt=rt, knee=np.array(kn).tolist(), mincarb=np.array(mc).tolist(), carb_d005=c0, carb_d1=c1)
    for alg in GR:
        rr = [r for r in rs if r['alg'] == alg]
        F = np.array([r['F_act'][0] for r in rr])
        Fn = norm(F)
        tN[alg] = dict(hv=[hv3d(f[None], ref) for f in Fn], point=F.mean(0).tolist(), rt=[r['runtime'] for r in rr])
    # Wilcoxon rank-sum CA-MOACS vs others on HV and IGD
    for alg in MO[1:]:
        if alg in tN:
            for m in ['hv', 'igd']:
                a, b = tN['CA-MOACS'][m], tN[alg][m]
                p = mannwhitneyu(a, b, alternative='two-sided').pvalue
                better = (np.median(a) > np.median(b)) if m == 'hv' else (np.median(a) < np.median(b))
                tN[alg][f'p_{m}'] = float(p); tN[alg][f'sig_{m}'] = '+' if (p < 0.05 and better) else ('-' if p < 0.05 else '=')
    table[N] = tN
out['E1'] = table

# ------------------------------------------------ text table dump
lines = []
for N in SIZES:
    lines.append(f'\n=== N={N} ===')
    for alg in MO:
        if alg not in table[N]:
            continue
        t = table[N][alg]; k = np.array(t['knee']); mc = np.array(t['mincarb'])
        lines.append(f"{alg:15s} HV {np.mean(t['hv']):.4f}±{np.std(t['hv']):.4f} {t.get('sig_hv','')}  IGD {np.mean(t['igd']):.4f}±{np.std(t['igd']):.4f} {t.get('sig_igd','')}  "
                     f"SP {np.mean(t['sp']):.4f} |PF| {np.mean(t['size']):.1f}  rt {np.mean(t['rt']):.1f}s  "
                     f"knee C/$/h {k[:,0].mean():.1f}/{k[:,1].mean():.1f}/{k[:,2].mean():.2f}  minC {mc[:,0].mean():.1f}±{mc[:,0].std():.1f}/{mc[:,1].mean():.1f}/{mc[:,2].mean():.2f}  C@d<=.05 {np.nanmean(t['carb_d005']):.1f} ({np.isnan(t['carb_d005']).sum()} nan) C@d<=1 {np.nanmean(t['carb_d1']):.1f}")
    for alg in GR:
        t = table[N][alg]; p = t['point']
        lines.append(f"{alg:15s} C/$/h {p[0]:.1f}/{p[1]:.1f}/{p[2]:.2f}  HV {np.mean(t['hv']):.4f} rt {np.mean(t['rt'])*1000:.0f}ms")
txt = '\n'.join(lines); print(txt)

# ------------------------------------------------ E2 / E3 / E4
def exp_summary(name, key):
    rows = {}
    for r in [r for r in res if r['kw'].get('exp') == name]:
        v = r['kw'][key]
        rows.setdefault(v, {}).setdefault(r['alg'], []).append(r)
    summ = {}
    for v, d in sorted(rows.items()):
        fc = d['FCFS-Nearest'][0]['F_act'][0]
        s = {'FCFS-Nearest': fc}
        for g in ['Greedy-Carbon-S', 'Greedy-Carbon-ST']:
            if g in d:
                s[g] = d[g][0]['F_act'][0]
        kn, mc, gap = [], [], []
        for r in d['CA-MOACS']:
            Fa = np.array(r['F_act']); Ff = np.array(r['F_fc'])
            lo, hi = Fa.min(0), Fa.max(0); Fn = (Fa - lo) / np.maximum(hi - lo, 1e-12)
            kn.append(Fa[knee(Fn)]); i = np.argmin(Ff[:, 0]); mc.append(Fa[i])
            gap.append(np.mean(np.abs(Fa[:, 0] - Ff[:, 0]) / Fa[:, 0]))
        s['knee'] = np.mean(kn, 0).tolist(); s['mincarb'] = np.mean(mc, 0).tolist(); s['fc_gap'] = float(np.mean(gap))
        summ[v] = s
    return summ

out['E2'] = exp_summary('E2', 'fc_err'); out['E3'] = exp_summary('E3', 'load')
E4 = {}
for r in [r for r in res if r['kw'].get('exp') == 'E4']:
    E4.setdefault((r['kw']['q0'], r['kw']['beta']), []).append(nd(r['F_act']))
allf = [f for v in E4.values() for f in v]
if allf:
    nrm = Normaliser(allf)
    out['E4'] = {f'{k[0]}|{k[1]}': [float(np.mean([hv3d(nrm(f), np.array([1.1]*3)) for f in v])),
                                    float(np.std([hv3d(nrm(f), np.array([1.1]*3)) for f in v]))] for k, v in E4.items()}
print('\nE2', json.dumps(out['E2'], indent=0)[:1500]); print('E3', json.dumps(out['E3'], indent=0)[:1500]); print('E4', out.get('E4'))
json.dump(out, open(f'results/summary{"_quick" if QUICK else ""}.json', 'w'), default=float, indent=1)
open(f'results/summary{"_quick" if QUICK else ""}.txt', 'w').write(txt)
