"""Markdown tables for the paper, generated from results/summary.json (avoids transcription errors)."""
import json, pickle, numpy as np
from camoacs.metrics import hv3d, Normaliser
from camoacs.algorithms import nondominated_mask
S = json.load(open('results/summary.json'))
E1 = S['E1']; MO = ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'WS-ACS', 'CA-MOACS-noLS', 'CA-MOACS-S']
out = []
# Table 5: indicators
out.append('| Instance | Algorithm | HV (mean ± sd) | IGD (mean ± sd) | SP | abs(PF) | Time (s) |')
out.append('| --- | --- | --- | --- | --- | --- | --- |')
for N in ['200', '500', '1000']:
    best_hv = max(np.mean(E1[N][a]['hv']) for a in MO); best_igd = min(np.mean(E1[N][a]['igd']) for a in MO)
    for a in MO:
        t = E1[N][a]; h, g = np.mean(t['hv']), np.mean(t['igd'])
        hs = f"{h:.3f} ± {np.std(t['hv']):.3f}" + (f" ({t['sig_hv']})" if 'sig_hv' in t else '')
        gs = f"{g:.3f} ± {np.std(t['igd']):.3f}" + (f" ({t['sig_igd']})" if 'sig_igd' in t else '')
        if h == best_hv: hs = f'**{hs}**'
        if g == best_igd: gs = f'**{gs}**'
        out.append(f"| {N} | {a} | {hs} | {gs} | {np.mean(t['sp']):.3f} | {np.mean(t['size']):.1f} | {np.mean(t['rt']):.1f} |")
out.append('')
# Table 6: decision-maker view
out.append('| Instance | Schedule | Carbon (kg) | vs FCFS | Cost (USD) | Mean delay (h) |')
out.append('| --- | --- | --- | --- | --- | --- |')
red = {}
for N in ['200', '500', '1000']:
    fc = E1[N]['FCFS-Nearest']['point']
    rows = [('FCFS-Nearest', fc), ('Greedy-Carbon-S', E1[N]['Greedy-Carbon-S']['point']),
            ('Greedy-Carbon-ST', E1[N]['Greedy-Carbon-ST']['point'])]
    for a in ['CA-MOACS', 'NSGA-II', 'MOEA/D']:
        rows.append((f'{a} knee', np.mean(E1[N][a]['knee'], 0)))
    rows.append(('CA-MOACS min-carbon', np.mean(E1[N]['CA-MOACS']['mincarb'], 0)))
    for name, p in rows:
        r = 100 * (1 - p[0] / fc[0]); red[(N, name)] = r
        out.append(f"| {N} | {name} | {p[0]:.1f} | {'-' if name=='FCFS-Nearest' else f'−{r:.1f}%'} | {p[1]:.1f} | {p[2]:.2f} |")
out.append('')
# zero-delay & 1h carbon
out.append('| Instance | Algorithm | Min carbon, delay ≤ 0.05 h | Min carbon, delay ≤ 1 h |')
out.append('| --- | --- | --- | --- |')
for N in ['200', '500', '1000']:
    for a in ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-S']:
        t = E1[N][a]; out.append(f"| {N} | {a} | {np.nanmean(t['carb_d005']):.1f} | {np.nanmean(t['carb_d1']):.1f} |")
    out.append(f"| {N} | Greedy-Carbon-S | {E1[N]['Greedy-Carbon-S']['point'][0]:.1f} | - |")
out.append('')
# E2/E3
for key, lab in [('E2', 'Forecast σ'), ('E3', 'Load')]:
    out.append(f'| {lab} | FCFS carbon (kg) | Greedy-Carbon-ST | CA-MOACS knee (kg, h) | CA-MOACS min-carbon (kg) | Forecast gap |')
    out.append('| --- | --- | --- | --- | --- | --- |')
    for x in sorted(S[key], key=float):
        d = S[key][x]; f = d['FCFS-Nearest'][0]
        out.append(f"| {float(x):.2f} | {f:.1f} | {d['Greedy-Carbon-ST'][0]:.1f} (−{100*(1-d['Greedy-Carbon-ST'][0]/f):.1f}%) | {d['knee'][0]:.1f} (−{100*(1-d['knee'][0]/f):.1f}%), {d['knee'][2]:.2f} h | {d['mincarb'][0]:.1f} (−{100*(1-d['mincarb'][0]/f):.1f}%) | {100*d['fc_gap']:.1f}% |")
    out.append('')
# E4
res = pickle.load(open('results/raw_E4.pkl', 'rb')); E = {}
for r in res:
    F = np.array(r['F_act']); E.setdefault((r['kw']['q0'], r['kw']['beta']), []).append(F[nondominated_mask(F)])
n = Normaliser([f for v in E.values() for f in v])
qs = sorted({k[0] for k in E}); bs = sorted({k[1] for k in E})
out.append('| q0 \\ β | ' + ' | '.join(f'β = {b:g}' for b in bs) + ' |'); out.append('| --- |' + ' --- |' * len(bs))
for q in qs:
    out.append(f'| q0 = {q} | ' + ' | '.join(f"{np.mean([hv3d(n(f), np.array([1.1]*3)) for f in E[(q,b)]]):.3f}" for b in bs) + ' |')
open('results/tables.md', 'w').write('\n'.join(out)); print('\n'.join(out))

# E5: equal run time
import os
from scipy.stats import mannwhitneyu
if os.path.exists('results/raw_E5.pkl'):
    main = pickle.load(open('results/raw.pkl', 'rb')); e5 = pickle.load(open('results/raw_E5.pkl', 'rb'))
    out2 = ['', '| Instance | Algorithm | Evaluations | Time (s) | HV (mean ± sd) | Wilcoxon vs CA-MOACS |', '| --- | --- | --- | --- | --- | --- |']
    for N in [500, 1000]:
        rs = [r for r in main if r['kw'].get('exp') == 'E1' and r['N'] == N] + [r for r in e5 if r['N'] == N]
        nrm = Normaliser([np.asarray(r['F_act'])[nondominated_mask(np.asarray(r['F_act']))] for r in rs])
        hv = {}
        for a in ['CA-MOACS', 'NSGA-II', 'NSGA-II-6x', 'MOEA/D', 'MOEA/D-6x']:
            rr = [r for r in rs if r['alg'] == a]
            hv[a] = [hv3d(nrm(np.asarray(r['F_act'])[nondominated_mask(np.asarray(r['F_act']))]), np.array([1.1] * 3)) for r in rr]
            sig = ''
            if a != 'CA-MOACS':
                p = mannwhitneyu(hv['CA-MOACS'], hv[a]).pvalue; sig = f"p = {p:.1e}" + (' (CA-MOACS better)' if np.median(hv['CA-MOACS']) > np.median(hv[a]) else '')
            out2.append(f"| {N} | {a} | {9000 if a.endswith('6x') else 1500} | {np.mean([r['runtime'] for r in rr]):.1f} | {np.mean(hv[a]):.3f} ± {np.std(hv[a]):.3f} | {sig} |")
    open('results/tables.md', 'a').write('\n'.join(out2)); print('\n'.join(out2))

# E6: seasonal windows (real 2024 CI), plus the April window of E1 (N=500)
if os.path.exists('results/raw_E6.pkl'):
    from camoacs.metrics import knee
    main = pickle.load(open('results/raw.pkl', 'rb')); e6 = pickle.load(open('results/raw_E6.pkl', 'rb'))
    apr = [dict(r, kw=dict(r['kw'], start='2024-04-15')) for r in main if r['kw'].get('exp') == 'E1' and r['N'] == 500
           and r['alg'] in ('CA-MOACS', 'NSGA-II', 'MOEA/D', 'FCFS-Nearest', 'Greedy-Carbon-S', 'Greedy-Carbon-ST')]
    allr = e6 + apr; ndf = lambda F: np.asarray(F)[nondominated_mask(np.asarray(F))]
    out3 = ['', '| Window (2024) | FCFS carbon (kg) | HV CA-MOACS | HV NSGA-II | HV MOEA/D | CA-MOACS knee | CA-MOACS min-carbon | Greedy-Carbon-ST |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for st in sorted({r['kw']['start'] for r in allr}):
        rs = [r for r in allr if r['kw']['start'] == st]
        nrm = Normaliser([ndf(r['F_act']) for r in rs])
        fc = [r for r in rs if r['alg'] == 'FCFS-Nearest'][0]['F_act'][0][0]
        hv = {a: [hv3d(nrm(ndf(r['F_act'])), np.array([1.1] * 3)) for r in rs if r['alg'] == a][:20] for a in ['CA-MOACS', 'NSGA-II', 'MOEA/D']}
        kn, mc = [], []
        for r in [r for r in rs if r['alg'] == 'CA-MOACS']:
            Fa = ndf(r['F_act']); Fn = (Fa - Fa.min(0)) / np.maximum(Fa.max(0) - Fa.min(0), 1e-12)
            kn.append(Fa[knee(Fn)]); mc.append(Fa[np.argmin(Fa[:, 0])])
        kn = np.mean(kn, 0); mc = np.mean(mc, 0); g = [r for r in rs if r['alg'] == 'Greedy-Carbon-ST'][0]['F_act'][0]
        p1 = mannwhitneyu(hv['CA-MOACS'], hv['NSGA-II']).pvalue; p2 = mannwhitneyu(hv['CA-MOACS'], hv['MOEA/D']).pvalue
        out3.append(f"| {st} | {fc:.1f} | {np.mean(hv['CA-MOACS']):.3f} | {np.mean(hv['NSGA-II']):.3f} (p={p1:.1e}) | {np.mean(hv['MOEA/D']):.3f} (p={p2:.1e}) | −{100*(1-kn[0]/fc):.1f}% at {kn[2]:.2f} h | −{100*(1-mc[0]/fc):.1f}% at {mc[2]:.2f} h | −{100*(1-g[0]/fc):.1f}% at {g[2]:.2f} h |")
    open('results/tables.md', 'a').write('\n'.join(out3)); print('\n'.join(out3))
