import json, numpy as np
from pathlib import Path
_HERE = Path(__file__).resolve().parent
R = str(_HERE.parent / 'results')
S = json.load(open(f'{R}/revised_summary.json')); X = json.load(open(f'{R}/extra_summary.json'))
A = json.load(open(f'{R}/ablation_summary.json')); G = json.load(open(f'{R}/tuning_grid.json'))
R2 = json.load(open(f'{R}/round2_summary.json')); SH = json.load(open(f'{R}/site_shares_revised.json'))
TM = open(f'{R}/tuning_moaco.txt').read()
N3 = ['200', '500', '1000']
m = lambda v: float(np.mean(v)); sd = lambda v: float(np.std(v, ddof=1))
def rng(vals, f='{:.1f}', unit=''):
    lo, hi = min(vals), max(vals)
    a, b = f.format(lo), f.format(hi)
    return f'{a}{unit}' if a == b else f'{a}–{b}{unit}'
def pct(a, b): return 100 * (a / b - 1)
def red(x, fc): return 100 * (1 - x / fc)

T5, T6, T7 = S['T5'], S['T6'], S['T7']
tests = {(t['N'], t['alg'], t['metric']): t for t in S['tests_E1']}
MO = ['CA-MOACS', 'NSGA-II', 'MOEA/D', 'WS-ACS', 'CA-MOACS-MP', 'CA-MOACS-noLS', 'CA-MOACS-S']
hv = {N: {a: m(T5[N][a]['hv']) for a in MO} for N in N3}
ig = {N: {a: m(T5[N][a]['igd']) for a in MO} for N in N3}
out = []
P = out.append
def sci(x):
    s = f'{x:.1e}'; b_, e = s.split('e'); return f'{b_} \\times 10^{{{int(e)}}}'
def b(s, cond): return f'**{s}**' if cond else s
AB = {'CA-MOACS': 'CA-MOACS', 'CA-MOACS-MP': 'MP', 'CA-MOACS-noLS': 'noLS', 'CA-MOACS-S': 'S', 'WS-ACS': 'WS-ACS', 'NSGA-II': 'NSGA-II', 'MOEA/D': 'MOEA/D',
      'NSGA-II+CALS': 'NSGA-II+CALS', 'P-ACO': 'P-ACO', 'P-ACO+CALS': 'P-ACO+CALS'}
grp = lambda N, ncol: P(f"| *{N} tasks* |" + ' |' * (ncol - 1))
fc = {N: T6[N]['FCFS-Nearest'] for N in N3}
kn = {N: T6[N]['CA-MOACS']['knee'] for N in N3}; mc = {N: T6[N]['CA-MOACS']['mincarb'] for N in N3}
gst = {N: T6[N]['Greedy-Carbon-ST'] for N in N3}

# ================================================================ 6.1
P('## 6. Results and Discussion\n')
P('### 6.1 Quality of the Pareto fronts\n')
sig = [t for t in S['tests_E1'] if t['alg'] != 'CA-MOACS-noLS']
maxp = max(t['p'] for t in sig); maxh = max(t['p_holm'] for t in sig); minA = min(t['A12'] for t in sig)
nl = {N: tests[(int(N), 'CA-MOACS-noLS', 'hv')] for N in N3}
g_ns = [pct(hv[N]['CA-MOACS'], hv[N]['NSGA-II']) for N in N3]; g_mo = [pct(hv[N]['CA-MOACS'], hv[N]['MOEA/D']) for N in N3]
igd_red = [100 * (1 - ig[N]['CA-MOACS'] / ig[N]['NSGA-II']) for N in N3]
P(f"CA-MOACS obtained the highest HV and lowest IGD on all main instances (Table 5), significantly better than NSGA-II, MOEA/D, WS-ACS, CA-MOACS-MP and CA-MOACS-S on both indicators (largest Holm-adjusted $p = {sci(maxh)}$, $A_{{12}} \\ge {np.floor(minA * 100) / 100:.2f}$ in all {len(sig)} comparisons). CA-MOACS-noLS reaches {rng([100 * hv[N]['CA-MOACS-noLS'] / hv[N]['CA-MOACS'] for N in N3], '{:.1f}', '%')} of its HV; the difference is not significant on 200 tasks (Holm $p = {nl['200']['p_holm']:.2f}$) but is on 500 and 1000. Against NSGA-II with default settings, CA-MOACS raised the HV by {g_ns[0]:.0f}%, {g_ns[1]:.0f}% and {g_ns[2]:.0f}% for 200, 500 and 1000 tasks and lowered the IGD by {rng(igd_red, '{:.0f}', '%')}; against MOEA/D the HV gains were {g_mo[0]:.0f}%, {g_mo[1]:.0f}% and {g_mo[2]:.0f}%. The CA-MOACS front lies below the evolutionary fronts over most of the carbon–delay plane, except near zero deferral (Fig. 3, Table 7), and after 150 evaluations it exceeds their HV after 1500 (Fig. 4).\n")
P('**Table 5.** (a) HV and IGD on the main instances (mean ± sd over 20 runs; 10 for WS-ACS, noLS and S). † significantly worse than CA-MOACS (Wilcoxon rank-sum, Holm over 36 tests, p < 0.05). MP, noLS, S: CA-MOACS-MP, -noLS, -S. Baselines use default settings (Table 9: tuned).\n')
P('| Algorithm | HV | IGD |\n|:--|:--|:--|')
for N in N3:
    grp(N, 3)
    for a in MO:
        t = T5[N][a]; dag = lambda k: '†' if a != 'CA-MOACS' and tests[(int(N), a, k)]['p_holm'] < 0.05 and tests[(int(N), a, k)]['better'] else ''
        P(f"| {AB[a]} | {b(f'{m(t['hv']):.3f}±{sd(t['hv']):.3f}', a == 'CA-MOACS')}{dag('hv')} | {b(f'{m(t['igd']):.3f}±{sd(t['igd']):.3f}', a == 'CA-MOACS')}{dag('igd')} |")
P('')
P('**Table 5.** (b) Spacing SP, front size |PF| and run time (s) for 200 / 500 / 1000 tasks. Times of NSGA-II, MOEA/D and MP come from an earlier batch than the others (Table 10 compares times within one batch).\n')
P('| Algorithm | SP | \\|PF\\| | Time (s) |\n|:--|:--|:--|:--|')
for a in MO:
    P(f"| {AB[a]} | " + ' / '.join(f"{m(T5[N][a]['sp']):.3f}" for N in N3).replace('0.', '.') + ' | ' + ' / '.join(f"{m(T5[N][a]['size']):.0f}" for N in N3) + ' | ' + ' / '.join(f"{m(T5[N][a]['rt']):.1f}" for N in N3) + ' |')
P('')
P('![](media/image3.png){width=3.3in}\n\n**Fig. 3.** Pareto fronts (actual CI) of the median-HV runs on 500 tasks: carbon–delay (top) and carbon–cost (bottom), with the heuristics.\n')
P('![](media/image4.png){width=3.3in}\n\n**Fig. 4.** Archive HV (forecast objectives) versus evaluations; mean ± one standard deviation over 20 runs.\n')

# ================================================================ 6.2
evo_k = [red(T6[N][a]['knee'][0], fc[N][0]) for N in N3 for a in ('NSGA-II', 'MOEA/D')]
evo_d = [T6[N][a]['knee'][2] for N in N3 for a in ('NSGA-II', 'MOEA/D')]
ws_c = [pct(T6[N]['WS-ACS']['knee'][0], kn[N][0]) for N in N3]
mc_vs_gst = [pct(mc[N][0], gst[N][0]) for N in N3]; mc_d = [100 * (1 - mc[N][2] / gst[N][2]) for N in N3]
P('### 6.2 Selected schedules\n')
P(f"Table 6 compares the knee and minimum-carbon schedules with the heuristics. The CA-MOACS knee cuts emissions by {rng([red(kn[N][0], fc[N][0]) for N in N3], '{:.0f}', '%')} and cost by {rng([red(kn[N][1], fc[N][1]) for N in N3], '{:.0f}', '%')} relative to FCFS-Nearest at a mean delay of {rng([kn[N][2] for N in N3], '{:.1f}', ' h')}; carbon and cost fall together because the cleanest grids were also the cheapest. The knees of NSGA-II and MOEA/D save {rng(evo_k, '{:.0f}', '%')} at {rng(evo_d, '{:.1f}', ' h')}, and the WS-ACS knee, on which all its ants concentrate, is of similar quality to that of CA-MOACS ({rng([-v for v in ws_c], '{:.0f}', '%')} less carbon). The CA-MOACS minimum-carbon schedule emits {rng([-v for v in mc_vs_gst], '{:.0f}', '%')} less than Greedy-Carbon-ST with a {rng(mc_d, '{:.0f}', '%')} shorter delay, whereas the minimum-carbon schedules of NSGA-II, MOEA/D and WS-ACS were the Greedy-Carbon-ST seed itself in every run.\n")
P('**Table 6.** Selected schedules (actual CI; mean over runs): carbon (kg) with change vs FCFS-Nearest, cost (USD) and mean delay (h). GC-S/GC-ST: Greedy-Carbon-S/-ST.\n')
P('| Schedule | Carbon (Δ) | Cost | Delay |\n|:--|:--|--:|--:|')
for N in N3:
    grp(N, 4); f0 = fc[N]
    rows = [('FCFS-Nearest', f0), ('GC-S', T6[N]['Greedy-Carbon-S']), ('GC-ST', gst[N]), ('NSGA-II knee', T6[N]['NSGA-II']['knee']),
            ('MOEA/D knee', T6[N]['MOEA/D']['knee']), ('WS-ACS knee', T6[N]['WS-ACS']['knee']), ('CA-MOACS knee', kn[N]), ('CA-MOACS min-C', mc[N])]
    best = min(r[1][0] for r in rows)
    for name, p in rows:
        d = '' if name == 'FCFS-Nearest' else f' ({-red(p[0], f0[0]):+.0f}%)'.replace('-', '−')
        P(f"| {name} | {b(f'{p[0]:.1f}', p[0] == best)}{d} | {p[1]:.2f} | {p[2]:.2f} |")
P('')
BUD = ['fcfs', '0.25', '0.5', '1.0', '2.0']; T7A = ['CA-MOACS', 'WS-ACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-S']
g = lambda N, a, bb: T7[N][a][bb][0][0] if T7[N][a][bb][0] else np.nan
b1 = {N: g(N, 'CA-MOACS', '1.0') for N in N3}; best_evo1 = {N: min(g(N, 'NSGA-II', '1.0'), g(N, 'MOEA/D', '1.0')) for N in N3}
ws_better = sum(g(N, 'WS-ACS', bb) < g(N, 'CA-MOACS', bb) for N in N3 for bb in BUD[1:])
P(f"Under mean-delay budgets (Table 7), a one-hour budget lets CA-MOACS emit {rng([100 * (1 - b1[N] / best_evo1[N]) for N in N3], '{:.0f}', '%')} less than the best evolutionary competitor and {rng([red(b1[N], fc[N][0]) for N in N3], '{:.0f}', '%')} less than FCFS-Nearest; the minimum-carbon schedule saves only {rng([red(mc[N][0], fc[N][0]) - red(b1[N], fc[N][0]) for N in N3], '{:.0f}')} further percentage points at several hours more delay, so the first hour of flexibility delivers most of the benefit. Between 0.25 and 2 h, CA-MOACS and WS-ACS are close (WS-ACS lower in {ws_better} of 12 cases). Without deferral, the spatial-only CA-MOACS-S is best, and on 500 tasks the CA-MOACS front is even worse than the evolutionary ones there, because crowding truncation can drop the Greedy-Carbon-S seed.\n")
P('**Table 7.** Actual carbon (kg) of the lowest-forecast-carbon schedule within a mean-delay budget (FCFS: the delay of FCFS-Nearest); mean over runs. In the FCFS row, WS, NS and MO return the Greedy-Carbon-S seed where its delay fits the budget (500 tasks) and the FCFS-Nearest seed otherwise (at 200 and 1000 tasks the Greedy-Carbon-S delay, 0.080 and 0.082 h, is marginally above 0.075 and 0.080 h; Table 6 rounds both to 0.08). CA: CA-MOACS; WS: WS-ACS; NS: NSGA-II; MO: MOEA/D; S: CA-MOACS-S. Best in bold.\n')
P('| Budget | CA | WS | NS | MO | S |\n|:--|--:|--:|--:|--:|--:|')
for N in N3:
    grp(N, 6)
    for bb in BUD:
        vals = [g(N, a, bb) for a in T7A]; best = np.nanmin(vals)
        lab = f"FCFS ({T7[N]['fcfs_delay']:.2f} h)" if bb == 'fcfs' else f'≤ {float(bb):g} h'
        P(f"| {lab} | " + ' | '.join(b(f'{v:.1f}', abs(v - best) < 1e-9) for v in vals) + ' |')
P('')
sh = SH; sp_to = lambda k: sh[k][0] + sh[k][1]; cf = lambda k: sh[k][2] + sh[k][3]
P(f"Fig. 5 shows where the work goes in one 500-task run: São Paulo and Toronto receive {sp_to('FCFS-Nearest'):.0f}% of the compute-hours under FCFS-Nearest but {sp_to('CA-MOACS knee'):.0f}% at the CA-MOACS knee and {sp_to('CA-MOACS min-carbon'):.0f}% at the minimum-carbon point, because deferral fills their idle hours; the four dirtiest sites receive at most {max(sh['CA-MOACS knee'][4:] + sh['CA-MOACS min-carbon'][4:]):.1f}% each.\n")
P('![](media/image6.png){width=3.3in}\n\n**Fig. 5.** Share of compute-hours per site (window-mean CI in gCO₂e/kWh in parentheses) for FCFS-Nearest and one CA-MOACS run (500 tasks).\n')

# ================================================================ 6.3
Am = A['main']; E8L = A['E8_level']; E14 = R2.get('E14', {})
nph = {N: (m(Am[N]['CA-MOACS-noPher']['hv']), m(Am[N]['CA-MOACS']['hv'])) for N in N3}
mpd = [pct(hv[N]['CA-MOACS-MP'], hv[N]['CA-MOACS']) for N in N3]
s_ratio = [hv[N]['CA-MOACS-S'] / hv[N]['CA-MOACS'] for N in N3]
mcS = [T6[N]['CA-MOACS-S']['mincarb'][0] for N in N3]
xmp = R2['E12X']['CA-MOACS-MP_vs_CA-MOACS']
ws_hv = [100 * (1 - hv[N]['WS-ACS'] / hv[N]['CA-MOACS']) for N in N3]; ws_ig = [ig[N]['WS-ACS'] / ig[N]['CA-MOACS'] for N in N3]
P('### 6.3 Ablation study\n')
P(f"- **Temporal shifting matters most.** CA-MOACS-S loses {rng([100 * (1 - x) for x in s_ratio], '{:.0f}', '%')} HV, and its lowest emissions are {rng([mcS[i] / mc[N][0] for i, N in enumerate(N3)], '{:.1f}')} times those of CA-MOACS.")
P(f"- **Pheromone model.** CA-MOACS-MP, the first design, is {rng([-x for x in mpd], '{:.1f}', '%')} worse in HV with its untuned setting and below CA-MOACS on {xmp['wins']} of 18 instances with its tuned one (Section 6.8; on the remaining instance its runs were mostly better, $A_{{12}} = 0.24$); since the shared model was adopted after these comparisons (Section 6.11), this gap is subject to selection bias. Its deposit $1/\\prod_k f_k$ rewards options good on all objectives at once, which suits correlated carbon and cost.")
P(f"- **Pheromone learning adds a small, significant gain.** Without updates ($\\rho = \\xi = 0$; 10 runs; HV re-normalised over all runs including this variant) the HV is {nph['200'][0]:.3f}, {nph['500'][0]:.3f} and {nph['1000'][0]:.3f} against {nph['200'][1]:.3f}, {nph['500'][1]:.3f} and {nph['1000'][1]:.3f} ($A_{{12}} = {rng([Am[N]['CA-MOACS-noPher']['A12_hv'] for N in N3], '{:.2f}')}$); on the 18 instances CA-MOACS was ahead on {E8L['wins']} (signed-rank $p = {sci(E8L['p'])}$), although on one instance every pheromone-free run won; at equal wall-clock time, a pheromone-free variant performed {E14['evals']['CA-MOACS-free']:.0f} instead of 1500 evaluations, yet CA-MOACS was ahead on {E14['wins']} of 18 instances ($p = {sci(E14['p_free'])}$; {100 * E14['ratio']:.1f}% of the HV). Most of the advantage over NSGA-II and MOEA/D therefore comes from the construction and heuristics.")
P(f"- **CALS adds little once the colony learns** (noLS reaches {rng([100 * hv[N]['CA-MOACS-noLS'] / hv[N]['CA-MOACS'] for N in N3], '{:.1f}', '%')} of the HV; in the multi-pheromone version CALS added 1.1–3.8%), mainly on larger instances with more capacity conflicts.")
P(f"- **Multiple weight vectors broaden the front.** WS-ACS loses {rng(ws_hv, '{:.1f}', '%')} HV and has a {rng(ws_ig, '{:.1f}')} times higher IGD; it matches CA-MOACS around its single compromise but misses the low-carbon extreme, so a weighted sum suffices only when the operator's compromise is known in advance.\n")

# ================================================================ 6.4-6.5
E2, E3, E6 = S['E2'], S['E3'], S['E6']; W = list(E6)
lab = {'2024-01-15': '15 Jan', '2024-04-15': '15 Apr', '2024-07-15': '15 Jul', '2024-10-14': '14 Oct'}
P('### 6.4 Robustness to forecast errors, load and season\n')
P(f"With forecast-error levels σ = 0–30% (Fig. 6, top; 500 tasks, five runs), forecast and actual front emissions differ by {100 * E2['0.1']['fc_gap']:.1f}% at σ = 0.1 and {100 * E2['0.3']['fc_gap']:.1f}% at σ = 0.3, yet actual savings stay at {rng([E2[k]['red_min'] for k in E2], '{:.0f}', '%')} (minimum carbon) and {rng([E2[k]['red_knee'] for k in E2], '{:.0f}', '%')} (knee), the former {rng([E2[k]['red_min'] - E2[k]['red_gst'] for k in E2], '{:.1f}')} points ahead of Greedy-Carbon-ST. Savings shrink with load as the clean sites saturate (Fig. 6, bottom): the minimum-carbon schedule saves {E3['0.35']['red_min']:.1f}%, {E3['0.55']['red_min']:.1f}% and {E3['0.75']['red_min']:.1f}% at utilisations of 0.35, 0.55 and 0.75, still {rng([E3[k]['red_min'] - E3[k]['red_gst'] for k in E3], '{:.1f}')} points ahead of Greedy-Carbon-ST.\n")
P('![](media/image5.png){width=3.3in}\n\n**Fig. 6.** Carbon reduction vs FCFS-Nearest under CI forecast error (top) and load (bottom); 500 tasks, mean of five runs.\n')
P(f"In windows starting in January, July and October 2024, with jobs from the matching Mondays of 2020 (Table 8), CA-MOACS had the highest HV in every window and every run beat every NSGA-II and MOEA/D run ($A_{{12}} = 1$). Its knee saved {rng([E6[w]['red_knee'] for w in W], '{:.0f}', '%')} at {rng([E6[w]['knee'][2] for w in W], '{:.1f}', ' h')}, and its minimum-carbon schedule {rng([E6[w]['red_min'] for w in W], '{:.0f}', '%')}, {rng([E6[w]['red_min'] - E6[w]['red_gst'] for w in W], '{:.1f}')} points more than Greedy-Carbon-ST with {rng([E6[w]['gst'][2] - E6[w]['mincarb'][2] for w in W], '{:.1f}', ' h')} less delay. Savings were smallest in October, when the central-Brazil grid was much dirtier (113 instead of 39 gCO₂e/kWh in April).\n")
P('**Table 8.** (a) Seasonal windows (48 h, 500 tasks): FCFS carbon (kg) and HV normalised over the runs of each window; baselines with default settings. CA-MOACS vs NSGA-II and MOEA/D: two-sided rank-sum p = 0.008 with five runs (the smallest attainable; 0.048 after Holm over six tests), except April (20 runs, p < 10⁻⁵).\n')
P('| Window | FCFS | HV CA-MOACS | HV NSGA-II | HV MOEA/D |\n|:--|--:|--:|--:|--:|')
for w in W:
    e = E6[w]; P(f"| {lab[w]} | {e['fcfs'][0]:.1f} | **{e['hv']['CA-MOACS']:.3f}** | {e['hv']['NSGA-II']:.3f} | {e['hv']['MOEA/D']:.3f} |")
P('')
P('**Table 8.** (b) Carbon reduction vs FCFS-Nearest (%) and mean delay (h) in the seasonal windows.\n')
P('| Window | Knee | Min-carbon | GC-ST |\n|:--|:--|:--|:--|')
for w in W:
    e = E6[w]; P(f"| {lab[w]} | {e['red_knee']:.1f} ({e['knee'][2]:.2f}) | **{e['red_min']:.1f}** ({e['mincarb'][2]:.2f}) | {e['red_gst']:.1f} ({e['gst'][2]:.2f}) |")
P('')

# ================================================================ 6.6 -> 6.5
E8 = X['E8']; IL = X['E8_instance_level']; per = {N: [k for k in E8 if k.startswith(N + '|')] for N in N3}
minA8 = min(t['A12'] for t in X['E8_tests_per_instance'])
kn8 = {N: (m([E8[k]['CA-MOACS']['red_knee'] for k in per[N]]), m([E8[k]['CA-MOACS']['knee'][2] for k in per[N]])) for N in N3}
knc = {N: (m([E8[k]['NSGA-II+CALS']['red_knee'] for k in per[N]]), m([E8[k]['NSGA-II+CALS']['knee'][2] for k in per[N]])) for N in N3}
P('### 6.5 Generalisation, tuned and memetic baselines, equal run time\n')
P(f"On 18 instances (six workload samples per size; settings tuned on the tuning instance, the added NSGA-II+CALS with those of NSGA-II; five runs each), CA-MOACS had the highest mean HV on every instance against every competitor, and every run beat every competitor run ($A_{{12}} = {minA8:.0f}$ in all 54 comparisons; Table 9, Fig. 7). The signed-rank test over instances gives $p = {sci(IL['NSGA-II']['p'])}$ against each competitor, the smallest attainable with 18 instances; the instances share one trace day and CI window, so they are not fully independent, and the five-run per-instance tests (best $p = 0.008$) do not survive Holm over 54 tests, so the instance-level test is the primary evidence. CA-MOACS reached {IL['NSGA-II+CALS']['mean_ratio']:.2f}, {IL['NSGA-II']['mean_ratio']:.2f} and {IL['MOEA/D']['mean_ratio']:.2f} times the HV of NSGA-II+CALS, NSGA-II and MOEA/D; CALS lifts NSGA-II substantially but not to CA-MOACS, so the advantage does not come from the local search. The CA-MOACS knee saved {rng([v[0] for v in kn8.values()], '{:.0f}', '%')} at {rng([v[1] for v in kn8.values()], '{:.1f}', ' h')}, against {rng([v[0] for v in knc.values()], '{:.0f}', '%')} at {rng([v[1] for v in knc.values()], '{:.1f}', ' h')} for NSGA-II+CALS.\n")
P('**Table 9.** Six instances per size (five runs; tuned settings): mean HV (range over instances); knee and minimum-carbon reduction vs FCFS-Nearest (%) with mean delay (h).\n')
P('| Algorithm | HV | Knee | Min-carbon |\n|:--|:--|:--|:--|')
for N in N3:
    grp(N, 4)
    for a in ['CA-MOACS', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']:
        hvs = [E8[k][a]['hv'] for k in per[N]]
        P(f"| {a} | {b(f'{m(hvs):.3f}', a == 'CA-MOACS')} ({min(hvs):.3f}–{max(hvs):.3f}) | {m([E8[k][a]['red_knee'] for k in per[N]]):.1f} ({m([E8[k][a]['knee'][2] for k in per[N]]):.2f}) | {b(f'{m([E8[k][a]['red_min'] for k in per[N]]):.1f}', a == 'CA-MOACS')} ({m([E8[k][a]['mincarb'][2] for k in per[N]]):.2f}) |")
P('')
P('![](media/image7.png){width=3.3in}\n\n**Fig. 7.** Mean HV per instance (points; six per size) and median over instances (bars) for CA-MOACS and the tuned competitors.\n')
E9 = X['E9']; e9 = lambda N, a, ev: E9[f'{N}|{a}|{ev}']
ca_t = {N: e9(N, 'CA-MOACS', 1500)['rt'] for N in ('500', '1000')}
ratio = lambda a, ev: [100 * e9(N, a, ev)['rt'] / ca_t[N] for N in ('500', '1000')]
rt5 = [m(T5[N]['CA-MOACS']['rt']) for N in N3]
P(f"CA-MOACS costs more time per evaluation than the evolutionary algorithms, so Table 10 also compares them at equal run time (one batch): with 9000 evaluations, NSGA-II+CALS used (means over runs) {rng(ratio('NSGA-II+CALS', 9000), '{:.0f}', '%')}, NSGA-II {rng(ratio('NSGA-II', 9000), '{:.0f}', '%')} (13,500 evaluations: {rng(ratio('NSGA-II', 13500), '{:.0f}', '%')}) and MOEA/D {rng(ratio('MOEA/D', 9000), '{:.0f}', '%')} of the CA-MOACS time; NSGA-II does not improve beyond 9000 evaluations, and every CA-MOACS run still beat every competitor run ($A_{{12}} = 1$, $p = 0.008$). The run time grows from {rt5[0]:.1f} s to {rt5[2]:.1f} s between 200 and 1000 tasks ({rt5[1]:.1f} s at 500), which suits day-ahead planning.\n")
P('**Table 10.** Equal run time on the main instances (five runs, one batch, tuned settings); HV normalised over the runs shown.\n')
P('| Algorithm | Evals | Time (s) | HV |\n|:--|--:|--:|--:|')
for N in ('500', '1000'):
    grp(N, 4)
    for a, ev in [('CA-MOACS', 1500), ('NSGA-II+CALS', 9000), ('NSGA-II', 9000), ('NSGA-II', 13500), ('MOEA/D', 9000)]:
        e = e9(N, a, ev); P(f"| {a} | {ev:,} | {e['rt']:.1f} | {b(f'{e['hv']:.3f}±{e['hv_sd']:.3f}', a == 'CA-MOACS')} |")
P('')

# ================================================================ 6.6 parameters, 6.7 MILP
gk = {(json.loads(k)['q0'], json.loads(k)['beta']): v for k, v, s, n in G['grid']['CA-MOACS']}
best_k = max(gk, key=gk.get); worst = min(gk.values())
ns = G['grid']['NSGA-II']; md_ = G['grid']['MOEA/D']
gain = lambda rows, best, default: 100 * (dict((k, v) for k, v, s, n in rows)[best] / dict((k, v) for k, v, s, n in rows)[default] - 1)
P('### 6.6 Parameter sensitivity\n')
P(f"On the tuning instance (Table 11), HV generally increases with $q_0$, because the heuristic information is exact for each option; the best setting, $q_0 = {best_k[0]}$ with $\\beta = {best_k[1]:g}$, is used throughout, the worst loses {100 * (1 - worst / gk[best_k]):.0f}%, and $\\rho \\in \\{{0.1, 0.2, 0.3\\}}$ changes the HV by less than 0.3%. Tuning raised the HV of NSGA-II by {gain(ns, '{\"pc\": 0.9, \"pm\": 0.002}', '{\"pc\": 0.9, \"pm\": 0.02}'):.1f}% and that of MOEA/D by {gain(md_, '{\"T\": 10, \"pc\": 0.9, \"pm\": 0.005}', '{\"T\": 10, \"pc\": 0.9, \"pm\": 0.02}'):.1f}%.\n")
P('**Table 11.** Mean HV of CA-MOACS on the tuning instance ($\\rho = \\xi = 0.2$; five runs). Best in bold.\n')
P('| $q_0$ \\\\ $\\beta$ | 1 | 2 | 3 | 4 | 5 |\n|:--|--:|--:|--:|--:|--:|')
for q in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
    P(f'| {q:g} | ' + ' | '.join(b(f'{gk[(q, bb)]:.3f}', (q, bb) == best_k) for bb in [1.0, 2.0, 3.0, 4.0, 5.0]) + ' |')
P('')
T11 = S['T11']; E10 = X['E10']; mn = [T11[f'{N}|None'] for N in N3]; c1 = [T11['200|1.0'], T11['500|1.0']]
P('### 6.7 Optimality gap against an exact MILP\n')
P(f"On the forecast objective (Table 12), HiGHS proves the minimum-carbon optimum in {rng([t['time'] for t in mn], '{:.0f}', ' s')}; the CA-MOACS minimum-carbon schedule is {rng([t['gap_mean'] for t in mn], '{:.0f}', '%')} above it on average ({rng([t['gap_best'] for t in mn], '{:.0f}', '%')} for the best run) and Greedy-Carbon-ST {rng([t['gst_gap'] for t in mn], '{:.0f}', '%')}. Under a one-hour delay budget the gap is {c1[0]['gap_mean']:.0f}% and {c1[1]['gap_mean']:.0f}% to the best MILP solution found in 300 s (within {rng([100 * t['milp_gap_to_bound'] for t in c1], '{:.1f}', '%')} of its bound; the constrained 1000-task MILP was not attempted). Quadrupling the budget to 6000 evaluations on 200 tasks (five runs, compared with five runs at 1500 with the same seeds) narrowed the minimum-carbon gap only from {E10['1500']['gap_min']:.1f}% to {E10['6000']['gap_min']:.1f}%, and under the delay budget the gap even widened, from {E10['1500']['gap_con']:.1f}% to {E10['6000']['gap_con']:.1f}%, because the colony spreads its effort over the front while its per-task heuristics cannot see a global budget. The approaches are complementary: CA-MOACS maps a 50-schedule front in {rng(rt5, '{:.0f}', ' s')}, whereas an ε-constraint MILP front would need about 50 solver runs.\n")
P('**Table 12.** Single-objective gaps (forecast carbon, kg). CA-MOACS: mean of the best archive member over 20 runs (best run). MC: min carbon; MC≤1h: with a 1-h mean-delay budget; TL: 300-s limit, gap to bound.\n')
P('| Problem | MILP | Status | CA-MOACS | Gap % |\n|:--|--:|:--|--:|--:|')
for key, lab_ in [('200|None', '200, MC'), ('500|None', '500, MC'), ('1000|None', '1000, MC'), ('200|1.0', '200, MC≤1h'), ('500|1.0', '500, MC≤1h')]:
    t = T11[key]; st = f"opt., {t['time']:.0f} s" if t['status'] == 0 else f"TL, {100 * t['milp_gap_to_bound']:.1f}%"
    P(f"| {lab_} | {t['milp']:.2f} | {st} | {t['ca_mean']:.2f} ({t['ca_best']:.2f}) | +{t['gap_mean']:.1f} (+{t['gap_best']:.1f}) |")
P('')

# ================================================================ 6.8 P-ACO
M12 = R2['E12M']; X12 = R2['E12X']; E13 = R2['E13']; E13C = R2.get('E13C', {})
fam_rows = ['CA-MOACS', 'CA-MOACS-MP', 'P-ACO+CALS', 'CA-MOACS-noLS', 'P-ACO']
hv12 = {N: {a: m(M12[N][a]['hv']) for a in fam_rows} for N in N3}
pa = [100 * (1 - hv12[N]['P-ACO+CALS'] / hv12[N]['CA-MOACS']) for N in N3]
pa0 = [100 * (1 - hv12[N]['P-ACO'] / hv12[N]['CA-MOACS-noLS']) for N in N3]
mp = [100 * (1 - hv12[N]['CA-MOACS-MP'] / hv12[N]['CA-MOACS']) for N in N3]
x_pa = X12['P-ACO+CALS_vs_CA-MOACS']; x_pa0 = X12['P-ACO_vs_CA-MOACS-noLS']; x_mp = X12['CA-MOACS-MP_vs_CA-MOACS']
eq = E14['eq']; e5, e10 = eq['500_P-ACO+CALS'], eq['1000_P-ACO+CALS']
P('### 6.8 Pheromone models and the published P-ACO algorithm\n')
P(f"Table 13 compares three pheromone models in one framework: the shared matrix of CA-MOACS (MACS [@baran]), the per-objective matrices of CA-MOACS-MP and P-ACO [@doerner] (tuned over 48 settings; CA-MOACS: 66). The shared model is best on every main instance (subject to the selection bias of Section 6.3): CA-MOACS-MP is {rng(mp, '{:.1f}', '%')} lower in HV and P-ACO+CALS {rng(pa, '{:.1f}', '%')}, and without CALS P-ACO is {rng(pa0, '{:.0f}', '%')} below CA-MOACS-noLS. On the 18 instances of Section 6.5, CA-MOACS had a higher mean HV than P-ACO+CALS on {x_pa['wins']} (ratio {x_pa['ratio']:.3f}, signed-rank $p = {sci(x_pa['p'])}$, Holm-adjusted over eight signed-rank tests ${sci(x_pa['holm'])}$), than CA-MOACS-MP on {x_mp['wins']} (ratio {x_mp['ratio']:.3f}, $p = {sci(x_mp['p'])}$), and CA-MOACS-noLS beat P-ACO on {x_pa0['wins']}. At equal wall-clock time on 500 and 1000 tasks, P-ACO+CALS performed {e5['evals']:.0f} and {e10['evals']:.0f} evaluations and stayed below CA-MOACS (HV {e5['hv']:.3f} vs {e5['ca']:.3f} and {e10['hv']:.3f} vs {e10['ca']:.3f}; $A_{{12}} = {e5['A12']:.2f}$, five runs). Which feature of P-ACO (weighted-sum aggregation, random weights or iteration-best update) causes the gap was not isolated.\n")
P('**Table 13.** Pheromone models on the main instances (20 runs; 10 for noLS; HV and IGD re-normalised over the runs of Table 5 and the P-ACO runs). † significantly worse than the CA-MOACS variant with the same local-search setting (Holm-adjusted rank-sum p < 0.05); noLS is the reference for P-ACO.\n')
P('| Algorithm | HV | IGD |\n|:--|:--|:--|')
for N in N3:
    grp(N, 3)
    for a in fam_rows:
        v = M12[N][a]; d = lambda k: '†' if v.get(f'holm_{k}', 1) < 0.05 else ''
        P(f"| {AB[a]} | {b(f'{m(v['hv']):.3f}±{sd(v['hv']):.3f}', a == 'CA-MOACS')}{d('hv')} | {b(f'{m(v['igd']):.3f}', a == 'CA-MOACS')}{d('igd')} |")
P('')

# ================================================================ 6.9 two-day
sel = lambda N, a, rule: E13[N][a]['sel'][rule]
fc13 = {N: E13[N]['FCFS'] for N in N3}
rd = lambda N, c, k: 100 * (1 - c[k] / fc13[N][k])
ck1 = [rd(N, sel(N, 'CA-MOACS', 'knee'), 0) for N in N3]; ckd = [sel(N, 'CA-MOACS', 'knee')[1] for N in N3]
cm1 = [rd(N, sel(N, 'CA-MOACS', 'min'), 0) for N in N3]; cmd = [sel(N, 'CA-MOACS', 'min')[1] for N in N3]
cka = [rd(N, sel(N, 'CA-MOACS', 'knee'), 2) for N in N3]; cma = [rd(N, sel(N, 'CA-MOACS', 'min'), 2) for N in N3]
gst_a = [rd(N, E13[N]['Greedy-Carbon-ST'], 2) for N in N3]; gst_da = [E13[N]['Greedy-Carbon-ST'][3] for N in N3]
cmda = [sel(N, 'CA-MOACS', 'min')[3] for N in N3]
ws_k1 = [rd(N, sel(N, 'WS-ACS', 'knee'), 0) for N in N3]
P('### 6.9 Arrivals on both days\n')
P(f"To remove the advantage of a free second day, a second cohort of $N$ jobs from the same trace day was shifted by 24 h to compete for the day-1 capacities; as truncated day-2 deadlines made even FCFS-Nearest infeasible within 48 h, the horizon was extended to 72 h (so day-2 jobs still find a lightly used third day), and results are compared with FCFS-Nearest on the same instances (Table 14). The CA-MOACS knee saves {rng(ck1, '{:.0f}', '%')} of the day-1 emissions at {rng(ckd, '{:.1f}', ' h')} and the minimum-carbon schedule {rng(cm1, '{:.0f}', '%')}; over all jobs the savings are {rng(cka, '{:.0f}', '%')} and {rng(cma, '{:.0f}', '%')}. Scheduled alone on the same horizon (10 runs), the day-1 jobs reach {rng([E13C[N]['knee'][0] for N in N3], '{:.0f}', '%')} at the knee, so competition for capacity costs {rng([E13C[N]['knee'][0] - ck1[i] for i, N in enumerate(N3)], '{:.1f}')} points there and {rng([E13C[N]['min'][0] - cm1[i] for i, N in enumerate(N3)], '{:.1f}')} at the minimum-carbon point. CA-MOACS again had the highest HV (every run beat every run of WS-ACS, NSGA-II and MOEA/D), and over all jobs its minimum-carbon schedule emitted {rng([cma[i] - gst_a[i] for i in range(3)], '{:.1f}')} points less than Greedy-Carbon-ST with {rng([gst_da[i] - cmda[i] for i in range(3)], '{:.1f}', ' h')} less delay, but the WS-ACS knee saved between {-min(ws_k1[i] - ck1[i] for i in range(3)):.1f} points less and {max(ws_k1[i] - ck1[i] for i in range(3)):.1f} points more than that of CA-MOACS. The savings of Table 6 are thus optimistic.\n")
P('**Table 14.** Arrivals on both days ($N$ + $N$ jobs, 72-h horizon; 10 runs, tuned settings): HV and carbon reduction vs FCFS-Nearest (%) for day-1 and all jobs, with mean delay (h). Min-carbon schedules of WS-ACS, NSGA-II and MOEA/D equal GC-ST.\n')
P('| Schedule | HV | Day 1 | All |\n|:--|:--|:--|:--|')
for N in N3:
    grp(f'{N} + {N}', 4)
    rows = [('CA-MOACS knee', sel(N, 'CA-MOACS', 'knee'), m(E13[N]['CA-MOACS']['hv'])), ('CA-MOACS min-C', sel(N, 'CA-MOACS', 'min'), None)]
    rows += [(f'{AB[a]} knee', sel(N, a, 'knee'), m(E13[N][a]['hv'])) for a in ['WS-ACS', 'NSGA-II', 'MOEA/D']]
    rows += [('GC-ST', E13[N]['Greedy-Carbon-ST'], None)]
    for name, c, h in rows:
        hs = '–' if h is None else b(f'{h:.3f}', name.startswith('CA-MOACS'))
        P(f"| {name} | {hs} | {rd(N, c, 0):.1f} ({c[1]:.2f}) | {rd(N, c, 2):.1f} ({c[3]:.2f}) |")
P('')

# ================================================================ 6.10 overall
ov = ['CA-MOACS', 'CA-MOACS-MP', 'CA-MOACS-noLS', 'WS-ACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-S']
code = {'CA-MOACS-S': 'S/PF', 'WS-ACS': 'ST/WS', 'Greedy-Carbon-ST': 'ST/1', 'Greedy-Carbon-S': 'S/1'}
P('### 6.10 Overall comparison\n')
P(f"Table 15 condenses the main-instance results: only CA-MOACS combines the best front with the lowest attainable emissions and a short-delay compromise, whereas NSGA-II and MOEA/D reach their minimum carbon only through the Greedy-Carbon-ST seed and WS-ACS matches only the knee.\n")
P('**Table 15.** Overall comparison on the main instances: decision space and output (ST: site and slot; S: site only; PF: Pareto front; WS: weighted sum; 1: one schedule; MP, noLS, S as in Table 5), HV (mean of the three instance means) and carbon reduction vs FCFS-Nearest (%, range over sizes) with mean delay (h).\n')
P('| Method | Space | HV | Knee | Min-carbon |\n|:--|:--|:--|:--|:--|')
for a in ov + ['Greedy-Carbon-ST', 'Greedy-Carbon-S']:
    g = a.startswith('Greedy')
    hvs = None if g else [hv[N][a] for N in N3]
    kk = '–' if g else f"{rng([red(T6[N][a]['knee'][0], fc[N][0]) for N in N3], '{:.0f}')} ({rng([T6[N][a]['knee'][2] for N in N3], '{:.1f}')})"
    src = (lambda N: T6[N][a]) if g else (lambda N: T6[N][a]['mincarb'])
    mm = f"{rng([red(src(N)[0], fc[N][0]) for N in N3], '{:.0f}')} ({rng([src(N)[2] for N in N3], '{:.1f}')})"
    P(f"| {AB.get(a, a.replace('Greedy-Carbon-', 'GC-'))} | {code.get(a, 'ST/PF')} | {'–' if g else b(f'{m(hvs):.3f}', a == 'CA-MOACS')} | {kk} | {b(mm, a == 'CA-MOACS')} |")
P('')

# ================================================================ 6.11 threats
P('### 6.11 Threats to validity\n')
P("- **Data.** CI, prices and jobs are measured, but the CI forecasts are synthetic perturbations of the actual series, as measured historical forecasts are not freely available (forecasters such as CarbonCast [@carboncast] would give realistic errors); the western-India series is estimated; emissions are location-based averages, not marginal; wholesale prices stand in for contract prices, with negative prices floored at zero; server power and PUE are representative values; and user locations, deadlines and latency classes are synthetic, with 2020 jobs replayed on 2024 grids.")
P(f"- **Horizon.** Main-experiment tasks may finish on an otherwise idle second day; with arrivals on both days the day-1 knee savings fall to {rng(ck1, '{:.0f}', '%')} (Section 6.9), and even there a third day is lightly used, so a rolling-horizon, online evaluation is still needed.")
P("- **Design and baselines.** The shared pheromone model was adopted after the first, multi-pheromone design had been compared with MACS and P-ACO on the main instances, the 18 instances of Section 6.5 and the tuning instance, so these instances informed the design; the seasonal windows and two-day instances did not. P-ACO was re-implemented within the CA-MOACS framework, and the code of all variants is released. Sections 6.1–6.4 compare tuned CA-MOACS with default NSGA-II and MOEA/D; Section 6.5 compares tuned settings for all.")
P("- **Experimental design.** Tuning and test instances share one trace day and CI window, so they are not fully independent; run times come from unoptimised Python and are compared only within one batch.")
P('- **Model.** Units are homogeneous within a site; idle power, consolidation, cooling dynamics and embodied emissions are not modelled; network energy and RTT use distance-based models; and the evaluation uses a stand-alone simulator rather than CloudSim [@cloudsim] or a production system such as Borg [@borg].\n')

# ================================================================ 7
mcg = [T11[f'{N}|None']['gap_mean'] for N in N3]
P('## 7. Conclusion and Future Work\n')
P(f"This paper formulated carbon-aware geo-distributed scheduling as a tri-objective problem with joint site and start-slot decisions and proposed CA-MOACS, which builds capacity-feasible schedules with forecast-aware heuristics weighted differently by each ant, learns with the shared MACS pheromone model and refines a seeded Pareto archive with carbon-aware local search. With measured 2024 CI and prices and Alibaba jobs, CA-MOACS gave significantly better fronts than NSGA-II, MOEA/D and a weighted-sum ACS on every main instance and than NSGA-II and MOEA/D in every season, beat tuned NSGA-II, MOEA/D, a memetic NSGA-II and P-ACO on all 18 instances of Section 6.5, and stayed ahead at equal run time on the main instances, and its knee schedules cut emissions by {rng([red(kn[N][0], fc[N][0]) for N in N3], '{:.0f}', '%')} and cost by {rng([red(kn[N][1], fc[N][1]) for N in N3], '{:.0f}', '%')} relative to nearest-site scheduling at {rng([kn[N][2] for N in N3], '{:.1f}', ' h')} mean delay. These savings are optimistic: with arrivals on both days the knee saves {rng(ck1, '{:.0f}', '%')} for the first day's jobs, and job attributes and forecasts are partly synthetic. Its minimum-carbon schedules remain {rng(mcg, '{:.0f}', '%')} above the exact optimum on average and 37–66% above the best MILP solution under a one-hour delay budget, a gap that a larger budget did not close.\n")
P("For practitioners, spatial and temporal shifting are complementary (without deferral the lowest attainable emissions rise more than 2.5-fold), and the first hour of flexibility delivers most of the benefit. Future work will use measured day-ahead forecasts and marginal emissions, evaluate CA-MOACS online on a rolling horizon with real user locations and deadlines, extend it to heterogeneous accelerators, water use and embodied emissions, combine it with an exact solver in a matheuristic, and provide a compiled, parallel implementation.\n")
P('## Declarations\n\n(placeholder)\n')
open(_HERE / 'sections_6_7.md', 'w').write('\n'.join(out))
print('written', len('\n'.join(out).split()), 'words')
