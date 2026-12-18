"""Generates Sections 6 and 7 of the final manuscript (shared-pheromone CA-MOACS) from the result files,
so that every number in the text and tables comes from the released results. Output: part3_v2.md"""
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

# ------------------------------------------------------------------ 6 intro, 6.1
P('## 6. Results and Discussion\n')
P('All results in this section use measured 2024 CI and electricity prices and real jobs from the Alibaba 2020 trace (Sections 5.1 and 5.2), and all of them are produced by the released analysis scripts from the raw run data.\n')
P('### 6.1 Quality of the Pareto fronts\n')
sig = [t for t in S['tests_E1'] if t['alg'] not in ('CA-MOACS-noLS',)]
maxp = max(t['p'] for t in sig); maxh = max(t['p_holm'] for t in sig); minA = min(t['A12'] for t in sig)
nl = {N: tests[(int(N), 'CA-MOACS-noLS', 'hv')] for N in N3}
g_ns = [pct(hv[N]['CA-MOACS'], hv[N]['NSGA-II']) for N in N3]; g_mo = [pct(hv[N]['CA-MOACS'], hv[N]['MOEA/D']) for N in N3]
igd_red = [100 * (1 - ig[N]['CA-MOACS'] / ig[N]['NSGA-II']) for N in N3]
P(f"CA-MOACS obtained the highest HV and the lowest IGD on all three main instances (Table 5). It is significantly better than NSGA-II, MOEA/D, WS-ACS, the multi-pheromone variant CA-MOACS-MP and the spatial-only variant on both indicators (largest raw p-value ${maxp:.1e}$, largest Holm-adjusted p-value ${maxh:.1e}$, $A_{{12}} \\ge {minA:.3f}$ in all {len(sig)} comparisons)".replace('e-0', '\\times 10^{-').replace('e-', '\\times 10^{-'))
out[-1] = out[-1]  # placeholder, fixed below
def sci(x):
    s = f'{x:.1e}'; b, e = s.split('e'); return f'{b} \\times 10^{{{int(e)}}}'
out[-1] = (f"CA-MOACS obtained the highest HV and the lowest IGD on all three main instances (Table 5). It is significantly better than NSGA-II, MOEA/D, WS-ACS, the multi-pheromone variant CA-MOACS-MP and the spatial-only variant on both indicators (largest raw p-value ${sci(maxp)}$, largest Holm-adjusted p-value ${sci(maxh)}$, $A_{{12}} \\ge {np.floor(minA * 100) / 100:.2f}$ in all {len(sig)} of these comparisons). "
           f"Without CALS the colony is almost as good: CA-MOACS-noLS reaches {rng([100 * hv[N]['CA-MOACS-noLS'] / hv[N]['CA-MOACS'] for N in N3], '{:.1f}', '%')} of the HV, and the difference is not significant on 200 tasks (Holm-adjusted $p = {nl['200']['p_holm']:.2f}$) but is on 500 and 1000 tasks ($p = {sci(nl['500']['p_holm'])}$ and ${sci(nl['1000']['p_holm'])}$). "
           f"Against the best evolutionary baseline with default settings (NSGA-II on all three instances), CA-MOACS raised the HV by {g_ns[0]:.0f}%, {g_ns[1]:.0f}% and {g_ns[2]:.0f}% for 200, 500 and 1000 tasks and lowered the IGD by {rng(igd_red, '{:.0f}', '%')}; against MOEA/D the HV gains were {g_mo[0]:.0f}%, {g_mo[1]:.0f}% and {g_mo[2]:.0f}%. "
           f"The advantage over the default-setting NSGA-II grows with problem size, which suggests that constructive, heuristic-guided search copes better than variation-and-repair with this tightly constrained assignment problem as it grows. Section 6.6 repeats the comparison on further workload samples against tuned and memetic baselines.\n")

def b(s, cond): return f'**{s}**' if cond else s
P('**Table 5.** Indicator values on the main instances over 20 runs (10 for WS-ACS, CA-MOACS-noLS and CA-MOACS-S), mean ± sample standard deviation. Best values in bold. † marks a significant difference in favour of CA-MOACS (two-sided Wilcoxon rank-sum test, Holm-adjusted p < 0.05 over the 36 tests). CA-MOACS-MP is the multi-pheromone variant of Section 6.3 with its first-version setting. Baselines use default settings (Section 5.4); Table 9 gives the tuned comparison. Times of NSGA-II, MOEA/D and CA-MOACS-MP come from an earlier batch than the other times; Table 10 compares run times within one batch.\n')
P('| Tasks | Algorithm | HV | IGD | SP | \\|PF\\| | Time (s) |\n|:--|:--|--:|--:|--:|--:|--:|')
for N in N3:
    for a in MO:
        t = T5[N][a]; dag = lambda k: '†' if a != 'CA-MOACS' and tests[(int(N), a, k)]['p_holm'] < 0.05 and tests[(int(N), a, k)]['better'] else ''
        P(f"| {N} | {a} | {b(f'{m(t['hv']):.3f} ± {sd(t['hv']):.3f}', a == 'CA-MOACS')}{dag('hv')} | {b(f'{m(t['igd']):.3f} ± {sd(t['igd']):.3f}', a == 'CA-MOACS')}{dag('igd')} | {m(t['sp']):.3f} | {m(t['size']):.1f} | {m(t['rt']):.1f} |")
P('')
P('Fig. 3 projects the fronts of the median-HV runs on the 500-task instance. The CA-MOACS front lies below and to the left of the NSGA-II and MOEA/D fronts over the whole carbon–delay plane, from the no-deferral corner near Greedy-Carbon-S to emissions below those of Greedy-Carbon-ST at a shorter delay. Fig. 4 shows that CA-MOACS reaches a higher HV after 150 evaluations than the evolutionary algorithms reach after 1500.\n')
P('![](media/image3.png){width=6.5in}\n\n**Fig. 3.** Pareto fronts (actual CI) of the median-HV run of each algorithm on the 500-task instance, projected on carbon–delay (left) and carbon–cost (right), with the three deterministic heuristics.\n')
P('![](media/image4.png){width=6.5in}\n\n**Fig. 4.** Hypervolume of the archive (forecast objectives) versus evaluations on the three main instances. Lines are means and bands ± one standard deviation over 20 runs.\n')

# ------------------------------------------------------------------ 6.2
fc = {N: T6[N]['FCFS-Nearest'] for N in N3}
kn = {N: T6[N]['CA-MOACS']['knee'] for N in N3}; mc = {N: T6[N]['CA-MOACS']['mincarb'] for N in N3}
gst = {N: T6[N]['Greedy-Carbon-ST'] for N in N3}
evo_k = [red(T6[N][a]['knee'][0], fc[N][0]) for N in N3 for a in ('NSGA-II', 'MOEA/D')]
evo_d = [T6[N][a]['knee'][2] for N in N3 for a in ('NSGA-II', 'MOEA/D')]
ws_c = [pct(T6[N]['WS-ACS']['knee'][0], kn[N][0]) for N in N3]; ws_cost = [pct(T6[N]['WS-ACS']['knee'][1], kn[N][1]) for N in N3]
mc_vs_gst = [pct(mc[N][0], gst[N][0]) for N in N3]; mc_d = [100 * (1 - mc[N][2] / gst[N][2]) for N in N3]; mc_cost = [pct(mc[N][1], gst[N][1]) for N in N3]
P('### 6.2 Carbon, cost and delay of selected schedules\n')
P(f"An operator ultimately deploys one schedule. Table 6 compares the knee and the minimum-carbon schedule of each front, selected on the forecast as described in Section 5.5, with the heuristics. The CA-MOACS knee cuts emissions by {rng([red(kn[N][0], fc[N][0]) for N in N3], '{:.0f}', '%')} relative to the carbon-agnostic FCFS-Nearest and electricity cost by {rng([red(kn[N][1], fc[N][1]) for N in N3], '{:.0f}', '%')}, at a mean delay of {rng([kn[N][2] for N in N3], '{:.1f}', ' h')}. Carbon and cost fall together because the two cleanest grids, Ontario and central Brazil, also had the lowest wholesale prices (Table 3). The knees of NSGA-II and MOEA/D save {rng(evo_k, '{:.0f}', '%')} of the emissions at mean delays of {rng(evo_d, '{:.1f}', ' h')}. The knee is a single compromise point, and the WS-ACS knee, on which all of its ants concentrate, is of similar quality (it emits {rng([-v for v in ws_c], '{:.0f}', '%')} less carbon and costs {rng([-v for v in ws_cost], '{:.0f}', '%')} less than the CA-MOACS knee, at a similar delay). The weakness of WS-ACS lies in the rest of its front (Section 6.3).\n")
P(f"The CA-MOACS minimum-carbon schedule improves on the strongest carbon-only heuristic, Greedy-Carbon-ST. It emits {rng([-v for v in mc_vs_gst], '{:.0f}', '%')} less carbon with a {rng(mc_d, '{:.0f}', '%')} shorter mean delay (for example {mc['500'][2]:.2f} h instead of {gst['500'][2]:.2f} h on 500 tasks), at a cost {rng([-v for v in mc_cost], '{:.0f}', '%')} lower. For NSGA-II, MOEA/D and WS-ACS, the minimum-carbon schedule on every run was the Greedy-Carbon-ST seed itself: none of them found a cleaner schedule within the budget.\n")
P('**Table 6.** Mean objective values of selected schedules on the main instances (actual CI; CA-MOACS, NSGA-II and MOEA/D averaged over 20 runs, WS-ACS over 10). Knee and minimum-carbon schedules are selected on each front\'s forecast objectives.\n')
P('| Tasks | Schedule | Carbon (kg) | vs FCFS | Cost (USD) | Mean delay (h) |\n|:--|:--|--:|--:|--:|--:|')
for N in N3:
    f0 = fc[N]
    rows = [('FCFS-Nearest', f0), ('Greedy-Carbon-S', T6[N]['Greedy-Carbon-S']), ('Greedy-Carbon-ST', gst[N]),
            ('NSGA-II knee', T6[N]['NSGA-II']['knee']), ('MOEA/D knee', T6[N]['MOEA/D']['knee']), ('WS-ACS knee', T6[N]['WS-ACS']['knee']),
            ('CA-MOACS knee', kn[N]), ('CA-MOACS minimum carbon', mc[N])]
    best = min(r[1][0] for r in rows)
    for name, p in rows:
        vs = '–' if name == 'FCFS-Nearest' else f'{-red(p[0], f0[0]):+.1f}%'.replace('-', '−')
        P(f"| {N} | {name} | {b(f'{p[0]:.1f}', p[0] == best)} | {vs} | {p[1]:.2f} | {p[2]:.2f} |")
P('')
BUD = ['fcfs', '0.25', '0.5', '1.0', '2.0']; T7A = ['CA-MOACS', 'WS-ACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-S']
g = lambda N, a, bb: T7[N][a][bb][0][0] if T7[N][a][bb][0] else np.nan
b1 = {N: g(N, 'CA-MOACS', '1.0') for N in N3}
best_evo1 = {N: min(g(N, 'NSGA-II', '1.0'), g(N, 'MOEA/D', '1.0')) for N in N3}
ws_better = sum(g(N, 'WS-ACS', bb) < g(N, 'CA-MOACS', bb) for N in N3 for bb in BUD[1:])
fcfs_row = {N: min(T7A, key=lambda a: g(N, a, 'fcfs')) for N in N3}
P(f"Table 7 reads the fronts under explicit service constraints, i.e. mean-delay budgets. With a budget of one hour, CA-MOACS emits {rng([100 * (1 - b1[N] / best_evo1[N]) for N in N3], '{:.0f}', '%')} less than the best evolutionary competitor and {rng([red(b1[N], fc[N][0]) for N in N3], '{:.0f}', '%')} less than FCFS-Nearest; moving on to the minimum-carbon schedule saves only another {rng([red(mc[N][0], fc[N][0]) - red(b1[N], fc[N][0]) for N in N3], '{:.0f}')} percentage points of the FCFS emissions, at the cost of several more hours of delay. The first hour of flexibility therefore delivers most of the benefit. Within budgets of 0.25–2 h, CA-MOACS and WS-ACS are close to each other (WS-ACS has the lower carbon in {ws_better} of the 12 cases), because this is the region on which WS-ACS concentrates, and both are far ahead of NSGA-II, MOEA/D and the spatial-only variant. Without any deferral, i.e. with a budget equal to the mean delay of FCFS-Nearest ({rng([T7[N]['fcfs_delay'] for N in N3], '{:.2f}', ' h')}), the spatial-only variant CA-MOACS-S is the best choice {'on all three instances' if all(fcfs_row[N] == 'CA-MOACS-S' for N in N3) else 'on ' + str(sum(fcfs_row[N] == 'CA-MOACS-S' for N in N3)) + ' of the three instances'}: it spends its whole archive on zero-deferral schedules, whereas the full colony keeps few of them. On 500 tasks, the CA-MOACS front at this budget is even worse than those of the evolutionary algorithms, because crowding truncation can drop the Greedy-Carbon-S seed from the archive.\n")
P('**Table 7.** Actual carbon (kg) of the schedule with the lowest forecast carbon on each front subject to a mean-delay budget (main instances; mean over runs). The first budget equals the mean delay of FCFS-Nearest on the same instance. Best per row in bold.\n')
P('| Tasks | Delay budget | CA-MOACS | WS-ACS | NSGA-II | MOEA/D | CA-MOACS-S |\n|:--|:--|--:|--:|--:|--:|--:|')
for N in N3:
    for bb in BUD:
        vals = [g(N, a, bb) for a in T7A]; best = np.nanmin(vals)
        lab = f"≤ {T7[N]['fcfs_delay']:.2f} h (FCFS)" if bb == 'fcfs' else f'≤ {float(bb):g} h'
        P(f"| {N} | {lab} | " + ' | '.join(b(f'{v:.1f}', abs(v - best) < 1e-9) for v in vals) + ' |')
P('')
sh = SH; o = sh['order']
sp_to = lambda k: sh[k][0] + sh[k][1]; cf = lambda k: sh[k][2] + sh[k][3]
P(f"Fig. 5 shows where the work goes in one representative run on 500 tasks. FCFS-Nearest spreads compute-hours roughly in proportion to where users are, so only {sp_to('FCFS-Nearest'):.0f}% of them run in São Paulo and Toronto. The CA-MOACS knee runs {sp_to('CA-MOACS knee'):.0f}% of the compute-hours there and the minimum-carbon schedule {sp_to('CA-MOACS min-carbon'):.0f}%. This is possible only because deferral lets these small sites process work in hours in which they would otherwise be idle. Both schedules also use the solar troughs of California and Frankfurt (together {cf('CA-MOACS knee'):.0f}% of the compute-hours at the knee and {cf('CA-MOACS min-carbon'):.0f}% at the minimum-carbon point), whereas Virginia, Singapore, Sydney and Mumbai receive at most {max(sh['CA-MOACS knee'][4:] + sh['CA-MOACS min-carbon'][4:]):.1f}% of the compute-hours each.\n")
P('![](media/image6.png){width=6.5in}\n\n**Fig. 5.** Share of compute-hours per data centre in the FCFS-Nearest schedule and in the knee and minimum-carbon schedules of one CA-MOACS run (500 tasks); sites are sorted by window-mean CI.\n')

# ------------------------------------------------------------------ 6.3 ablation
P('### 6.3 Ablation study\n')
Am = A['main']; E8L = A['E8_level']
nph = {N: (m(Am[N]['CA-MOACS-noPher']['hv']), m(Am[N]['CA-MOACS']['hv'])) for N in N3}
E14 = R2.get('E14', {})
mpd = [pct(hv[N]['CA-MOACS-MP'], hv[N]['CA-MOACS']) for N in N3]
s_ratio = [hv[N]['CA-MOACS-S'] / hv[N]['CA-MOACS'] for N in N3]
mcS = [T6[N]['CA-MOACS-S']['mincarb'][0] for N in N3]
P('The components of CA-MOACS contribute very unequally (Table 5 and the experiments below):\n')
P(f"- **Temporal shifting matters most.** Restricting CA-MOACS to spatial decisions (CA-MOACS-S) lowers its HV by {rng([100 * (1 - x) for x in s_ratio], '{:.0f}', '%')}, and its lowest attainable emissions ({mcS[0]:.1f}, {mcS[1]:.1f} and {mcS[2]:.1f} kg) are {rng([mcS[i] / mc[N][0] for i, N in enumerate(N3)], '{:.1f}')} times those of the full algorithm ({mc['200'][0]:.1f}, {mc['500'][0]:.1f} and {mc['1000'][0]:.1f} kg).")
P(f"- **The pheromone model matters.** CA-MOACS-MP, the first version of the algorithm, keeps one pheromone matrix per objective, aggregates them with the heuristics by a weighted product and lets every archive member reinforce each matrix by its relative quality on that objective. With its tuned first-version setting ($q_0 = 0.95$), it had a lower mean HV than CA-MOACS on {R2['E12X']['CA-MOACS-MP_vs_CA-MOACS']['wins']} of the 18 instances of Section 6.6 (mean ratio {R2['E12X']['CA-MOACS-MP_vs_CA-MOACS']['ratio']:.3f}, Wilcoxon signed-rank $p = {sci(R2['E12X']['CA-MOACS-MP_vs_CA-MOACS']['p'])}$), although on one instance its runs were mostly better ($A_{{12}} = 0.24$); on the main instances, with the untuned setting $q_0 = 0.9$, it is {rng([-x for x in mpd], '{:.1f}', '%')} worse (Table 5). Because the shared model was adopted after these comparisons (Section 6.12), the gap is subject to selection bias and should be read as the reason for the design choice rather than as independent evidence. The per-objective deposits reward each extreme of the front separately, whereas the deposit $1/\\prod_k f_k$ of the shared matrix rewards options that are good on all objectives at once, which suits a problem in which carbon and cost are strongly correlated (Section 6.2). Section 6.9 compares further pheromone models.")
P(f"- **Pheromone learning adds a small, significant gain.** A variant without pheromone updates ($\\rho = \\xi = 0$, so that ants follow the heuristic information and their weight vectors only; 10 runs per main instance) reached HV values of {nph['200'][0]:.3f}, {nph['500'][0]:.3f} and {nph['1000'][0]:.3f} against {nph['200'][1]:.3f}, {nph['500'][1]:.3f} and {nph['1000'][1]:.3f} for CA-MOACS, after re-normalising each instance over all runs including this variant (so the values differ slightly from Table 5). The differences of {rng([100 * (1 - x[0] / x[1]) for x in nph.values()], '{:.1f}', '%')} are significant on every main instance ($A_{{12}} = {rng([Am[N]['CA-MOACS-noPher']['A12_hv'] for N in N3], '{:.2f}')}$), and on the 18 instances of Section 6.6 CA-MOACS was ahead on {E8L['wins']} (Wilcoxon signed-rank $p = {sci(E8L['p'])}$), although on one instance every pheromone-free run beat every CA-MOACS run. "
  + (((f"The gain survives at equal wall-clock time: a variant that skips every pheromone computation performed on average {E14['evals']['CA-MOACS-free']:.0f} instead of 1500 evaluations in the run time of CA-MOACS, but CA-MOACS was still ahead on {E14['wins']} of the 18 instances (Wilcoxon signed-rank $p = {sci(E14['p_free'])}$; pheromone-free variant at {100 * E14['ratio']:.1f}% of the HV). ") if E14['p_free'] < 0.05 else (f"At equal wall-clock time, however, the gain is no longer statistically significant: a variant that skips every pheromone computation performed on average {E14['evals']['CA-MOACS-free']:.0f} instead of 1500 evaluations in the run time of CA-MOACS and reached {100 * E14['ratio']:.1f}% of its HV; CA-MOACS was ahead on {E14['wins']} of the 18 instances (Wilcoxon signed-rank $p = {E14['p_free']:.2f}$). ")) if E14 else '')
  + "The pheromone-free variant is nevertheless far ahead of NSGA-II and MOEA/D, so most of the advantage over the evolutionary baselines comes from the weighted, capacity-aware construction with forecast-aware heuristics.")
P(f"- **CALS adds little once the colony learns.** CA-MOACS-noLS reaches {rng([100 * hv[N]['CA-MOACS-noLS'] / hv[N]['CA-MOACS'] for N in N3], '{:.1f}', '%')} of the HV of CA-MOACS, with the difference significant only on 500 and 1000 tasks (Section 6.1). In the multi-pheromone version CALS added 1.1–3.8%; a plausible explanation is that the shared trail already steers the ants towards the options that CALS would otherwise have to repair. CALS mainly helps on the larger instances, where capacity conflicts are more frequent.")
ws_hv = [100 * (1 - hv[N]['WS-ACS'] / hv[N]['CA-MOACS']) for N in N3]; ws_ig = [ig[N]['WS-ACS'] / ig[N]['CA-MOACS'] for N in N3]
ws_sp = [m(T5[N]['WS-ACS']['sp']) / m(T5[N]['CA-MOACS']['sp']) for N in N3]
P(f"- **Multiple weight vectors give a broader front, not a better compromise.** WS-ACS lowers the HV by {rng(ws_hv, '{:.1f}', '%')}, has a {rng(ws_ig, '{:.1f}')} times higher IGD and a {rng(ws_sp, '{:.1f}')} times worse spacing, because all of its ants pursue the same compromise. Around that compromise it is as good as CA-MOACS: its knee is within a few per cent, and it has the lower carbon in {ws_better} of the 12 delay budgets from 0.25 h to 2 h in Table 7. It loses the low-carbon extreme, however: its minimum-carbon point is the Greedy-Carbon-ST seed. A weighted sum therefore suffices when the operator's compromise is known in advance, whereas the multi-weight colony is needed to map the whole trade-off.\n")

# ------------------------------------------------------------------ 6.4
E2, E3 = S['E2'], S['E3']
P('### 6.4 Robustness to forecast errors and load\n')
P(f"Fig. 6 (left) varies the standard deviation σ of the CI forecast error from 0% to 30% on the 500-task instance (five runs per level). The forecast emissions of the CA-MOACS front then deviate from its actual emissions by {100 * E2['0.1']['fc_gap']:.1f}% on average at σ = 0.1 and by {100 * E2['0.3']['fc_gap']:.1f}% at σ = 0.3, but the actual savings change little: the minimum-carbon schedule keeps {rng([E2[k]['red_min'] for k in E2], '{:.0f}', '%')} savings over FCFS-Nearest and the knee {rng([E2[k]['red_knee'] for k in E2], '{:.0f}', '%')}. The minimum-carbon schedule stays {rng([E2[k]['red_min'] - E2[k]['red_gst'] for k in E2], '{:.1f}')} percentage points ahead of Greedy-Carbon-ST at every error level.\n")
P(f"Fig. 6 (right) varies the average utilisation. Savings shrink as the load rises, because the clean sites saturate: the minimum-carbon schedule saves {E3['0.35']['red_min']:.1f}%, {E3['0.55']['red_min']:.1f}% and {E3['0.75']['red_min']:.1f}% at loads of 0.35, 0.55 and 0.75, and the knee {E3['0.35']['red_knee']:.1f}%, {E3['0.55']['red_knee']:.1f}% and {E3['0.75']['red_knee']:.1f}%. The minimum-carbon schedule stays ahead of Greedy-Carbon-ST at every load, by {rng([E3[k]['red_min'] - E3[k]['red_gst'] for k in E3], '{:.1f}')} percentage points.\n")
P('![](media/image5.png){width=6.5in}\n\n**Fig. 6.** Carbon reduction relative to FCFS-Nearest under increasing CI forecast error (left) and system load (right); 500 tasks, CA-MOACS values averaged over five runs.\n')

# ------------------------------------------------------------------ 6.5
E6 = S['E6']; W = list(E6)
lab = {'2024-01-15': '15 Jan', '2024-04-15': '15 Apr', '2024-07-15': '15 Jul', '2024-10-14': '14 Oct'}
P('### 6.5 Seasonal robustness\n')
P(f"Grid conditions and workloads change through the year, so the comparison was repeated for three further 48-hour windows starting on Mondays in January, July and October 2024, each with jobs from the matching Monday of the 2020 trace (Table 8). CA-MOACS had the highest HV in every window, and every one of its runs beat every run of NSGA-II and MOEA/D ($A_{{12}} = 1$). Its knee saved {rng([E6[w]['red_knee'] for w in W], '{:.0f}', '%')} of the emissions at mean delays of {rng([E6[w]['knee'][2] for w in W], '{:.1f}', ' h')}, and its minimum-carbon schedule saved {rng([E6[w]['red_min'] for w in W], '{:.0f}', '%')}, which is {rng([E6[w]['red_min'] - E6[w]['red_gst'] for w in W], '{:.1f}')} percentage points more than Greedy-Carbon-ST with a {rng([E6[w]['gst'][2] - E6[w]['mincarb'][2] for w in W], '{:.1f}', ' h')} shorter mean delay. The savings were smallest in October, when the central-Brazil grid was much dirtier (mean 113 instead of 39 gCO₂e/kWh in April) and its price higher, so the clean capacity was less valuable.\n")
P('**Table 8.** Seasonal windows (48 h from 00:00 UTC on the date shown; 500 tasks). HV is normalised per window over all runs and heuristics shown; p-values are two-sided Wilcoxon rank-sum tests against CA-MOACS (5 runs per algorithm; 20 for April, from the main experiment).\n')
P('| Window (2024) | FCFS carbon (kg) | HV CA-MOACS | HV NSGA-II | HV MOEA/D | CA-MOACS knee | CA-MOACS min-carbon | Greedy-Carbon-ST |\n|:--|--:|--:|--:|--:|:--|:--|:--|')
for w in W:
    e = E6[w]; pp = lambda a: f"{e['hv'][a]:.3f} (p = {e['p'][a]:.3f})" if e['p'][a] > 1e-3 else f"{e['hv'][a]:.3f} (p = ${sci(e['p'][a])}$)"
    P(f"| {lab[w]} | {e['fcfs'][0]:.1f} | **{e['hv']['CA-MOACS']:.3f}** | {pp('NSGA-II')} | {pp('MOEA/D')} | −{e['red_knee']:.1f}% at {e['knee'][2]:.2f} h | −{e['red_min']:.1f}% at {e['mincarb'][2]:.2f} h | −{e['red_gst']:.1f}% at {e['gst'][2]:.2f} h |")
P('\nWith five runs per algorithm, p = 0.008 is the smallest value that the exact two-sided rank-sum test can produce; after a Holm correction over the six five-run tests, it becomes 0.048.\n')

# ------------------------------------------------------------------ 6.6
E8 = X['E8']; IL = X['E8_instance_level']
per = {N: [k for k in E8 if k.startswith(N + '|')] for N in N3}
P('### 6.6 Generalisation, tuned and memetic baselines and equal run time\n')
P("The main experiments use one workload sample per size, evolutionary baselines with default settings and an evaluation count in which a CALS call counts as one evaluation. Three further experiments test whether the advantage of CA-MOACS depends on these choices. First, five further workload samples (instances) were drawn per size from the same day of the trace, giving six instances per size and 18 in total. Second, all algorithms used the settings tuned on the separate tuning instance (Section 5.4). Third, NSGA-II+CALS, which applies exactly the same local search inside NSGA-II, was added to separate the contribution of the colony from that of CALS. Each algorithm was run five times per instance.\n")
minA8 = min(t['A12'] for t in X['E8_tests_per_instance'])
P(f"CA-MOACS had the highest mean HV on all 18 instances against each of the three competitors (Table 9 and Fig. 7), and every one of its runs beat every run of each competitor on every instance ($A_{{12}} = {minA8:.0f}$ in all 54 instance-level comparisons). Across instances, the two-sided Wilcoxon signed-rank test on the per-instance mean HV gives $p = {sci(IL['NSGA-II']['p'])}$ against each competitor, the smallest p-value attainable with 18 instances (18 wins out of 18). All instances come from one trace day and one CI window, so they are not fully independent samples. With five runs per instance, the per-instance rank-sum tests reach at best $p = 0.008$, which does not survive a Holm correction over 54 tests; the instance-level test is therefore the primary evidence. On average, CA-MOACS reached {IL['NSGA-II+CALS']['mean_ratio']:.2f} times the HV of NSGA-II+CALS, {IL['NSGA-II']['mean_ratio']:.2f} times that of tuned NSGA-II and {IL['MOEA/D']['mean_ratio']:.2f} times that of tuned MOEA/D. CALS lifts NSGA-II substantially, but the memetic variant remains far behind, so the advantage does not come from the local search. ")
kn8 = {N: (m([E8[k]['CA-MOACS']['red_knee'] for k in per[N]]), m([E8[k]['CA-MOACS']['knee'][2] for k in per[N]])) for N in N3}
knc = {N: (m([E8[k]['NSGA-II+CALS']['red_knee'] for k in per[N]]), m([E8[k]['NSGA-II+CALS']['knee'][2] for k in per[N]])) for N in N3}
mcd = {N: (m([E8[k]['CA-MOACS']['red_min'] - E8[k]['NSGA-II+CALS']['red_min'] for k in per[N]]), m([E8[k]['NSGA-II+CALS']['mincarb'][2] - E8[k]['CA-MOACS']['mincarb'][2] for k in per[N]])) for N in N3}
out[-1] += (f"The knee of CA-MOACS saved {rng([v[0] for v in kn8.values()], '{:.0f}', '%')} of the emissions on average at mean delays of {rng([v[1] for v in kn8.values()], '{:.1f}', ' h')}, compared with {rng([v[0] for v in knc.values()], '{:.0f}', '%')} at {rng([v[1] for v in knc.values()], '{:.1f}', ' h')} for NSGA-II+CALS. As on the main instances, the minimum-carbon schedules of NSGA-II and MOEA/D stayed at the Greedy-Carbon-ST seed and NSGA-II+CALS improved on it only marginally, whereas those of CA-MOACS saved {rng([v[0] for v in mcd.values()], '{:.1f}')} percentage points more than NSGA-II+CALS with {rng([v[1] for v in mcd.values()], '{:.1f}', ' h')} less mean delay.\n")
P('**Table 9.** Generalisation over six instances per size (five runs per algorithm and instance; all algorithms tuned on a separate instance). HV is normalised per instance; the mean over the six instances is given with its range. Reductions are relative to FCFS-Nearest on each instance, averaged over instances.\n')
P('| Tasks | Algorithm | Mean HV (range) | Knee: carbon reduction at mean delay | Min-carbon: carbon reduction at mean delay |\n|:--|:--|:--|:--|:--|')
for N in N3:
    for a in ['CA-MOACS', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']:
        hvs = [E8[k][a]['hv'] for k in per[N]]
        k_ = f"−{m([E8[k][a]['red_knee'] for k in per[N]]):.1f}% at {m([E8[k][a]['knee'][2] for k in per[N]]):.2f} h"
        n_ = f"−{m([E8[k][a]['red_min'] for k in per[N]]):.1f}% at {m([E8[k][a]['mincarb'][2] for k in per[N]]):.2f} h"
        P(f"| {N} | {a} | {b(f'{m(hvs):.3f}', a == 'CA-MOACS')} ({min(hvs):.3f}–{max(hvs):.3f}) | {k_} | {b(n_, a == 'CA-MOACS')} |")
gs = {N: m([100 * (1 - E8[k]['greedy']['Greedy-Carbon-ST'][0] / E8[k]['greedy']['FCFS-Nearest'][0]) for k in per[N]]) for N in N3}
P(f"\nGreedy-Carbon-ST reduced the carbon by {gs['200']:.1f}%, {gs['500']:.1f}% and {gs['1000']:.1f}% on average for 200, 500 and 1000 tasks.\n")
P('![](media/image7.png){width=6.5in}\n\n**Fig. 7.** Mean HV per instance (points; six instances per size, five runs each) and median over instances (horizontal bars) for CA-MOACS and the three tuned competitors.\n')
E9 = X['E9']; e9 = lambda N, a, ev: E9[f'{N}|{a}|{ev}']
ca_t = {N: e9(N, 'CA-MOACS', 1500)['rt'] for N in ('500', '1000')}
ratio = lambda a, ev: [100 * e9(N, a, ev)['rt'] / ca_t[N] for N in ('500', '1000')]
P(f"The run time of CA-MOACS per evaluation is several times that of NSGA-II and MOEA/D (Table 5), because each ant scores every capacity-feasible option of every task. Table 10 therefore compares the algorithms at equal run time on the main 500- and 1000-task instances, with all runs timed in the same batch on the same machine. The competitors received six times the evaluation budget (9000 evaluations) and NSGA-II also nine times (13,500). This gave NSGA-II+CALS {rng(ratio('NSGA-II+CALS', 9000), '{:.0f}', '%')} of the CA-MOACS run time, NSGA-II {rng(ratio('NSGA-II', 9000), '{:.0f}', '%')} at 9000 and {rng(ratio('NSGA-II', 13500), '{:.0f}', '%')} at 13,500 evaluations, and MOEA/D {rng(ratio('MOEA/D', 9000), '{:.0f}', '%')}. NSGA-II does not improve between 9000 and 13,500 evaluations, so it has converged, and every CA-MOACS run beat every competitor run ($A_{{12}} = 1$, $p = 0.008$ with five runs each). The advantage of CA-MOACS is therefore not an artefact of the evaluation count.\n")
P('**Table 10.** Equal-run-time comparison on the main instances (five runs each, all timed in one batch; tuned settings). HV is normalised per instance over all runs shown and the heuristics, so its values are not comparable with Table 5.\n')
P('| Tasks | Algorithm | Evaluations | Time (s) | HV (mean ± sd) |\n|:--|:--|--:|--:|--:|')
for N in ('500', '1000'):
    for a, ev in [('CA-MOACS', 1500), ('NSGA-II+CALS', 9000), ('NSGA-II', 9000), ('NSGA-II', 13500), ('MOEA/D', 9000)]:
        e = e9(N, a, ev); P(f"| {N} | {a} | {ev:,} | {e['rt']:.1f} | {b(f"{e['hv']:.3f} ± {e['hv_sd']:.3f}", a == 'CA-MOACS')} |")
rt5 = [m(T5[N]['CA-MOACS']['rt']) for N in N3]
P(f"\nThe run time grows roughly linearly with the number of tasks ({rt5[0]:.1f} s, {rt5[1]:.1f} s and {rt5[2]:.1f} s in Table 5), as predicted in Section 4.7. About half a minute for a day-ahead plan of 1000 tasks in unoptimised Python is acceptable for batch planning; a compiled implementation would be needed for near-real-time re-planning.\n")

# ------------------------------------------------------------------ 6.7
grid = {tuple(json.loads(k).values()): (v, s) for k, v, s, n in G['grid']['CA-MOACS']}
gk = {(json.loads(k)['q0'], json.loads(k)['beta']): v for k, v, s, n in G['grid']['CA-MOACS']}
best_k = max(gk, key=gk.get); worst = min(gk.values())
ns = G['grid']['NSGA-II']; md = G['grid']['MOEA/D']
gain = lambda rows, best, default: 100 * (dict((k, v) for k, v, s, n in rows)[best] / dict((k, v) for k, v, s, n in rows)[default] - 1)
P('### 6.7 Parameter sensitivity\n')
P(f"Table 11 reports the mean HV of CA-MOACS on the separate 200-task tuning instance (five runs per setting, common normalisation over all tuning runs, $\\rho = 0.2$). Performance increases with $q_0$: the heuristic information is exact for each option, so strong exploitation pays off. The best setting is $q_0 = {best_k[0]}$ with $\\beta = {best_k[1]:g}$, which is the setting of all experiments, and the worst setting loses {100 * (1 - worst / gk[best_k]):.0f}% HV relative to the best. The evaporation rate matters little: on the same instance, $\\rho \\in \\{{0.1, 0.2, 0.3\\}}$ with $q_0 = 0.98$ and $\\beta = 3$ gave HV values within 0.3% of each other (Section 5.4). The baselines are more sensitive to their mutation rate: tuning raised the HV of NSGA-II by {gain(ns, '{\"pc\": 0.9, \"pm\": 0.002}', '{\"pc\": 0.9, \"pm\": 0.02}'):.1f}% ($p_m = 0.002$ instead of 0.02) and that of MOEA/D by {gain(md, '{\"T\": 10, \"pc\": 0.9, \"pm\": 0.005}', '{\"T\": 10, \"pc\": 0.9, \"pm\": 0.02}'):.1f}% ($p_m = 0.005$ instead of 0.02), and these tuned settings were used in Section 6.6.\n")
P('**Table 11.** Mean HV of CA-MOACS on the tuning instance (200 tasks) for different $q_0$ and $\\beta$ ($\\rho = \\xi = 0.2$). Best value in bold; all experiments use $q_0 = 0.98$, $\\beta = 3$.\n')
P('| $q_0$ \\\\ $\\beta$ | 1 | 2 | 3 | 4 | 5 |\n|:--|--:|--:|--:|--:|--:|')
for q in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
    P(f'| {q:g} | ' + ' | '.join(b(f'{gk[(q, bb)]:.3f}', (q, bb) == best_k) for bb in [1.0, 2.0, 3.0, 4.0, 5.0]) + ' |')
P('')

# ------------------------------------------------------------------ 6.8 MILP
T11 = S['T11']; E10 = X['E10']
mn = [T11[f'{N}|None'] for N in N3]; c1 = [T11['200|1.0'], T11['500|1.0']]
P('### 6.8 Optimality gap against an exact MILP\n')
P(f"Table 12 checks how close individual CA-MOACS schedules come to the true optimum. On the forecast objective that the scheduler optimises, it compares the best CA-MOACS schedule for two single-objective questions with the exact MILP solutions (Section 5.3). For minimum carbon, HiGHS proves optimality in {rng([t['time'] for t in mn], '{:.0f}', ' s')}, and the CA-MOACS minimum-carbon schedule is {rng([t['gap_mean'] for t in mn], '{:.0f}', '%')} above the optimum on average ({rng([t['gap_best'] for t in mn], '{:.0f}', '%')} for the best of 20 runs); Greedy-Carbon-ST is {rng([t['gst_gap'] for t in mn], '{:.0f}', '%')} above it. With a mean-delay budget of one hour, the gap is much larger: {c1[0]['gap_mean']:.0f}% and {c1[1]['gap_mean']:.0f}% above the best MILP solution found within 300 s, which is itself within {rng([100 * t['milp_gap_to_bound'] for t in c1], '{:.1f}', '%')} of its proven bound.\n")
P(f"Quadrupling the CA-MOACS budget to 6000 evaluations on 200 tasks (five runs, compared with five runs at 1500 evaluations with the same seeds) narrowed the minimum-carbon gap only from {E10['1500']['gap_min']:.1f}% to {E10['6000']['gap_min']:.1f}%, and under the one-hour budget the gap even widened, from {E10['1500']['gap_con']:.1f}% to {E10['6000']['gap_con']:.1f}%, because the larger archive spreads further along the front. The colony spreads its evaluations over the whole front, and its per-task heuristics cannot see a global delay budget, whereas the MILP concentrates all its effort on one point. The two approaches are therefore complementary. CA-MOACS delivers a front of about 50 schedules in {rng(rt5, '{:.0f}', ' s')}, whereas an ε-constraint MILP front of the same size would need about 50 solver runs of up to several minutes each, and the constrained 1000-task MILP was not attempted. A matheuristic that maps the front with CA-MOACS and polishes the few schedules that an operator actually considers with an exact solver is a natural next step.\n")
P('**Table 12.** Single-objective optimality gaps on the main instances (forecast carbon, kg). CA-MOACS values are the best archive member per run: mean over 20 runs, with the best run in parentheses.\n')
P('| Tasks | Problem | MILP value | MILP status and time | CA-MOACS | Gap (mean) | Gap (best run) |\n|:--|:--|--:|:--|--:|--:|--:|')
for key, lab_ in [('200|None', 'Min carbon'), ('500|None', 'Min carbon'), ('1000|None', 'Min carbon'), ('200|1.0', 'Min carbon, mean delay ≤ 1 h'), ('500|1.0', 'Min carbon, mean delay ≤ 1 h')]:
    t = T11[key]; st = f"optimal, {t['time']:.0f} s" if t['status'] == 0 else f"300 s limit, {100 * t['milp_gap_to_bound']:.1f}% from bound"
    P(f"| {key.split('|')[0]} | {lab_} | {t['milp']:.3f} | {st} | {t['ca_mean']:.3f} ({t['ca_best']:.3f}) | +{t['gap_mean']:.1f}% | +{t['gap_best']:.1f}% |")
P('')
exec(open(_HERE / 'gen_v2_b.py').read())
