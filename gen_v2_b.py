# Part B of gen_v2.py (executed in its namespace): Sections 6.9-6.12 and 7.
M12 = R2['E12M']; X12 = R2['E12X']; E13 = R2['E13']; E13C = R2.get('E13C', {})
fam_rows = ['CA-MOACS', 'CA-MOACS-MP', 'P-ACO+CALS', 'CA-MOACS-noLS', 'P-ACO']
hv12 = {N: {a: m(M12[N][a]['hv']) for a in fam_rows} for N in N3}
P('### 6.9 Pheromone models and the published P-ACO algorithm\n')
pa = [100 * (1 - hv12[N]['P-ACO+CALS'] / hv12[N]['CA-MOACS']) for N in N3]
pa0 = [100 * (1 - hv12[N]['P-ACO'] / hv12[N]['CA-MOACS-noLS']) for N in N3]
mp = [100 * (1 - hv12[N]['CA-MOACS-MP'] / hv12[N]['CA-MOACS']) for N in N3]
x_pa = X12['P-ACO+CALS_vs_CA-MOACS']; x_pa0 = X12['P-ACO_vs_CA-MOACS-noLS']; x_mp = X12['CA-MOACS-MP_vs_CA-MOACS']
eq = E14.get('eq', {}) if E14 else {}
eqt = ''
if eq:
    e5, e10 = eq.get('500_P-ACO+CALS'), eq.get('1000_P-ACO+CALS')
    eqt = (f" At equal wall-clock time on the main 500- and 1000-task instances, P-ACO+CALS performed {e5['evals']:.0f} and {e10['evals']:.0f} evaluations and stayed below CA-MOACS"
           f" (HV {e5['hv']:.3f} against {e5['ca']:.3f} and {e10['hv']:.3f} against {e10['ca']:.3f}; $A_{{12}} = {e5['A12']:.2f}$ and {e10['A12']:.2f}, five runs each).")
P(f"CA-MOACS uses the pheromone model of MACS [@baran] inside its own construction, heuristics, archive and local search. To show how much the choice of pheromone model matters within this framework, Table 13 compares three models on the main instances: the shared matrix of CA-MOACS, the per-objective matrices of CA-MOACS-MP (Section 6.3), and P-ACO [@doerner], which keeps one matrix per objective, aggregates matrices and heuristics by a weighted sum with random weights and updates each matrix with the best and second-best schedule of the iteration for its objective. P-ACO was re-implemented on the same construction graph, candidate lists, heuristics, seeds, archive and evaluation count, and was run without and with CALS; its parameters were tuned on the tuning instance over 48 settings (CA-MOACS: 66, Section 5.4). "
  f"The shared model is best on every main instance, but the comparison with CA-MOACS-MP is subject to the selection bias discussed in Section 6.3. CA-MOACS-MP is {rng(mp, '{:.1f}', '%')} lower in HV, and P-ACO+CALS {rng(pa, '{:.1f}', '%')}; without CALS, P-ACO is {rng(pa0, '{:.0f}', '%')} below CA-MOACS-noLS. "
  f"On the 18 instances of Section 6.6 (five runs each), CA-MOACS had the higher mean HV than P-ACO+CALS on {x_pa['wins']} (mean ratio {x_pa['ratio']:.3f}, Wilcoxon signed-rank $p = {sci(x_pa['p'])}$, Holm-adjusted over all signed-rank tests ${sci(x_pa['holm'])}$) and than CA-MOACS-MP on {x_mp['wins']} (ratio {x_mp['ratio']:.3f}, $p = {sci(x_mp['p'])}$), and CA-MOACS-noLS beat P-ACO on {x_pa0['wins']}.{eqt} "
  f"Why P-ACO falls behind was not isolated: it differs from the other two models in its weighted-sum aggregation, in its random instead of lattice weights and in its iteration-best update, and any of these may be responsible.\n")
P('**Table 13.** Pheromone models on the main instances (20 runs, 10 for CA-MOACS-noLS; P-ACO tuned on the tuning instance, CA-MOACS-MP with its untuned first-version setting). HV and IGD are re-normalised per instance over all runs of Table 5 and the P-ACO runs, so they differ slightly from Table 5. Variants without CALS are tested against CA-MOACS-noLS and variants with CALS against CA-MOACS; † marks a significant difference in favour of the CA-MOACS variant (two-sided Wilcoxon rank-sum test, Holm-adjusted p < 0.05). Reductions are relative to FCFS-Nearest, with the mean delay in parentheses.\n')
P('| Tasks | Algorithm | HV | IGD | Knee: carbon reduction | Minimum carbon: reduction |\n|:--|:--|:--|:--|:--|:--|')
for N in N3:
    for a in fam_rows:
        v = M12[N][a]; d = lambda k: '†' if v.get(f'holm_{k}', 1) < 0.05 else ''
        P(f"| {N} | {a} | {b(f'{m(v['hv']):.3f} ± {sd(v['hv']):.3f}', a == 'CA-MOACS')}{d('hv')} | {b(f'{m(v['igd']):.3f}', a == 'CA-MOACS')}{d('igd')} | {v['knee_red']:.1f}% ({v['knee'][2]:.2f} h) | {v['min_red']:.1f}% ({v['mincarb'][2]:.2f} h) |")
P('')

# ------------------------------------------------------------------ 6.10 two-day arrivals
P('### 6.10 Arrivals on both days\n')
sel = lambda N, a, rule: E13[N][a]['sel'][rule]
fc13 = {N: E13[N]['FCFS'] for N in N3}
rd = lambda N, c, k: 100 * (1 - c[k] / fc13[N][k])
ck1 = [rd(N, sel(N, 'CA-MOACS', 'knee'), 0) for N in N3]; ckd = [sel(N, 'CA-MOACS', 'knee')[1] for N in N3]
cm1 = [rd(N, sel(N, 'CA-MOACS', 'min'), 0) for N in N3]; cmd = [sel(N, 'CA-MOACS', 'min')[1] for N in N3]
cka = [rd(N, sel(N, 'CA-MOACS', 'knee'), 2) for N in N3]; cma = [rd(N, sel(N, 'CA-MOACS', 'min'), 2) for N in N3]
gst_a = [rd(N, E13[N]['Greedy-Carbon-ST'], 2) for N in N3]; gst_da = [E13[N]['Greedy-Carbon-ST'][3] for N in N3]
cmda = [sel(N, 'CA-MOACS', 'min')[3] for N in N3]
ws_k1 = [rd(N, sel(N, 'WS-ACS', 'knee'), 0) for N in N3]
ctrl = ''
if E13C:
    ctrl = (f" To separate the competition for capacity from the change of workload sample, the same day-1 jobs were also scheduled alone on the same 72-h horizon (10 runs). There, the CA-MOACS knee saved {rng([E13C[N]['knee'][0] for N in N3], '{:.0f}', '%')} at {rng([E13C[N]['knee'][1] for N in N3], '{:.1f}', ' h')} and the minimum-carbon schedule {rng([E13C[N]['min'][0] for N in N3], '{:.0f}', '%')}, so the day-2 jobs lower the savings of the day-1 jobs by {rng([E13C[N]['knee'][0] - ck1[i] for i, N in enumerate(N3)], '{:.1f}')} percentage points at the knee and {rng([E13C[N]['min'][0] - cm1[i] for i, N in enumerate(N3)], '{:.1f}')} at the minimum-carbon point.")
P(f"In the main experiments, jobs arrive on one day and the second day of the horizon is free for deferred work, which favours deferral. To remove this advantage, a second cohort of $N$ jobs was drawn from the same trace day and shifted by 24 h, so that new jobs arrive on both days and compete for the capacities of the day-1 instance. With a 48-h horizon, the truncated day-2 deadlines made even FCFS-Nearest infeasible, so the horizon was extended to 72 h; day-1 jobs keep the deadlines of the main experiments, and the day-2 jobs still find a lightly used third day. Because the instance generator draws a new workload sample for a different horizon, the results are compared with FCFS-Nearest on the same instance and not with Table 6. Table 14 reports the savings for the day-1 jobs and for all jobs.\n")
P(f"The CA-MOACS knee saves {rng(ck1, '{:.0f}', '%')} of the emissions of the day-1 jobs at mean delays of {rng(ckd, '{:.1f}', ' h')}, and the minimum-carbon schedule {rng(cm1, '{:.0f}', '%')} at {rng(cmd, '{:.1f}', ' h')}. Over all jobs, the knee saves {rng(cka, '{:.0f}', '%')} and the minimum-carbon schedule {rng(cma, '{:.0f}', '%')}.{ctrl} "
  f"CA-MOACS had the highest HV on every instance (every one of its runs beat every run of WS-ACS, NSGA-II and MOEA/D), and its minimum-carbon schedule emitted {rng([cma[i] - gst_a[i] for i in range(3)], '{:.1f}')} percentage points less than Greedy-Carbon-ST over all jobs with mean delays shorter by {rng([gst_da[i] - cmda[i] for i in range(3)], '{:.1f}', ' h')}; the minimum-carbon schedules of the other methods again stayed at the Greedy-Carbon-ST seed. At the knee, however, WS-ACS saved between {-min(ws_k1[i] - ck1[i] for i in range(3)):.1f} points less and {max(ws_k1[i] - ck1[i] for i in range(3)):.1f} points more than CA-MOACS for the day-1 jobs, i.e. the weighted sum again matches the multi-weight colony around its single compromise (Section 6.3). The savings of Table 6 are therefore optimistic for a provider whose capacity is also needed for the next day's jobs.\n")
P('**Table 14.** Arrivals on both days (N jobs on day 1 and N further jobs on day 2, day-1 capacities, 72-h horizon; 10 runs, tuned settings). Carbon reduction relative to FCFS-Nearest on the same instance for the day-1 jobs and for all jobs, with the mean delay in parentheses. The minimum-carbon schedules of WS-ACS, NSGA-II and MOEA/D coincide with Greedy-Carbon-ST.\n')
P('| Tasks | Schedule | HV | Day-1 jobs | All jobs |\n|:--|:--|:--|:--|:--|')
for N in N3:
    lab_ = f'{N} + {N}'
    rows = [('CA-MOACS knee', sel(N, 'CA-MOACS', 'knee'), m(E13[N]['CA-MOACS']['hv'])), ('CA-MOACS minimum carbon', sel(N, 'CA-MOACS', 'min'), None)]
    rows += [(f'{a} knee', sel(N, a, 'knee'), m(E13[N][a]['hv'])) for a in ['WS-ACS', 'NSGA-II', 'MOEA/D']]
    rows += [('Greedy-Carbon-ST', E13[N]['Greedy-Carbon-ST'], None)]
    for name, c, h in rows:
        hs = '' if h is None else b(f'{h:.3f}', name.startswith('CA-MOACS'))
        if name == 'Greedy-Carbon-ST': hs = '–'
        P(f"| {lab_} | {name} | {hs} | {rd(N, c, 0):.1f}% ({c[1]:.2f} h) | {rd(N, c, 2):.1f}% ({c[3]:.2f} h) |")
P('')

# ------------------------------------------------------------------ 6.11 overall
P('### 6.11 Overall comparison of the methods\n')
ov = ['CA-MOACS', 'CA-MOACS-MP', 'CA-MOACS-noLS', 'WS-ACS', 'NSGA-II', 'MOEA/D', 'CA-MOACS-S']
space = {'CA-MOACS-S': 'Site only; Pareto front', 'WS-ACS': 'Site and slot; weighted sum'}
P(f"Table 15 condenses the main-instance results of the methods of Table 5. Among them, only CA-MOACS combines the best front quality with the lowest attainable emissions and a compromise schedule at a short delay. NSGA-II and MOEA/D reach their minimum carbon only through the Greedy-Carbon-ST seed, at mean delays above 8.6 h, and their knees save {rng(evo_k, '{:.0f}', '%')} of the emissions at {rng(evo_d, '{:.1f}', ' h')}. WS-ACS matches the CA-MOACS knee but not its minimum-carbon schedule, and the spatial-only variant and heuristic save about one third of the emissions without deferral. Section 6.6 shows that CA-MOACS stays ahead of tuned NSGA-II, MOEA/D and NSGA-II+CALS on 18 instances, Section 6.9 that its pheromone model was better than the two alternatives that were compared, and Section 6.10 that the ranking holds when jobs arrive on both days.\n")
P('**Table 15.** Overall comparison on the three main instances (ranges over 200, 500 and 1000 tasks; values from Tables 5 and 6 and, for the knee and minimum-carbon schedules of CA-MOACS-MP and CA-MOACS-noLS, from the released result files; reductions relative to FCFS-Nearest, with the mean delay in parentheses). P-ACO is compared in Table 13.\n')
P('| Method | Decision space and output | HV: mean of the three instance means (range) | Knee: carbon reduction | Minimum carbon: carbon reduction |\n|:--|:--|:--|:--|:--|')
for a in ov:
    hvs = [hv[N][a] for N in N3]
    kk = [red(T6[N][a]['knee'][0], fc[N][0]) for N in N3]; kd = [T6[N][a]['knee'][2] for N in N3]
    mm = [red(T6[N][a]['mincarb'][0], fc[N][0]) for N in N3]; md_ = [T6[N][a]['mincarb'][2] for N in N3]
    P(f"| {a} | {space.get(a, 'Site and slot; Pareto front')} | {b(f'{m(hvs):.3f}', a == 'CA-MOACS')} ({min(hvs):.3f}–{max(hvs):.3f}) | {rng(kk, '{:.1f}', '%')} ({rng(kd, '{:.2f}', ' h')}) | {b(rng(mm, '{:.1f}', '%'), a == 'CA-MOACS')} ({rng(md_, '{:.2f}', ' h')}) |")
for gname, space_ in [('Greedy-Carbon-ST', 'Site and slot; one schedule'), ('Greedy-Carbon-S', 'Site only; one schedule')]:
    mm = [red(T6[N][gname][0], fc[N][0]) for N in N3]; md_ = [T6[N][gname][2] for N in N3]
    P(f"| {gname} | {space_} | – | – | {rng(mm, '{:.1f}', '%')} ({rng(md_, '{:.2f}', ' h')}) |")
P('')

# ------------------------------------------------------------------ 6.12 threats
P('### 6.12 Threats to validity\n')
P('- **Forecasts.** CI, prices and jobs are measured data, but the CI forecasts are synthetic perturbations of the actual series, because measured historical forecasts are not freely available; forecasting models such as CarbonCast [@carboncast] would provide realistic error structures. The western-India CI series is estimated by Electricity Maps rather than measured. Emissions are location-based grid averages, not marginal emissions.')
P('- **Prices and power.** Wholesale market prices stand in for the contract prices that data centres actually pay, negative prices are floored at zero, and server power and PUE are representative values rather than measurements of specific facilities.')
P('- **Workload attributes.** The Alibaba trace provides arrival times, durations, CPU use and data volumes, but not user locations, deadlines or latency classes, which are assigned synthetically (Section 5.2). The 2020 jobs are replayed on 2024 grid conditions.')
P(f"- **Planning horizon.** In the main experiments, tasks arrive during one day and may finish during the next, whose capacity is otherwise idle. Section 6.10 shows that arrivals on both days lower the knee savings of the day-1 jobs to {rng(ck1, '{:.0f}', '%')}; even there, the day-2 jobs find a lightly used third day, so a rolling-horizon, online evaluation is still needed.")
P('- **Algorithm design and baselines.** The shared pheromone model was adopted after the first, multi-pheromone design had been compared with MACS and P-ACO on the main instances, the 18 instances of Section 6.6 and the tuning instance, so these instances informed the design; the seasonal windows (Section 6.5) and the two-day instances (Section 6.10) did not inform it. P-ACO was re-implemented within the CA-MOACS framework rather than taken from its authors\' code, and the code of all variants is released. In the main experiments (Sections 6.1–6.5) CA-MOACS uses its tuned setting whereas NSGA-II and MOEA/D use common defaults; Section 6.6 compares tuned settings for all algorithms.')
P('- **Experimental design.** All parameters were tuned on an instance from the same trace day as the test instances. All workload samples come from the same day of the trace and the same 48-hour CI window, so they are not fully independent; the seasonal comparison (Section 6.5) uses the untuned baselines. Because evaluation counts hide differences in the cost per evaluation, Section 6.6 also compares the algorithms at equal run time. Run times come from an unoptimised Python implementation on a two-vCPU virtual machine and are compared only within one batch.')
P('- **Model simplifications.** Compute units are homogeneous within a site; idle power, consolidation, cooling dynamics and embodied emissions are not modelled; network energy and RTT use simple distance-based models; and the evaluation uses a stand-alone simulator rather than CloudSim [@cloudsim] or a production system such as Borg [@borg].\n')

# ------------------------------------------------------------------ 7 conclusion
mcg = [T11[f'{N}|None']['gap_mean'] for N in N3]
P('## 7. Conclusion and Future Work\n')
P(f"This paper formulated carbon-aware scheduling in geo-distributed clouds as a tri-objective problem in which each task is assigned jointly to a data centre and a start slot, and proposed CA-MOACS, a problem-specific multi-objective ant colony system that builds capacity-feasible schedules over (site, slot) options with forecast-aware, per-task normalised heuristics weighted differently by each ant, learns with the shared pheromone model of MACS, keeps a heuristic-seeded Pareto archive and refines it with a carbon-aware local search. In simulations driven by measured 2024 CI and electricity prices and by jobs from the Alibaba 2020 trace, CA-MOACS produced significantly better Pareto fronts than NSGA-II, MOEA/D and a weighted-sum ACS on every main instance, and than NSGA-II and MOEA/D in every seasonal window. On 18 instances it beat NSGA-II and MOEA/D tuned on a separate instance and a memetic NSGA-II with the same local search on every instance, also at equal run time, and within the same framework the shared pheromone model of MACS worked better than the author's first, multi-pheromone design and than the P-ACO model. Its knee schedules cut emissions by {rng([red(kn[N][0], fc[N][0]) for N in N3], '{:.0f}', '%')} and electricity cost by {rng([red(kn[N][1], fc[N][1]) for N in N3], '{:.0f}', '%')} relative to carbon-agnostic nearest-site scheduling at a mean delay of {rng([kn[N][2] for N in N3], '{:.1f}', ' h')}, and its minimum-carbon schedules emitted less than a carbon-first greedy heuristic with shorter delays. These savings are optimistic: when jobs also arrive on the second day, the knee saves {rng(ck1, '{:.0f}', '%')} of the emissions of the first day's jobs, and the origins, deadlines and latency classes of the jobs are synthetic and the CI forecasts simulated. An exact MILP solver showed that the minimum-carbon schedules of CA-MOACS remain {rng(mcg, '{:.0f}', '%')} above the carbon optimum on average, and 37–66% above the best MILP solution under a one-hour delay budget, a gap that a larger evaluation budget did not close: CA-MOACS maps the trade-off quickly, but it does not replace exact optimisation of a single chosen operating point.\n")
P("Three findings are useful for practitioners. First, spatial and temporal shifting are complementary: deferral is what lets small low-carbon sites absorb a large share of the work, and removing it raises the lowest attainable emissions more than 2.5-fold. Second, most of the benefit comes from the first hour of flexibility, so even a modest delay tolerance in service-level agreements has a large carbon value. Third, most of the advantage over the evolutionary baselines comes from the capacity-aware, heuristic-guided construction, while pheromone learning and local search add smaller gains; a population of ants with different objective weights gives operators a full menu of trade-offs at the cost of one optimisation run, whereas a weighted-sum scheduler concentrates on one compromise and misses the low-carbon extreme.\n")
P("Future work will compare CA-MOACS with exact ε-constraint reference fronts and with further MOACO and learning-based schedulers, and it will (i) use measured day-ahead CI forecasts and marginal emission factors, (ii) evaluate CA-MOACS in a rolling-horizon, online setting with real user locations and deadlines, (iii) extend the model to heterogeneous accelerators for AI training, to water use and to embodied emissions, (iv) combine CA-MOACS with an exact solver in a matheuristic that closes the optimality gap of the schedules an operator selects, and (v) provide a compiled, parallel implementation for real-time re-planning.\n")
P('## Declarations\n\n(placeholder replaced by the IJIES build)\n')
open('/home/claude/work/ms/part3_v2.md', 'w').write('\n'.join(out))
print('written', len('\n'.join(out).split()), 'words')
