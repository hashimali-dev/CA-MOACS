"""Revised publication figures (Figs. 2-7). Selection rule as in audit.py (forecast-based, reported on actual).
Figure titles live in the captions; colours are paired with marker shapes or line styles."""
import os, pickle, json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from camoacs.instance import make_instance, evaluate
from camoacs.metrics import hv3d, Normaliser
from camoacs.algorithms import nondominated_mask
from camoacs import algorithms as A
from audit_lib import front, pick

FIG = 'figures_revised'; os.makedirs(FIG, exist_ok=True)
res = pickle.load(open('results/raw.pkl', 'rb'))
BLUE, GREY, ORANGE, GREEN, DARK, PURPLE = '#1d4ed8', '#8a8f98', '#c2410c', '#047857', '#374151', '#7c3aed'
COL = {'CA-MOACS': BLUE, 'NSGA-II': ORANGE, 'MOEA/D': GREEN, 'NSGA-II+CALS': PURPLE}
MK = {'CA-MOACS': 'o', 'NSGA-II': '^', 'MOEA/D': 's', 'NSGA-II+CALS': 'v'}
LS = {'CA-MOACS': '-', 'NSGA-II': '--', 'MOEA/D': ':', 'NSGA-II+CALS': '-.'}
nd = lambda F: np.asarray(F)[nondominated_mask(np.asarray(F))]
REF = np.array([1.1] * 3)


def save(fig, name):
    fig.savefig(f'{FIG}/{name}', dpi=400)


def fig2():
    # Methods: fig2_carbon_intensity.png
    # 1. Actual hourly carbon intensity of the eight grid zones (Electricity Maps 2024) for 15-16 April 2024.
    # 2. Forecast = actual series times (1 + AR(1) noise, sigma 0.10, phi 0.8), as seen by the scheduler (500-task instance).
    # 3. Panels sorted by window-mean CI; titles give that mean in gCO2e/kWh.
    inst = make_instance(500, seed=22); order = np.argsort(inst.ci.mean(1))
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.3), sharex=True, sharey=True)
    for ax, d in zip(axs.flat, order):
        ax.plot(inst.ci[d], color=DARK, lw=1.2, label='Actual'); ax.plot(inst.ci_fc[d], color=BLUE, lw=0.8, ls='--', label='Forecast')
        ax.set_title(f"{inst.names[d].split(' (')[0].replace('Sao', 'São')} · {inst.ci[d].mean():.0f}", fontsize=8)
        ax.set_xlim(0, 47); ax.set_xticks([0, 12, 24, 36, 47], ['0', '12', '24', '36', '48'])
    for ax in axs[1]: ax.set_xlabel('Hour (UTC)')
    for ax in axs[:, 0]: ax.set_ylabel('CI (gCO$_2$e/kWh)')
    axs[0, 0].legend(loc='upper left', fontsize=7)
    fig.tight_layout(); save(fig, 'fig2_carbon_intensity.png'); return fig


def fig3():
    # Methods: fig3_pareto_fronts.png
    # 1. 500-task April instance; 20 runs each of CA-MOACS, NSGA-II and MOEA/D (main settings).
    # 2. HV on actual objectives normalised over all runs and heuristics; the run with the median HV is shown per algorithm.
    # 3. Each front's non-dominated schedules (actual carbon) projected on carbon-delay and carbon-cost; heuristics as single points.
    E1 = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == 500]
    norm = Normaliser([nd(r['F_act']) for r in E1])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for alg in ['NSGA-II', 'MOEA/D', 'CA-MOACS']:
        rr = [r for r in E1 if r['alg'] == alg]
        hvs = [hv3d(norm(nd(r['F_act'])), REF) for r in rr]
        F = nd(rr[int(np.argsort(hvs)[len(hvs) // 2])]['F_act'])
        axs[0].scatter(F[:, 0], F[:, 2], s=14, marker=MK[alg], color=COL[alg], label=alg, alpha=.85, edgecolor='none')
        axs[1].scatter(F[:, 0], F[:, 1], s=14, marker=MK[alg], color=COL[alg], alpha=.85, edgecolor='none')
    for g, m in [('FCFS-Nearest', 'X'), ('Greedy-Carbon-S', 'P'), ('Greedy-Carbon-ST', 'D')]:
        p = [r for r in E1 if r['alg'] == g][0]['F_act'][0]
        axs[0].scatter(p[0], p[2], marker=m, s=40, color='k', label=g); axs[1].scatter(p[0], p[1], marker=m, s=40, color='k')
    axs[0].set_xlabel('Carbon (kgCO$_2$e)'); axs[0].set_ylabel('Mean service delay (h)')
    axs[1].set_xlabel('Carbon (kgCO$_2$e)'); axs[1].set_ylabel('Electricity cost (USD)')
    for ax in axs: ax.margins(0.04)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=6, loc='lower center', bbox_to_anchor=(0.5, -0.02), handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'fig3_pareto_fronts.png'); return fig


def fig4():
    # Methods: fig4_convergence.png
    # 1. Archive snapshots every 150 evaluations of the 20 runs per algorithm and size (main settings).
    # 2. HV of each snapshot on forecast objectives, normalised per size over all snapshots and final fronts.
    # 3. Lines: mean over runs; bands: +/- one sample standard deviation.
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, N in zip(axs, [200, 500, 1000]):
        rs = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == N and r['alg'] in ('CA-MOACS', 'NSGA-II', 'MOEA/D')]
        nrm = Normaliser([np.asarray(f) for r in rs for _, f in r['snaps'] if len(f)] + [np.asarray(r['F_fc']) for r in rs])
        x = np.linspace(150, 1500, 10)
        for alg in ['CA-MOACS', 'NSGA-II', 'MOEA/D']:
            C = np.array([np.interp(x, [e for e, _ in r['snaps']], [hv3d(nrm(nd(f)), REF) if len(f) else 0 for _, f in r['snaps']])
                          for r in rs if r['alg'] == alg])
            m, s = C.mean(0), C.std(0, ddof=1)
            ax.plot(x, m, color=COL[alg], ls=LS[alg], lw=1.5, label=alg); ax.fill_between(x, m - s, m + s, color=COL[alg], alpha=.15, lw=0)
        ax.set_title(f'{N} tasks'); ax.set_xlabel('Evaluations'); ax.margins(x=0.02)
    axs[0].set_ylabel('Hypervolume (forecast)'); axs[0].legend(fontsize=7, loc='lower right')
    fig.tight_layout(); save(fig, 'fig4_convergence.png'); return fig


def fig5():
    # Methods: fig5_sensitivity.png
    # 1. 500-task instance; 5 CA-MOACS runs per forecast-error level (left) and per load level (right).
    # 2. Knee and minimum-carbon schedules selected on each front's forecast objectives, evaluated on actual CI, averaged over runs.
    # 3. Bars: carbon reduction relative to FCFS-Nearest on the same instance; Greedy-Carbon-ST shown for reference.
    S = json.load(open('results/revised_summary.json'))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, key, xl in [(axs[0], 'E2', 'CI forecast error σ'), (axs[1], 'E3', 'Average utilisation')]:
        xs = sorted(S[key], key=float); ix = np.arange(len(xs)); w = 0.26
        for j, (k, lab, c, hatch) in enumerate([('red_knee', 'CA-MOACS knee', '#93c5fd', ''), ('red_min', 'CA-MOACS min-carbon', BLUE, ''),
                                                ('red_gst', 'Greedy-Carbon-ST', GREY, '///')]):
            ax.bar(ix + (j - 1) * w, [S[key][x][k] for x in xs], w, color=c, hatch=hatch, edgecolor='white' if hatch else c, lw=0, label=lab)
        ax.set_xticks(ix, [f'{float(x):.2f}' for x in xs]); ax.set_xlabel(xl); ax.set_ylim(0, 100)
    axs[0].set_ylabel('Carbon reduction vs\nFCFS-Nearest (%)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, 'fig5_sensitivity.png'); return fig


def fig6():
    # Methods: fig6_site_shares.png
    # 1. 500-task April instance; one additional CA-MOACS run (seed 7, main settings).
    # 2. Knee and minimum-carbon schedules selected on the front's forecast objectives (rule of Sec. 5.5).
    # 3. Share of compute-hours (units x hours) placed at each site; sites sorted by window-mean actual CI.
    inst = make_instance(500, seed=22)
    S_, F_, _ = A.camoacs(inst, seed=7, budget=1500)
    Ff = np.asarray(F_); Fa = np.array([evaluate(inst, s, actual=True)[0] for s in S_])
    m = nondominated_mask(Ff); idxs = np.flatnonzero(m); Ffm = Ff[m]
    lo, hi = Ffm.min(0), Ffm.max(0); kn = idxs[np.argmin(np.sqrt((((Ffm - lo) / np.maximum(hi - lo, 1e-12)) ** 2).sum(1)))]
    mc = idxs[np.argmin(Ffm[:, 0])]
    sols = {'FCFS-Nearest': A.baseline_fcfs_nearest(inst), 'CA-MOACS knee': S_[kn], 'CA-MOACS min-carbon': S_[mc]}
    idx = np.arange(inst.N); share = {}
    for k, s in sols.items():
        d = inst.od[idx, s]; w = inst.c * inst.l
        share[k] = np.bincount(d, weights=w, minlength=inst.D) / w.sum() * 100
    order = np.argsort(inst.ci.mean(1))
    fig, ax = plt.subplots(figsize=(7.2, 2.7)); ix = np.arange(inst.D); w = 0.27
    for j, (k, c, hatch) in enumerate(zip(sols, [GREY, '#93c5fd', BLUE], ['///', '', ''])):
        ax.bar(ix + (j - 1) * w, share[k][order], w, color=c, hatch=hatch, edgecolor='white' if hatch else c, lw=0, label=k)
    ax.set_xticks(ix, [f"{inst.names[d].split(' (')[0].replace('Sao', 'São')}\n{inst.ci[d].mean():.0f}" for d in order])
    ax.set_ylabel('Share of compute-hours (%)'); ax.set_xlabel('Data centre and window-mean CI (gCO$_2$e/kWh)'); ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, 'fig6_site_shares.png')
    out = {k: v[order].tolist() for k, v in share.items()} | {'order': [inst.names[d] for d in order],
           'knee_actual': Fa[kn].tolist(), 'min_actual': Fa[mc].tolist(), 'fcfs_actual': evaluate(inst, sols['FCFS-Nearest'], actual=True)[0].tolist()}
    json.dump(out, open('results/site_shares_revised.json', 'w'), indent=1)
    return fig


def fig7():
    # Methods: fig7_instances.png
    # 1. Six workload samples (instances) per size; 5 runs per algorithm and instance, parameters tuned on a separate instance.
    # 2. HV on actual objectives, normalised per instance over all runs of all algorithms and the three heuristics.
    # 3. Points: per-instance mean HV; horizontal tick: median over the six instances.
    X = json.load(open('results/extra_summary.json'))['E8']
    algs = ['CA-MOACS', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, N in zip(axs, [200, 500, 1000]):
        ks = [k for k in X if k.startswith(f'{N}|')]
        for j, a in enumerate(algs):
            v = np.array([X[k][a]['hv'] for k in ks])
            ax.scatter(j + rng.uniform(-0.12, 0.12, v.size), v, s=16, marker=MK[a], color=COL[a], edgecolor='none', alpha=.9)
            ax.hlines(np.median(v), j - 0.25, j + 0.25, color='k', lw=1.4)
        ax.set_xticks(range(len(algs)), ['CA-\nMOACS', 'NSGA-II\n+CALS', 'NSGA-II', 'MOEA/D'], fontsize=7)
        ax.set_title(f'{N} tasks (6 instances)'); ax.margins(x=0.08)
    axs[0].set_ylabel('Hypervolume (actual)')
    fig.tight_layout(); save(fig, 'fig7_instances.png'); return fig


if __name__ == '__main__':
    which = sys.argv[1:] or ['2', '3', '4', '5', '6', '7']
    for w in which:
        globals()[f'fig{w}']()
    print('done', which)
