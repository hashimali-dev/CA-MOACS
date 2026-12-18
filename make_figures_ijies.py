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

FIG = 'figures_ijies'; os.makedirs(FIG, exist_ok=True)
res = pickle.load(open('results/raw.pkl', 'rb'))
BLUE, GREY, ORANGE, GREEN, DARK, PURPLE = '#1d4ed8', '#8a8f98', '#c2410c', '#047857', '#374151', '#7c3aed'
COL = {'CA-MOACS': BLUE, 'NSGA-II': ORANGE, 'MOEA/D': GREEN, 'NSGA-II+CALS': PURPLE}
MK = {'CA-MOACS': 'o', 'NSGA-II': '^', 'MOEA/D': 's', 'NSGA-II+CALS': 'v'}
LS = {'CA-MOACS': '-', 'NSGA-II': '--', 'MOEA/D': ':', 'NSGA-II+CALS': '-.'}
nd = lambda F: np.asarray(F)[nondominated_mask(np.asarray(F))]
REF = np.array([1.1] * 3)


def save(fig, name):
    fig.savefig(f'{FIG}/{name}', dpi=400)


def fig1():
    # Methods: fig1_flowchart.png
    # 1. Schematic of the CA-MOACS loop as described in Section 4 (Algorithm 1); no data.
    from matplotlib.patches import FancyBboxPatch, Polygon
    fig, ax = plt.subplots(figsize=(6.77, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis('off')
    W, H = 31, 9
    def box(x, y, t, s, hl=False):
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle='round,pad=0.3,rounding_size=1.2',
                                    fc='#e8f0fe' if hl else 'white', ec=BLUE if hl else DARK, lw=1.4 if hl else 0.9))
        ax.text(x, y + 1.6, t, ha='center', va='center', fontsize=10, weight='bold')
        ax.text(x, y - 2.1, s, ha='center', va='center', fontsize=10)
    def arr(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=0.9, shrinkA=0, shrinkB=0))
    xs = [16, 50, 84]; y1, y2, y3 = 56, 38, 21
    box(xs[0], y1, 'Pre-compute', r'$C_k$ and heuristics $\eta_k$'); box(xs[1], y1, 'Initialise', r'archive with 4 seeds; $\tau=\tau_0$')
    box(xs[2], y1, 'Weight vectors', 'simplex lattice, one per ant')
    box(xs[0], y2, 'Ants build schedules', 'feasible options, ACS rule'); box(xs[1], y2, 'Update Pareto archive', 'crowding-distance cut')
    box(xs[2], y2, 'CALS local search', '3 members, own weights'); box(xs[2], y3, 'Global pheromone update', 'reset or archive deposit')
    box(xs[1], 5, 'Return the Pareto front', 'operator picks a schedule', hl=True)
    for a, b in [(xs[0], xs[1]), (xs[1], xs[2])]:
        arr(a + W / 2 + 0.3, y1, b - W / 2 - 0.3, y1); arr(a + W / 2 + 0.3, y2, b - W / 2 - 0.3, y2)
    ax.plot([xs[2], xs[2], xs[0], xs[0]], [y1 - H / 2 - 0.3, 47, 47, 46], color=DARK, lw=0.9); arr(xs[0], 46.2, xs[0], y2 + H / 2 + 0.3)
    arr(xs[2], y2 - H / 2 - 0.3, xs[2], y3 + H / 2 + 0.3)
    d = Polygon([[xs[1] - 11, y3], [xs[1], y3 + 5.5], [xs[1] + 11, y3], [xs[1], y3 - 5.5]], closed=True, fc='white', ec=DARK, lw=0.9); ax.add_patch(d)
    ax.text(xs[1], y3, 'Budget used?', ha='center', va='center', fontsize=10)
    arr(xs[2] - W / 2 - 0.3, y3, xs[1] + 11.2, y3)
    ax.plot([xs[1] - 11, xs[0]], [y3, y3], color=DARK, lw=0.9); arr(xs[0], y3, xs[0], y2 - H / 2 - 0.3)
    ax.text((xs[1] - 11 + xs[0]) / 2, y3 + 1.5, 'no: next iteration', ha='center', fontsize=10)
    arr(xs[1], y3 - 5.7, xs[1], 5 + H / 2 + 0.3); ax.text(xs[1] + 1.5, 13, 'yes', fontsize=10)
    fig.tight_layout(); save(fig, 'fig1_flowchart.png'); return fig


def fig2():
    # Methods: fig2_carbon_intensity.png
    # 1. Actual hourly carbon intensity of the eight grid zones (Electricity Maps 2024) for 15-16 April 2024.
    # 2. Forecast = actual series times (1 + AR(1) noise, sigma 0.10, phi 0.8), as seen by the scheduler (500-task instance).
    # 3. Panels sorted by window-mean CI; titles give that mean in gCO2e/kWh.
    inst = make_instance(500, seed=22); order = np.argsort(inst.ci.mean(1))
    fig, axs = plt.subplots(2, 4, figsize=(6.77, 3.3), sharex=True, sharey=True)
    for ax, d in zip(axs.flat, order):
        ax.plot(inst.ci[d], color=DARK, lw=1.2, label='Actual'); ax.plot(inst.ci_fc[d], color=BLUE, lw=0.8, ls='--', label='Forecast')
        ax.set_title(f"{inst.names[d].split(' (')[0].replace('Sao', 'São')} · {inst.ci[d].mean():.0f}", fontsize=10)
        ax.set_xlim(0, 47); ax.set_xticks([0, 12, 24, 36, 47], ['0', '12', '24', '36', '48'])
    for ax in axs[1]: ax.set_xlabel('Hour (UTC)')
    for ax in axs[:, 0]: ax.set_ylabel('CI (gCO$_2$e/kWh)')
    axs[0, 0].legend(loc='upper left', fontsize=10)
    fig.tight_layout(); save(fig, 'fig2_carbon_intensity.png'); return fig


def fig3():
    # Methods: fig3_pareto_fronts.png
    # 1. 500-task April instance; 20 runs each of CA-MOACS, NSGA-II and MOEA/D (main settings).
    # 2. HV on actual objectives normalised over all runs and heuristics; the run with the median HV is shown per algorithm.
    # 3. Each front's non-dominated schedules (actual carbon) projected on carbon-delay and carbon-cost; heuristics as single points.
    E1 = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == 500]
    norm = Normaliser([nd(r['F_act']) for r in E1])
    fig, axs = plt.subplots(1, 2, figsize=(6.77, 3.6))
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
    fig.legend(h, l, fontsize=10, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, 'fig3_pareto_fronts.png'); return fig


def fig4():
    # Methods: fig4_convergence.png
    # 1. Archive snapshots every 150 evaluations of the 20 runs per algorithm and size (main settings).
    # 2. HV of each snapshot on forecast objectives, normalised per size over all snapshots and final fronts.
    # 3. Lines: mean over runs; bands: +/- one sample standard deviation.
    fig, axs = plt.subplots(1, 3, figsize=(6.77, 2.8))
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
    axs[0].set_ylabel('Hypervolume (forecast)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=10, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88)); save(fig, 'fig4_convergence.png'); return fig


def fig5():
    # Methods: fig5_sensitivity.png
    # 1. 500-task instance; 5 CA-MOACS runs per forecast-error level (left) and per load level (right).
    # 2. Knee and minimum-carbon schedules selected on each front's forecast objectives, evaluated on actual CI, averaged over runs.
    # 3. Bars: carbon reduction relative to FCFS-Nearest on the same instance; Greedy-Carbon-ST shown for reference.
    S = json.load(open('results/revised_summary.json'))
    fig, axs = plt.subplots(1, 2, figsize=(6.77, 2.7), sharey=True)
    for ax, key, xl in [(axs[0], 'E2', 'CI forecast error σ'), (axs[1], 'E3', 'Average utilisation')]:
        xs = sorted(S[key], key=float); ix = np.arange(len(xs)); w = 0.26
        for j, (k, lab, c, hatch) in enumerate([('red_knee', 'CA-MOACS knee', '#93c5fd', ''), ('red_min', 'CA-MOACS min-carbon', BLUE, ''),
                                                ('red_gst', 'Greedy-Carbon-ST', GREY, '///')]):
            ax.bar(ix + (j - 1) * w, [S[key][x][k] for x in xs], w, color=c, hatch=hatch, edgecolor='white' if hatch else c, lw=0, label=lab)
        ax.set_xticks(ix, [f'{float(x):.2f}' for x in xs]); ax.set_xlabel(xl); ax.set_ylim(0, 100)
    axs[0].set_ylabel('Carbon reduction vs\nFCFS-Nearest (%)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=10, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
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
    fig, ax = plt.subplots(figsize=(6.77, 2.7)); ix = np.arange(inst.D); w = 0.27
    for j, (k, c, hatch) in enumerate(zip(sols, [GREY, '#93c5fd', BLUE], ['///', '', ''])):
        ax.bar(ix + (j - 1) * w, share[k][order], w, color=c, hatch=hatch, edgecolor='white' if hatch else c, lw=0, label=k)
    ax.set_xticks(ix, [f"{inst.names[d].split(' (')[0].replace('Sao', 'São')}\n{inst.ci[d].mean():.0f}" for d in order])
    ax.set_ylabel('Share of compute-hours (%)'); ax.set_xlabel('Data centre and window-mean CI (gCO$_2$e/kWh)'); ax.legend(fontsize=10)
    fig.tight_layout(); save(fig, 'fig6_site_shares.png')
    out = {k: v[order].tolist() for k, v in share.items()} | {'order': [inst.names[d] for d in order],
           'knee_actual': Fa[kn].tolist(), 'min_actual': Fa[mc].tolist(), 'fcfs_actual': evaluate(inst, sols['FCFS-Nearest'], actual=True)[0].tolist()}
    json.dump(out, open('results/site_shares_revised.json', 'w'), indent=1)
    return fig


def fig7():
    # Methods: fig7_instances.png
    # 1. Six workload samples (instances) per size; 5 runs per algorithm and instance, parameters tuned on a separate instance.
    # 2. HV on actual objectives, normalised per instance over all runs of all algorithms and the three heuristics.
    # 3. Points: per-instance mean HV; horizontal bar: median over the six instances.
    X = json.load(open('results/extra_summary.json'))['E8']
    algs = ['CA-MOACS', 'NSGA-II+CALS', 'NSGA-II', 'MOEA/D']
    fig, ax = plt.subplots(figsize=(6.77, 2.9)); rng = np.random.default_rng(0)
    for g, N in enumerate([200, 500, 1000]):
        ks = [k for k in X if k.startswith(f'{N}|')]
        for j, a in enumerate(algs):
            x0 = g + (j - 1.5) * 0.2; v = np.array([X[k][a]['hv'] for k in ks])
            ax.scatter(x0 + rng.uniform(-0.05, 0.05, v.size), v, s=18, marker=MK[a], color=COL[a], edgecolor='none', label=a if g == 0 else None)
            ax.hlines(np.median(v), x0 - 0.08, x0 + 0.08, color='k', lw=1.3)
    ax.set_xticks([0, 1, 2], ['200 tasks', '500 tasks', '1000 tasks']); ax.set_ylabel('Hypervolume (actual)'); ax.margins(x=0.05)
    ax.legend(fontsize=10, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.2), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(); save(fig, 'fig7_instances.png'); return fig


if __name__ == '__main__':
    which = sys.argv[1:] or ['2', '3', '4', '5', '6', '7']
    for w in which:
        globals()[f'fig{w}']()
    print('done', which)
