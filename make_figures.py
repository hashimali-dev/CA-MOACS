"""Publication figures (PNG, 300 dpi) from results/raw.pkl"""
import os, pickle, json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from camoacs.instance import make_instance
from camoacs.metrics import hv3d, Normaliser
from camoacs.algorithms import nondominated_mask
from camoacs import algorithms as A

FIG = 'figures'; os.makedirs(FIG, exist_ok=True)
res = pickle.load(open('results/raw.pkl', 'rb'))
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
BLUE, GREY, ORANGE, GREEN, DARK = '#2563eb', '#9ca3af', '#d97706', '#059669', '#374151'
COL = {'CA-MOACS': BLUE, 'NSGA-II': ORANGE, 'MOEA/D': GREEN}
nd = lambda F: np.asarray(F)[nondominated_mask(np.asarray(F))]

# ---------- Fig 2: CI profiles, one panel per site (sorted by mean CI)
inst = make_instance(500, seed=22)
order = np.argsort(inst.ci.mean(1))
fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.6), sharex=True, sharey=True)
for ax, d in zip(axs.flat, order):
    c = BLUE if inst.ci[d].mean() < 100 else DARK
    ax.plot(inst.ci[d], color=c, lw=1.3, label='actual'); ax.plot(inst.ci_fc[d], color=c, lw=0.8, ls='--', alpha=.7, label='forecast')
    ax.set_title(f'{inst.names[d]}  ·  mean {inst.ci[d].mean():.0f}', fontsize=7.5, loc='left')
    ax.set_xlim(0, 47); ax.set_xticks([0, 12, 24, 36, 47], ['0', '12', '24', '36', '48'])
for ax in axs[1]: ax.set_xlabel('Hour (UTC)', fontsize=8)
for ax in axs[:, 0]: ax.set_ylabel('gCO$_2$e/kWh', fontsize=8)
axs[0, 0].legend(frameon=False, fontsize=6.5, loc='upper right')
fig.suptitle('Measured grid carbon intensity (Electricity Maps, 15–16 April 2024) differs up to 18-fold between sites', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig2_carbon_intensity.png'); plt.close(fig)

# ---------- Fig 3: Pareto fronts (N=500, median-HV run per algorithm)
E1 = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == 500]
norm = Normaliser([nd(r['F_act']) for r in E1])
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
for alg in ['NSGA-II', 'MOEA/D', 'CA-MOACS']:
    rr = [r for r in E1 if r['alg'] == alg]
    hvs = [hv3d(norm(nd(r['F_act'])), np.array([1.1] * 3)) for r in rr]
    F = nd(rr[int(np.argsort(hvs)[len(hvs) // 2])]['F_act'])
    axs[0].scatter(F[:, 0], F[:, 2], s=14, color=COL[alg], label=alg, alpha=.85, edgecolor='none')
    axs[1].scatter(F[:, 0], F[:, 1], s=14, color=COL[alg], alpha=.85, edgecolor='none')
for g, m in [('FCFS-Nearest', 'X'), ('Greedy-Carbon-S', 's'), ('Greedy-Carbon-ST', 'D')]:
    p = [r for r in E1 if r['alg'] == g][0]['F_act'][0]
    axs[0].scatter(p[0], p[2], marker=m, s=36, color=DARK, label=g); axs[1].scatter(p[0], p[1], marker=m, s=36, color=DARK)
axs[0].set_xlabel('Carbon (kg CO$_2$e)'); axs[0].set_ylabel('Mean service delay (h)')
axs[1].set_xlabel('Carbon (kg CO$_2$e)'); axs[1].set_ylabel('Electricity cost (USD)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, ncol=6, loc='lower center', bbox_to_anchor=(0.5, -0.06))
fig.suptitle('CA-MOACS front lies closest to the origin (500 real tasks, measured 2024 CI and prices, median-HV run)', x=0.02, ha='left', fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_pareto_fronts.png'); plt.close(fig)

# ---------- Fig 4: HV convergence (forecast objectives), all sizes
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=False)
for ax, N in zip(axs, [200, 500, 1000]):
    rs = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == N and r['alg'] in COL]
    allF = [np.asarray(f) for r in rs for _, f in r['snaps'] if len(f)] + [np.asarray(r['F_fc']) for r in rs]
    nrm = Normaliser(allF)
    for alg in COL:
        curves = []
        for r in [r for r in rs if r['alg'] == alg]:
            ev = [e for e, _ in r['snaps']]; hv = [hv3d(nrm(nd(f)), np.array([1.1] * 3)) if len(f) else 0 for _, f in r['snaps']]
            curves.append(np.interp(np.linspace(150, 1500, 10), ev, hv))
        C = np.array(curves); x = np.linspace(150, 1500, 10)
        ax.plot(x, C.mean(0), color=COL[alg], lw=1.5, label=alg); ax.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=COL[alg], alpha=.15, lw=0)
    ax.set_title(f'{N} tasks', fontsize=9); ax.set_xlabel('Evaluations')
axs[0].set_ylabel('Hypervolume (forecast objectives)'); axs[0].legend(frameon=False, fontsize=7)
fig.suptitle('CA-MOACS reaches a higher hypervolume early and keeps improving (mean ± sd)', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_convergence.png'); plt.close(fig)

# ---------- Fig 5: sensitivity (forecast error, load)
S = json.load(open('results/summary.json'))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, key, xl in [(axs[0], 'E2', 'CI forecast error σ'), (axs[1], 'E3', 'Average utilisation (load)')]:
    xs = sorted(S[key], key=float); fc = np.array([S[key][x]['FCFS-Nearest'][0] for x in xs])
    kn = np.array([S[key][x]['knee'][0] for x in xs]); mc = np.array([S[key][x]['mincarb'][0] for x in xs])
    gst = np.array([S[key][x]['Greedy-Carbon-ST'][0] for x in xs])
    w = 0.26; ix = np.arange(len(xs))
    ax.bar(ix - w, 100 * (1 - kn / fc), w, color=BLUE, alpha=.55, label='CA-MOACS knee')
    ax.bar(ix, 100 * (1 - mc / fc), w, color=BLUE, label='CA-MOACS min-carbon')
    ax.bar(ix + w, 100 * (1 - gst / fc), w, color=GREY, label='Greedy-Carbon-ST')
    ax.set_xticks(ix, [f'{float(x):.2f}' for x in xs]); ax.set_xlabel(xl); ax.set_ylim(0, 100)
axs[0].set_ylabel('Carbon reduction vs FCFS-Nearest (%)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
fig.suptitle(' ', fontsize=14)
fig.tight_layout(); fig.savefig(f'{FIG}/fig5_sensitivity.png'); plt.close(fig)

# ---------- Fig 6: where the work goes (N=500): server-hours per site, FCFS vs knee vs min-carbon
inst = make_instance(500, seed=22)
S_, F_, _ = A.camoacs(inst, seed=7, budget=1500)
Fa = np.array([A.evaluate(inst, s, actual=True)[0] for s in S_])
Fn = (Fa - Fa.min(0)) / np.maximum(Fa.max(0) - Fa.min(0), 1e-12)
sols = {'FCFS-Nearest': A.baseline_fcfs_nearest(inst), 'CA-MOACS knee': S_[int(np.argmin((Fn ** 2).sum(1)))],
        'CA-MOACS min-carbon': S_[int(np.argmin(Fa[:, 0]))]}
idx = np.arange(inst.N); share = {}
for k, s in sols.items():
    d = inst.od[idx, s]; w = inst.c * inst.l
    share[k] = np.bincount(d, weights=w, minlength=inst.D) / w.sum() * 100
order = np.argsort(inst.ci.mean(1))
fig, ax = plt.subplots(figsize=(7, 2.9)); ix = np.arange(inst.D); w = 0.26
for j, (k, c) in enumerate(zip(sols, [GREY, plt.cm.Blues(0.45), BLUE])):
    ax.bar(ix + (j - 1) * w, share[k][order], w, color=c, label=k)
ax.set_xticks(ix, [f"{inst.names[d].split('(')[1].rstrip(')')}\n{inst.ci[d].mean():.0f} g/kWh" for d in order], fontsize=7.5)
ax.set_ylabel('Share of compute-hours (%)'); ax.legend(frameon=False, fontsize=7.5)
ax.set_title('CA-MOACS moves work towards the low-carbon sites (sorted by mean CI)', loc='left', fontsize=9.5)
fig.savefig(f'{FIG}/fig6_site_shares.png'); plt.close(fig)
json.dump({k: v.tolist() for k, v in share.items()} | {'order': [inst.names[d] for d in order]}, open('results/site_shares.json', 'w'), indent=1)
print('figures done')
