"""Column-width versions (8.4 cm) of the paper's Figures 5-7 for the two-column IJIES layout.
Reads the result files written by the experiment scripts; runs no optimisation.
Paper Fig. 5 = site shares, Fig. 6 = forecast-error and load sensitivity, Fig. 7 = per-instance HV."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
sys.path.insert(0, str(Path(__file__).resolve().parent))

R = Path(__file__).resolve().parent / 'results'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'figures_column'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
BLUE, GREY, LIGHT, ORANGE, GREEN, PURPLE = '#1d4ed8', '#8a8f98', '#93c5fd', '#c2410c', '#047857', '#7c3aed'

# Fig. 5: share of compute-hours per site (one CA-MOACS run, 500 tasks; window-mean actual CI in parentheses)
SH = json.load(open(R / 'site_shares_revised.json'))
ci = [39, 62, 123, 202, 311, 370, 554, 688]   # window-mean CI of the sites in SH['order'] (Table 3b)
names = [n.split(' (')[0].replace('Sao', 'São') for n in SH['order']]
fig, ax = plt.subplots(figsize=(3.2, 2.7)); y = np.arange(8)[::-1]; h = 0.27
for j, (k, c, ht) in enumerate([('FCFS-Nearest', GREY, '///'), ('CA-MOACS knee', LIGHT, ''), ('CA-MOACS min-carbon', BLUE, '')]):
    ax.barh(y - (j - 1) * h, SH[k], h, color=c, hatch=ht, edgecolor='white' if ht else c, lw=0, label=k)
ax.set_yticks(y, [f'{n} ({c})' for n, c in zip(names, ci)])
ax.set_xlabel('Share of compute-hours (%)'); ax.legend(frameon=False, loc='lower right'); ax.margins(x=0.04)
fig.savefig(OUT / 'fig5.png', dpi=400); plt.close(fig)

# Fig. 6: carbon reduction vs FCFS-Nearest under forecast error (top) and load (bottom); 500 tasks, five runs
S = json.load(open(R / 'revised_summary.json'))
fig, axs = plt.subplots(2, 1, figsize=(3.2, 3.6))
for ax, key, xl in [(axs[0], 'E2', 'CI forecast error σ'), (axs[1], 'E3', 'Average utilisation')]:
    xs = sorted(S[key], key=float); ix = np.arange(len(xs)); w = 0.26
    for j, (k, lab, c, ht) in enumerate([('red_knee', 'CA-MOACS knee', LIGHT, ''), ('red_min', 'CA-MOACS min-carbon', BLUE, ''), ('red_gst', 'GC-ST', GREY, '///')]):
        ax.bar(ix + (j - 1) * w, [S[key][x][k] for x in xs], w, color=c, hatch=ht, edgecolor='white' if ht else c, lw=0, label=lab)
    ax.set_xticks(ix, [f'{float(x):.2f}' for x in xs]); ax.set_xlabel(xl); ax.set_ylim(0, 100); ax.set_ylabel('Reduction (%)')
hh, ll = axs[0].get_legend_handles_labels()
fig.legend(hh, ll, ncol=3, loc='upper center', bbox_to_anchor=(0.52, 1.0), frameon=False, handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / 'fig6.png', dpi=400); plt.close(fig)

# Fig. 7: mean HV per instance (six per size) and median over instances, tuned competitors
X = json.load(open(R / 'extra_summary.json'))['E8']
algs = [('CA-MOACS', BLUE, 'o'), ('NSGA-II+CALS', PURPLE, 'v'), ('NSGA-II', ORANGE, '^'), ('MOEA/D', GREEN, 's')]
fig, ax = plt.subplots(figsize=(3.3, 2.5)); rng = np.random.default_rng(0)
for g, N in enumerate([200, 500, 1000]):
    ks = [k for k in X if k.startswith(f'{N}|')]
    for j, (a, c, mk) in enumerate(algs):
        x0 = g + (j - 1.5) * 0.2; v = np.array([X[k][a]['hv'] for k in ks])
        ax.scatter(x0 + rng.uniform(-0.04, 0.04, v.size), v, s=10, marker=mk, color=c, edgecolor='none', label=a if g == 0 else None)
        ax.hlines(np.median(v), x0 - 0.08, x0 + 0.08, color='k', lw=1)
ax.set_xticks([0, 1, 2], ['200 tasks', '500 tasks', '1000 tasks']); ax.set_ylabel('Hypervolume (actual)'); ax.margins(x=0.04)
ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.28), frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.savefig(OUT / 'fig7.png', dpi=400); plt.close(fig)

DARK = '#374151'
from matplotlib.patches import FancyBboxPatch, Polygon
from camoacs.instance import make_instance
from camoacs.metrics import hv3d, Normaliser
from camoacs.algorithms import nondominated_mask
nd = lambda F: np.asarray(F)[nondominated_mask(np.asarray(F))]
REF = np.array([1.1] * 3)
COL = {'CA-MOACS': BLUE, 'NSGA-II': ORANGE, 'MOEA/D': GREEN}
MK = {'CA-MOACS': 'o', 'NSGA-II': '^', 'MOEA/D': 's'}
LSt = {'CA-MOACS': '-', 'NSGA-II': '--', 'MOEA/D': ':'}

# Fig. 1: vertical flowchart of the CA-MOACS loop (Section 4, Algorithm 1); no data
fig, ax = plt.subplots(figsize=(3.2, 5.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 112); ax.axis('off')
W, H, X = 64, 8.6, 56
def box(y, t, s_, hl=False):
    ax.add_patch(FancyBboxPatch((X - W / 2, y - H / 2), W, H, boxstyle='round,pad=0.3,rounding_size=1.2',
                                fc='#e8f0fe' if hl else 'white', ec=BLUE if hl else DARK, lw=1.2 if hl else 0.8))
    ax.text(X, y + 1.7, t, ha='center', va='center', fontsize=7.5, weight='bold'); ax.text(X, y - 2.0, s_, ha='center', va='center', fontsize=7)
def arr(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=0.8, shrinkA=0, shrinkB=0))
ys = [106, 94, 82, 70, 58, 46, 34]
labs = [('Pre-compute', r'$C_k$ and heuristics $\eta_k$'), ('Initialise', r'archive with 4 seeds; $\tau=\tau_0$'),
        ('Weight vectors', 'simplex lattice, one per ant'), ('Ants build schedules', 'feasible options, ACS rule'),
        ('Update Pareto archive', 'crowding-distance cut'), ('CALS local search', '3 members, own weights'),
        ('Global pheromone update', 'reset or archive deposit')]
for y, (t, s_) in zip(ys, labs): box(y, t, s_)
for a, b in zip(ys[:-1], ys[1:]): arr(X, a - H / 2 - 0.3, X, b + H / 2 + 0.3)
yd = 21; d = Polygon([[X - 20, yd], [X, yd + 5.5], [X + 20, yd], [X, yd - 5.5]], closed=True, fc='white', ec=DARK, lw=0.8); ax.add_patch(d)
ax.text(X, yd, 'Budget used?', ha='center', va='center', fontsize=7)
arr(X, ys[-1] - H / 2 - 0.3, X, yd + 5.7)
ax.plot([X - 20, 8, 8], [yd, yd, ys[3]], color=DARK, lw=0.8); arr(8, ys[3], X - W / 2 - 0.3, ys[3])
ax.text(10, (yd + ys[3]) / 2, 'no: next iteration', rotation=90, ha='left', va='center', fontsize=7)
box(6, 'Return the Pareto front', 'operator picks a schedule', hl=True)
arr(X, yd - 5.7, X, 6 + H / 2 + 0.3); ax.text(X + 1.5, 13.3, 'yes', fontsize=7)
fig.savefig(OUT / 'fig1.png', dpi=400); plt.close(fig)

# Fig. 2: actual and forecast CI of the eight sites, 15-16 April 2024 (500-task instance), sorted by window-mean CI
inst = make_instance(500, seed=22); order = np.argsort(inst.ci.mean(1))
fig, axs = plt.subplots(4, 2, figsize=(3.3, 4.4), sharex=True, sharey=True)
for ax, d in zip(axs.flat, order):
    ax.plot(inst.ci[d], color=DARK, lw=1.0, label='Actual'); ax.plot(inst.ci_fc[d], color=BLUE, lw=0.7, ls='--', label='Forecast')
    ax.set_title(f"{inst.names[d].split(' (')[0].replace('Sao', 'São')} · {inst.ci[d].mean():.0f}", fontsize=7, pad=2)
    ax.set_xlim(0, 47); ax.set_xticks([0, 12, 24, 36, 47], ['0', '12', '24', '36', '48'])
for ax in axs[-1]: ax.set_xlabel('Hour (UTC)')
fig.supylabel('CI (gCO$_2$e/kWh)', fontsize=8)
axs[0, 0].legend(loc='upper left', frameon=False, fontsize=6.5, handlelength=1.5)
fig.tight_layout(h_pad=0.4, w_pad=0.6); fig.savefig(OUT / 'fig2.png', dpi=400); plt.close(fig)

res = pickle.load(open(R / 'raw.pkl', 'rb'))
# Fig. 3: median-HV fronts (actual objectives) on 500 tasks; carbon-delay (top), carbon-cost (bottom)
E1 = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == 500]
norm = Normaliser([nd(r['F_act']) for r in E1])
fig, axs = plt.subplots(2, 1, figsize=(3.3, 4.6))
for alg in ['NSGA-II', 'MOEA/D', 'CA-MOACS']:
    rr = [r for r in E1 if r['alg'] == alg]
    hvs = [hv3d(norm(nd(r['F_act'])), REF) for r in rr]
    F = nd(rr[int(np.argsort(hvs)[len(hvs) // 2])]['F_act'])
    axs[0].scatter(F[:, 0], F[:, 2], s=8, marker=MK[alg], color=COL[alg], label=alg, alpha=.85, edgecolor='none')
    axs[1].scatter(F[:, 0], F[:, 1], s=8, marker=MK[alg], color=COL[alg], alpha=.85, edgecolor='none')
for g, m_ in [('FCFS-Nearest', 'X'), ('Greedy-Carbon-S', 'P'), ('Greedy-Carbon-ST', 'D')]:
    p = [r for r in E1 if r['alg'] == g][0]['F_act'][0]
    axs[0].scatter(p[0], p[2], marker=m_, s=24, color='k', label=g); axs[1].scatter(p[0], p[1], marker=m_, s=24, color='k')
axs[0].set_ylabel('Mean service delay (h)'); axs[1].set_ylabel('Electricity cost (USD)')
for ax in axs: ax.set_xlabel('Carbon (kgCO$_2$e)'); ax.margins(0.04)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.005), frameon=False, handletextpad=0.2, columnspacing=0.6, fontsize=6.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / 'fig3.png', dpi=400); plt.close(fig)

# Fig. 4: archive HV (forecast objectives) vs evaluations; mean +/- one sd over 20 runs, per size
fig, axs = plt.subplots(3, 1, figsize=(3.3, 4.2), sharex=True)
x = np.linspace(150, 1500, 10)
for ax, N in zip(axs, [200, 500, 1000]):
    rs = [r for r in res if r['kw'].get('exp') == 'E1' and r['N'] == N and r['alg'] in ('CA-MOACS', 'NSGA-II', 'MOEA/D')]
    nrm = Normaliser([np.asarray(f) for r in rs for _, f in r['snaps'] if len(f)] + [np.asarray(r['F_fc']) for r in rs])
    for alg in ['CA-MOACS', 'NSGA-II', 'MOEA/D']:
        C = np.array([np.interp(x, [e for e, _ in r['snaps']], [hv3d(nrm(nd(f)), REF) if len(f) else 0 for _, f in r['snaps']])
                      for r in rs if r['alg'] == alg])
        m_, s_ = C.mean(0), C.std(0, ddof=1)
        ax.plot(x, m_, color=COL[alg], ls=LSt[alg], lw=1.2, label=alg); ax.fill_between(x, m_ - s_, m_ + s_, color=COL[alg], alpha=.15, lw=0)
    ax.set_title(f'{N} tasks', fontsize=7, pad=2, loc='right')
    ax.set_ylabel('HV (forecast)')
axs[-1].set_xlabel('Evaluations')
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, ncol=3, loc='upper center', bbox_to_anchor=(0.55, 1.0), frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / 'fig4.png', dpi=400); plt.close(fig)
print('written', OUT)
