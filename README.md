# CA-MOACS — Carbon-Aware Multi-Objective Ant Colony System

Code accompanying the paper *"Carbon-Aware Task Scheduling in Geo-Distributed Cloud Data Centers Using a Multi-Objective Ant Colony System"*.

## Contents

| Path | What it is |
| --- | --- |
| `camoacs/instance.py` | Geo-distributed cloud model: 8 data centres, hourly carbon intensity (actual + forecast), prices, RTT, task generator, pre-computed per-option carbon / cost / delay, evaluation |
| `camoacs/algorithms.py` | CA-MOACS (proposed), NSGA-II, MOEA/D, weighted-sum ACS, ablations, greedy baselines |
| `camoacs/metrics.py` | Exact 3-D hypervolume, IGD, spacing, knee selection |
| `run_experiments.py` | Runs every experiment of the paper (E1 main comparison and ablation, E2 forecast error, E3 load, E4 parameter grid, E5 equal run time, E6 seasonal windows) |
| `analyze.py` | Indicators, Wilcoxon rank-sum tests, summary tables (`results/summary.json`, `results/summary.txt`) |
| `milp_gap.py` | Exact MILP optima (HiGHS via SciPy) for the optimality-gap table |
| `make_figures.py` | Figures 2–6 (PNG, 300 dpi) in `figures/` |
| `run_extra.py` | Revision experiments: E7 tuning of every algorithm on a separate instance, E8 six instances per size with tuned baselines and memetic NSGA-II+CALS, E9 equal run time, E10 4x budget |
| `audit.py`, `audit_lib.py` | Recompute every number of Tables 5-11 from the raw results with one selection rule (knee / min-carbon / delay budget chosen on forecast objectives, reported on actual CI), Holm-adjusted p-values and Vargha-Delaney A12 |
| `analyze_extra.py` | Analysis of E7 (`--tune`) and E8-E10 (`--main`) |
| `make_figures_revised.py` | Figures 2-7 of the revised manuscript (`figures_revised/`) |
| `results/` | Raw results (`raw.pkl`, `raw_E4.pkl`, `raw_E5.pkl`, `raw_E6.pkl`, `raw_E7.pkl`, `raw_E8_E9_E10.pkl`), MILP optima (`milp.json`) and the summaries used in the paper (`revised_summary.*`, `extra_summary.*`, `tuning.*`) |

## Requirements

Python ≥ 3.10, NumPy, SciPy, Pandas, Matplotlib (no other dependencies).

## Reproduce

```bash
python run_experiments.py --only=E4          # parameter grid (~4 min on 2 cores)
python run_experiments.py --only=E1,E2,E3    # main experiments (~30 min on 2 cores)
mv results/raw_E1_E2_E3.pkl results/raw.pkl
python run_experiments.py --only=E5          # equal run time (~9 min)
python run_experiments.py --only=E6          # seasonal windows (~3 min)
python analyze.py
python make_figures.py
# revision
python run_extra.py --phase=1 && python analyze_extra.py --tune     # tuning (~11 min)
python run_extra.py --phase=2 && python analyze_extra.py --main     # E8-E10 (~1 h)
python audit.py                                                     # Tables 5-11
python make_figures_revised.py                                      # Figures 2-7
```

Run every script from this folder with the folder on `PYTHONPATH`.

`python run_experiments.py --quick` runs a reduced version in about one minute.

## Real data used (all in `camoacs/data/`)

| Data | Source | Files |
| --- | --- | --- |
| Hourly carbon intensity 2024 (direct, location-based) | Electricity Maps datasets (ODbL), via the HPE SustainCluster repository | `<ZONE>_2024_hourly.csv` |
| Hourly wholesale electricity prices 2024 (USD/MWh) | IESO, ONS, ENTSO-E, PJM, CAISO, USEP, Indian exchange, AEMO, via SustainCluster | `<ZONE>_prices_2024.csv` |
| Real jobs (arrival hour, duration, CPU use, data volume) | Alibaba PAI 2020 cluster trace, via SustainCluster | `alibaba2020_<date>.csv` (four Mondays) |

Repository: https://github.com/HewlettPackard/sustain-cluster (folder `data/`).
Zones: CA-ON (Toronto), BR-SP (Sao Paulo), DE-LU (Frankfurt), US-MIDA-PJM (Virginia), US-CAL-CISO (California),
SG (Singapore), IN-WE (Mumbai; CI modelled by Electricity Maps), AU-NSW (Sydney).

Still synthetic: carbon-intensity *forecasts* (actual series + autocorrelated error, `fc_err`), user locations,
deadlines and latency classes of the jobs. Options: `make_instance(start=..., ci_source="em2024"|"synthetic",
prices="market2024"|"tou", workload="alibaba2020"|"synthetic")`.

## Minimal use

```python
from camoacs.instance import make_instance, evaluate
from camoacs.algorithms import camoacs
inst = make_instance(N=500, seed=22)                 # 500 tasks, 8 data centres
schedules, F_forecast, _ = camoacs(inst, seed=1, budget=1500)
for s in schedules[:3]:
    print(evaluate(inst, s, actual=True))           # (carbon kg, cost USD, mean delay h), overload
```

## Revision round 2 (published MOACO baselines, arrivals on both days, equal-time pheromone-free variant)

| Script | What it does |
|---|---|
| `camoacs/moaco.py` | P-ACO (Doerner et al. 2004) and MACS (Barán & Schaerer 2003) on the CA-MOACS construction graph, with or without CALS; MACS+CALS equals the final CA-MOACS; `variant="free"` is CA-MOACS without any pheromone computation |
| `run_round2.py --phase=T` | tuning of MACS+CALS and P-ACO+CALS on the tuning instance (add `--beta1` for the β = 1 settings) |
| `run_round2.py --phase=M` | E12 (main and 18 instances) and E13 (`make_instance(..., two_day=True, H=72)`) |
| `run_round2.py --phase=X` | E14, run serially: CA-MOACS timed first, then the other variants stopped at the same wall-clock time |
| `analyze_round2.py [--tune]` | writes `results/tuning_moaco.*` and `results/round2_summary.*` |

`results/raw_E12_E13_with_E13_48h.pkl` keeps the first attempt at E13 with a 48-h horizon, in which truncated
day-2 deadlines made even FCFS-Nearest infeasible; the reported E13 uses a 72-h horizon.

Data notes: the Electricity Maps zone IDs in the CI files are BR-CS (São Paulo) and DE (Frankfurt); the file names
BR-SP and DE-LU follow the price zones of the SustainCluster repository. Carbon-intensity data: Electricity Maps,
Open Database License (ODbL) — attribution required, derived databases share-alike.

## Final version (shared pheromone)

After round 2 the MACS pheromone model replaced the first, multi-pheromone design. `algorithms.camoacs()` now
defaults to `pheromone='shared'`, q0 = 0.98, beta = 3, rho = xi = 0.2; `pheromone='multi'` reproduces the first
version (ablation CA-MOACS-MP). `run_v2.py` re-runs every CA-MOACS experiment, `merge_v2.py` merges the runs into
the usual result files (first-version files are in `results/v1_multipheromone/`), and
`../work/ms/gen_v2.py` generates Sections 6–7 of the manuscript from the result files.
