"""Geo-distributed cloud model and problem-instance generator for CA-MOACS.

Decision for every task i: an option j = (data centre d, start slot s).
All three objectives are additive over tasks, so each (task, option) pair has
pre-computed contributions:
    C1 : operational carbon (kg CO2e)  -- computed with forecast and with actual CI
    C2 : electricity cost (USD)
    C3 : service delay (hours) = queueing/deferral + network RTT + transfer time
Coupling between tasks is only through the per-slot core capacity of each DC.
"""
from dataclasses import dataclass
import numpy as np

# name, lat, lon, UTC offset, mean CI (gCO2e/kWh), solar amplitude, wind/variability sigma,
# PUE, mean electricity price (USD/kWh), relative server capacity, active power per server (W)
# Mean CI / solar / sigma are used only when ci_source="synthetic"; by default the actual hourly
# carbon intensity comes from Electricity Maps 2024 data (direct, location-based, gCO2eq/kWh).
DC_SPECS = [
    ("Toronto (CA-ON)",    43.65,  -79.38, -5.0,  58, 0.10, 0.25, 1.20, 0.080, 0.10, 260),
    ("Sao Paulo (BR-SP)", -23.55,  -46.63, -3.0,  67, 0.15, 0.20, 1.35, 0.110, 0.12, 275),
    ("Frankfurt (DE)",     50.11,    8.68,  1.0, 274, 0.35, 0.15, 1.28, 0.180, 0.14, 290),
    ("Virginia (US-E)",    38.95,  -77.45, -5.0, 321, 0.10, 0.08, 1.30, 0.085, 0.18, 300),
    ("California (US-W)",  37.34, -121.89, -8.0, 169, 0.55, 0.10, 1.25, 0.160, 0.14, 290),
    ("Singapore (SG)",      1.35,  103.82,  8.0, 367, 0.04, 0.04, 1.45, 0.140, 0.12, 320),
    ("Mumbai (IN)",        19.08,   72.88,  5.5, 680, 0.12, 0.05, 1.55, 0.090, 0.10, 340),
    ("Sydney (AU)",       -33.87,  151.21, 10.0, 500, 0.35, 0.10, 1.32, 0.120, 0.10, 305),
]
# Electricity Maps zone of each site (hourly 2024 data in camoacs/data/, ODbL licence)
EM_ZONES = ["CA-ON", "BR-SP", "DE-LU", "US-MIDA-PJM", "US-CAL-CISO", "SG", "IN-WE", "AU-NSW"]

E_NET_KWH_PER_GB = 0.03   # inter-region transfer energy (assumption, see paper)
BW_GBPS = 1.0             # inter-DC bandwidth available per transfer
LS_RTT_MAX_MS = 80.0      # latency bound for latency-sensitive tasks


def haversine_km(a_lat, a_lon, b_lat, b_lon):
    r = 6371.0
    p1, p2 = np.radians(a_lat), np.radians(b_lat)
    dphi, dl = p2 - p1, np.radians(b_lon - a_lon)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(h))


def _ar1(rng, n, sigma, phi):
    e = np.empty(n)
    e[0] = rng.normal(0, sigma)
    s = sigma * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + rng.normal(0, s)
    return e


@dataclass
class Instance:
    N: int
    D: int
    H: int
    names: list
    cap: np.ndarray
    ci: np.ndarray        # actual carbon intensity (D,H) gCO2e/kWh
    ci_fc: np.ndarray     # day-ahead forecast (D,H)
    price: np.ndarray     # (D,H) USD/kWh
    rtt: np.ndarray       # (D,D) ms
    pue: np.ndarray
    w_core: np.ndarray
    arr: np.ndarray
    l: np.ndarray
    c: np.ndarray
    dl: np.ndarray
    origin: np.ndarray
    ls: np.ndarray
    data: np.ndarray
    nopt: np.ndarray      # (N,)
    od: np.ndarray        # (N,Omax) DC of option
    os: np.ndarray        # (N,Omax) start slot of option
    base: np.ndarray      # (N,Omax) flat index d*H+s
    capo: np.ndarray      # (N,Omax) capacity of option's DC
    C1fc: np.ndarray
    C1: np.ndarray
    C2: np.ndarray
    C3: np.ndarray
    order: np.ndarray     # processing order (arrival, then deadline)


_EM_CACHE = {}


def load_em_ci(start="2024-04-15", H=48):
    """Actual hourly carbon intensity (D,H) for the window starting at `start` 00:00 UTC."""
    import os
    import pandas as pd
    rows = []
    for z in EM_ZONES:
        if z not in _EM_CACHE:
            f = os.path.join(os.path.dirname(__file__), "data", f"{z}_2024_hourly.csv")
            d = pd.read_csv(f, parse_dates=["Datetime (UTC)"])
            _EM_CACHE[z] = d.set_index("Datetime (UTC)")["Carbon Intensity gCO₂eq/kWh (direct)"].astype(float)
        ser = _EM_CACHE[z]
        t0 = pd.Timestamp(start)
        w = ser.loc[t0: t0 + pd.Timedelta(hours=H - 1)].interpolate().to_numpy()
        assert w.size == H, (z, start, w.size)
        rows.append(w)
    return np.maximum(np.array(rows), 1.0)


_PRICE_CACHE = {}
# Monday of the Alibaba 2020 trace used for each Monday window of 2024
TRACE_DAY = {"2024-01-15": "2020-01-13", "2024-04-15": "2020-04-13", "2024-07-15": "2020-07-13", "2024-10-14": "2020-10-12"}
CORES_PER_UNIT = 8   # one compute unit = an 8-vCPU slice of a server


def load_market_prices(start="2024-04-15", H=48):
    """Real hourly wholesale prices (USD/kWh, D x H), negative prices floored at zero."""
    import os
    import pandas as pd
    rows = []
    for z in EM_ZONES:
        if z not in _PRICE_CACHE:
            f = os.path.join(os.path.dirname(__file__), "data", f"{z}_prices_2024.csv")
            d = pd.read_csv(f)
            d["t"] = pd.to_datetime(d["Datetime (UTC)"], utc=True).dt.tz_localize(None).dt.floor("h")
            _PRICE_CACHE[z] = d.groupby("t")["Price (USD/MWh)"].mean()
        ser = _PRICE_CACHE[z]
        t0 = pd.Timestamp(start)
        w = ser.reindex(pd.date_range(t0, periods=H, freq="h")).interpolate().bfill().ffill().to_numpy()
        rows.append(w)
    return np.maximum(np.array(rows), 0.0) / 1000.0


def load_trace(start="2024-04-15"):
    import os
    import pandas as pd
    day = TRACE_DAY.get(start, "2020-04-13")
    return pd.read_csv(os.path.join(os.path.dirname(__file__), "data", f"alibaba2020_{day}.csv"))


def make_instance(N=500, seed=1, load=0.55, fc_err=0.10, H=48, H_arr=24, ci_source="em2024", start="2024-04-15",
                  workload="alibaba2020", prices="market2024", two_day=False):
    rng = np.random.default_rng(seed)
    D = len(DC_SPECS)
    names = [s[0] for s in DC_SPECS]
    lat = np.array([s[1] for s in DC_SPECS]); lon = np.array([s[2] for s in DC_SPECS])
    off = np.array([s[3] for s in DC_SPECS])
    pue = np.array([s[7] for s in DC_SPECS]); w_core = np.array([s[10] for s in DC_SPECS])
    if workload == "alibaba2020":
        w_core = w_core * CORES_PER_UNIT / 32.0

    # ---- carbon intensity (actual + forecast) and prices ----
    t = np.arange(H)
    ci = np.zeros((D, H)); ci_fc = np.zeros((D, H)); price = np.zeros((D, H))
    for d, s in enumerate(DC_SPECS):
        mean, amp, sig, p = s[4], s[5], s[6], s[8]
        local = (t + off[d]) % 24
        solar = np.clip(np.sin(np.pi * (local - 6) / 12), 0, None)
        base = mean / (1 - amp / np.pi)
        x = base * (1 - amp * solar) * (1 + _ar1(rng, H, sig, 0.9))
        ci[d] = np.clip(x, 0.3 * mean, None)
        if ci_source == "em2024":
            if d == 0:
                ci_real = load_em_ci(start, H)
            ci[d] = ci_real[d]
            mean = ci[d].mean()
        # always draw the forecast noise so that every fc_err value yields the same instance
        ci_fc[d] = np.clip(ci[d] * (1 + _ar1(rng, H, fc_err, 0.8)), 0.2 * mean, None)
        tou = np.where((local >= 17) & (local < 22), 1.35, np.where(local < 6, 0.80, 1.0))
        price[d] = p * tou

    if prices == "market2024":
        price = load_market_prices(start, H)

    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    rtt = 5.0 + 2 * dist / 200.0 * 1.4  # fibre ~200 km/ms, 1.4 route inflation

    # ---- tasks ----
    rel_cap = np.array([s[9] for s in DC_SPECS])
    origin = rng.choice(D, N, p=rel_cap / rel_cap.sum())
    ls = rng.random(N) < 0.30
    arr = np.empty(N, dtype=int)
    todo = np.arange(N)
    while todo.size:                       # diurnal arrivals in the user's local time
        cand = rng.integers(0, H_arr, todo.size)
        lh = (cand + off[origin[todo]]) % 24
        w = 0.35 + 0.65 * np.clip(np.sin(np.pi * (lh - 7) / 14), 0, None)
        ok = rng.random(todo.size) < w
        arr[todo[ok]] = cand[ok]
        todo = todo[~ok]
    l = np.where(ls, 1, rng.choice([1, 2, 3, 4, 6, 8], N, p=[.30, .25, .15, .12, .10, .08]))
    c = np.where(ls, rng.choice([1, 2, 4], N), rng.choice([2, 4, 8, 16], N, p=[.35, .30, .20, .15]))
    slack = rng.integers(2, 25, N)
    dl = np.where(ls, arr + 1, np.minimum(arr + l + slack, H))
    data = np.where(ls, 0.05, np.clip(rng.lognormal(np.log(1.5), 1.0, N), 0.05, 30.0))
    if workload == "alibaba2020":
        # real jobs from one Monday of the Alibaba PAI 2020 trace: arrival hour, duration, CPU use and data volume
        tr = load_trace(start)
        k = rng.choice(len(tr), N, replace=len(tr) < N)
        arr = tr["hour"].to_numpy()[k].astype(int)
        l = np.clip(np.ceil(tr["duration_min"].to_numpy()[k] / 60.0), 1, 8).astype(int)
        c = np.clip(np.ceil(tr["cpu_usage_pct"].to_numpy()[k] / 100.0 / CORES_PER_UNIT), 1, 8).astype(int)
        data = np.clip(tr["data_gb"].to_numpy()[k], 0.01, None)
        ls = (l == 1) & (rng.random(N) < 0.6)   # latency-sensitive tasks are drawn from the short jobs
        dl = np.where(ls, arr + 1, np.minimum(arr + l + slack, H))

    demand = float((c * l).sum())
    if two_day:
        # E13: a second cohort of N real trace jobs arriving on day 2 (same Monday profile shifted by 24 h).
        # Capacities stay those of the day-1 instance, so the second day is no longer idle; day-2 deadlines
        # get the same slack rule as day-1 jobs; the horizon is extended to 72 h (H=72) so that no deadline is truncated.
        r2 = np.random.default_rng(seed + 900000)
        tr = load_trace(start)
        k2 = r2.choice(len(tr), N, replace=len(tr) < N)
        arr2 = tr["hour"].to_numpy()[k2].astype(int) + 24
        l2 = np.minimum(np.clip(np.ceil(tr["duration_min"].to_numpy()[k2] / 60.0), 1, 8).astype(int), H - arr2)
        c2 = np.clip(np.ceil(tr["cpu_usage_pct"].to_numpy()[k2] / 100.0 / CORES_PER_UNIT), 1, 8).astype(int)
        data2 = np.clip(tr["data_gb"].to_numpy()[k2], 0.01, None)
        origin2 = r2.choice(D, N, p=rel_cap / rel_cap.sum())
        ls2 = (l2 == 1) & (r2.random(N) < 0.6)
        slack2 = r2.integers(2, 25, N)
        dl2 = np.where(ls2, arr2 + 1, np.minimum(arr2 + l2 + slack2, H))
        dl = np.minimum(dl, H - 24)   # day-1 jobs keep the deadlines of a 48-h horizon
    if two_day == 'control':          # same day-1 jobs and horizon, without the day-2 cohort
        pass
    elif two_day:
        arr = np.concatenate([arr, arr2]); l = np.concatenate([l, l2]); c = np.concatenate([c, c2])
        data = np.concatenate([data, data2]); origin = np.concatenate([origin, origin2]); ls = np.concatenate([ls, ls2])
        dl = np.concatenate([dl, dl2]); N = 2 * N
    cap = np.maximum(np.round(rel_cap / rel_cap.sum() * demand / (load * H_arr)), int(c.max())).astype(int)

    # ---- options and per-option contributions ----
    cum_fc = np.concatenate([np.zeros((D, 1)), np.cumsum(ci_fc, 1)], 1)
    cum_ci = np.concatenate([np.zeros((D, 1)), np.cumsum(ci, 1)], 1)
    cum_pr = np.concatenate([np.zeros((D, 1)), np.cumsum(price, 1)], 1)
    opts = []
    for i in range(N):
        ds = [d for d in range(D) if not (ls[i] and rtt[origin[i], d] > LS_RTT_MAX_MS)]
        ss = np.arange(arr[i], dl[i] - l[i] + 1)
        dd = np.repeat(ds, ss.size); st = np.tile(ss, len(ds))
        opts.append((dd, st))
    Omax = max(o[0].size for o in opts)
    shp = (N, Omax)
    od = np.zeros(shp, int); osl = np.zeros(shp, int)
    C1fc = np.full(shp, np.inf); C1 = np.full(shp, np.inf); C2 = np.full(shp, np.inf); C3 = np.full(shp, np.inf)
    nopt = np.zeros(N, int)
    for i, (dd, st) in enumerate(opts):
        n = dd.size; nopt[i] = n
        od[i, :n] = dd; osl[i, :n] = st
        pkw = c[i] * w_core[dd] / 1000.0 * pue[dd]                      # facility kW
        remote = dd != origin[i]
        net_kwh = E_NET_KWH_PER_GB * data[i] * remote
        C1fc[i, :n] = (pkw * (cum_fc[dd, st + l[i]] - cum_fc[dd, st]) + net_kwh * ci_fc[origin[i], arr[i]]) / 1000.0
        C1[i, :n] = (pkw * (cum_ci[dd, st + l[i]] - cum_ci[dd, st]) + net_kwh * ci[origin[i], arr[i]]) / 1000.0
        C2[i, :n] = pkw * (cum_pr[dd, st + l[i]] - cum_pr[dd, st])
        C3[i, :n] = (st - arr[i]) + rtt[origin[i], dd] / 3.6e6 + remote * data[i] * 8 / BW_GBPS / 3600.0
    base = od * H + osl
    capo = cap[od]
    order = np.lexsort((dl - arr, arr, ~ls))   # latency-sensitive first, then by arrival and slack
    return Instance(N, D, H, names, cap, ci, ci_fc, price, rtt, pue, w_core, arr, l, c, dl, origin, ls, data,
                    nopt, od, osl, base, capo, C1fc, C1, C2, C3, order)


def evaluate(inst, sol, actual=False):
    """sol: option index per task. Returns (f1 carbon kg, f2 cost USD, f3 mean delay h), overload core-hours."""
    idx = np.arange(inst.N)
    C1 = inst.C1 if actual else inst.C1fc
    f = np.array([C1[idx, sol].sum(), inst.C2[idx, sol].sum(), inst.C3[idx, sol].mean()])
    U = np.zeros(inst.D * inst.H)
    b = inst.base[idx, sol]
    for k in range(int(inst.l.max())):
        m = inst.l > k
        np.add.at(U, b[m] + k, inst.c[m])
    cv = np.clip(U - np.repeat(inst.cap, inst.H), 0, None).sum()
    return f, cv
