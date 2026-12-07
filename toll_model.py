"""
Bridge toll timing model: when to start tolling the Pensacola Bay Bridge, and at what level.

Implements the manuscript "When to toll a bridge" (Shuvro, Guo and Ozguven). Equation numbers in the
comments refer to that manuscript; the source paper and equation of each one are given beside it.

  Within-year travel market (one static equilibrium per hour and day type)
    Eq. 1-2   generalized cost, linear bridge delay ........ Li and Guo (2017), Eqs. 1, 3
    Eq. 3     exponential elastic demand, demand ~ N ....... Li and Guo (2017), Eq. 8; Guo et al. (2018), assumption 2
    Eq. 4     user equilibrium on two routes ............... Wardrop (1952)  (not in the three papers)
    Eq. 6-9   consumer surplus, revenue, collection cost,
              annual social welfare ........................ Guo et al. (2018) Eq. F.3; Li and Guo (2017) Eqs. 30-36
    Eq. 10-11 optimal toll and annual benefit B(N) ......... Li and Guo (2017) Eqs. 37-39
    Eq. 13    B(N) ~ b0 + b1 sqrt(N) + b2 N ................ form of Guo et al. (2023) Eqs. 9, 13 (fitted here)
  Timing under uncertainty and present bias
    Eq. 14-16 jump-diffusion demand ........................ Guo et al. (2023) Eqs. 18-20
    Eq. 17-19 expected payoff F(N) = l0 + l1 sqrt(N) + l2 N  Guo et al. (2023) Eqs. 21-29
    Eq. 23    characteristic equation ...................... Guo et al. (2023) Eq. 33; Guo et al. (2018) Eq. 28
    Eq. 26    time-consistent trigger N* ................... Guo et al. (2023) Eq. 40
    Eq. 29    naive trigger N^N ............................ Guo et al. (2018) Eq. 29, with a constant term
    Eq. 32    sophisticated trigger N^S .................... Guo et al. (2018) Eq. 38, with a constant term
    Eq. 33    myopic rule .................................. Li and Guo (2017) Eqs. 38, 40
    Eq. 34    deterministic benchmark ...................... Guo et al. (2023) Eqs. 14-17
    Eq. 35    cost of present bias

Simplifications in this dashboard (stated in the app as well):
  * the market is aggregated to one west-east origin-destination pair;
  * trips observed on the Garcon Point Bridge are held fixed (their toll revenue cancels in B(N)); travelers
    on the Pensacola Bay Bridge divert to Garcon Point only when the bridge's cost reaches the Garcon route
    cost, and the Garcon route is treated as uncongested;
  * one toll applies to all hours; trip start hour stands in for crossing hour;
  * in Eq. 13 the constant b0 is fixed at B(0) = -(fixed annual toll cost), and b1, b2 are fitted.

Solvers (all free, from SciPy): the hourly equilibrium is solved exactly with the Lambert W function
(scipy.special.lambertw); the toll level by bounded scalar optimization after a coarse grid
(scipy.optimize.minimize_scalar); roots and thresholds by Brent's method (scipy.optimize.brentq).

Data: data/market_hourly.csv, a sample of hourly market demand derived from INRIX trips (see data/README.md).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------------------- data
# Expanded INRIX west-east market trips, 3-16 Aug 2020, by trip start hour (format: data/README.md).
DATA_FILE = HERE / "data" / "market_hourly.csv"
COLUMNS = ["day_type", "hour", "garcon_point_veh", "pensacola_bay_veh"]
DAY_TYPES = ("weekday", "weekend")
DAYS_PER_YEAR = {"weekday": 261, "weekend": 104}

# Median route attributes of market trips (INRIX): length (km) and travel time (h)
ROUTE = dict(L2=27.22, T2=34.04 / 60, L1=63.04, T1=57.35 / 60)


def load_data(csv_text: str | None = None) -> pd.DataFrame | None:
    """Hourly market demand from csv_text if given, otherwise from data/market_hourly.csv.
    Returns None when neither is available."""
    if csv_text and csv_text.strip():
        df = pd.read_csv(io.StringIO(csv_text.strip()))
    elif DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
    else:
        return None
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing or len(df) != 48 or set(df.day_type) != set(DAY_TYPES):
        raise ValueError(f"Hourly data must have 48 rows (24 hours x weekday/weekend) and columns {COLUMNS}; "
                         f"missing {missing}, rows {len(df)}.")
    return df.sort_values(["day_type", "hour"]).reset_index(drop=True)[COLUMNS]


GARCON_TOLLS = {"$4.50 (FY2020 SunPass, data period)": 4.50, "$2.30 (SunPass, from 28 Sep 2025)": 2.30}


@dataclass(frozen=True)
class Params:
    # travel market (illustrative, to be calibrated)
    xi: float = 20.0            # value of time ($/h)
    cv: float = 0.20            # vehicle operating cost ($/km)
    omega: float = 0.04         # demand sensitivity (1/$)
    delay_min: float = 10.0     # bridge delay in the busiest observed hour (min): sets t_m in Eq. 2
    tau1: float = 4.50          # existing Garcon Point toll ($)
    c4: float = 0.10            # collection cost per transaction, Pensacola Bay Bridge ($)
    c4g: float = 0.10           # collection cost per transaction, Garcon Point ($)
    fixed_M: float = 2.0        # fixed + operating cost of the new toll ($M/yr): c0 + c3
    objective: str = "welfare"  # "welfare" (Eq. 9) or "revenue" (net toll revenue)
    # timing
    K_M: float = 10.0           # one-time capital cost ($M)
    Delta: float = 2.0          # implementation lag (yr)
    eta: float = 0.025          # demand drift
    sigma: float = 0.08         # demand volatility
    lamJ: float = 0.05          # jump intensity (per yr)
    U: float = -0.20            # relative jump size (downward)
    rho: float = 0.06           # discount rate (Guo et al. 2018 example)
    eps: float = 0.8            # present-bias factor (Guo et al. 2018 example)
    lam: float = 0.2            # arrival rate of new decision-makers (Guo et al. 2018 example)
    # computation
    n_grid: int = 15
    N_max: float = 5.0
    n_paths: int = 2000
    horizon: int = 50
    seed: int = 12345


# --------------------------------------------------------------------------- within-year market
class Market:
    """One equilibrium per hour and day type, vectorized over the 48 hours."""

    def __init__(self, p: Params, data: pd.DataFrame):
        self.p = p
        self.hours = data[["day_type", "hour"]].copy()
        self.v_obs = data.pensacola_bay_veh.to_numpy(float)
        self.g_obs = data.garcon_point_veh.to_numpy(float)
        self.days = data.day_type.map(DAYS_PER_YEAR).to_numpy(float)
        self.peak = float(self.v_obs.max())                              # busiest observed hour (veh/h)
        delay = max(p.delay_min, 0.01) / 60.0
        self.a = delay / self.peak                                       # t_m * bridge length (h per veh/h)
        median_flow = float(np.median(data.loc[data.day_type == "weekday", "pensacola_bay_veh"]))
        T2_free = ROUTE["T2"] - self.a * median_flow                     # free-flow part of T^0
        self.A2 = p.xi * T2_free + p.cv * ROUTE["L2"]                     # Eq. 1 without delay and toll
        self.c1 = p.xi * ROUTE["T1"] + p.cv * ROUTE["L1"] + p.tau1        # Garcon route cost
        mu_obs = self.A2 + p.xi * self.a * self.v_obs                     # observed cost, no toll on the bridge
        self.qbar0 = self.v_obs * np.exp(p.omega * mu_obs)               # Eq. 3 inverted at observed costs

    def equilibrium(self, N: float, tau: float):
        """Eqs. 1-4 for all 48 hours. Returns dict of arrays q, V1 (diverted to Garcon), V2, mu."""
        p, b = self.p, self.p.xi * self.a
        qb = N * self.qbar0
        A = self.A2 + tau
        # q_bar e^{-omega mu} = (mu - A)/b has the exact solution mu = A + W(omega b q_bar e^{-omega A}) / omega
        x = np.real(lambertw(p.omega * b * qb * np.exp(-p.omega * A))) / p.omega
        mu = A + x
        V2 = x / b
        V1 = np.zeros_like(mu)
        over = mu > self.c1                                              # Garcon route becomes used
        if over.any():
            mu = np.where(over, self.c1, mu)
            V2 = np.where(over, np.maximum(0.0, (self.c1 - A) / b), V2)
            q = qb * np.exp(-p.omega * mu)
            V1 = np.where(over, np.maximum(0.0, q - V2), 0.0)
        return dict(q=V1 + V2, V1=V1, V2=V2, mu=mu)

    def annual(self, N: float, tau: float) -> dict:
        """Eqs. 6-9 summed over the year. Garcon trips held fixed are omitted (they cancel in B)."""
        p = self.p
        e = self.equilibrium(N, tau)
        on = tau > 0
        cs = np.sum(self.days * e["q"]) / p.omega                        # Eq. 6
        rev2 = tau * np.sum(self.days * e["V2"])                         # Eq. 7, new toll
        garcon = (p.tau1 - p.c4g) * np.sum(self.days * e["V1"])          # diverted trips on Garcon
        trans = p.c4 * np.sum(self.days * e["V2"]) if on else 0.0        # Eq. 8, per transaction
        fixed = p.fixed_M * 1e6 if on else 0.0                           # Eq. 8, c0 + c3
        sw = cs + rev2 + garcon - trans - fixed                          # Eq. 9
        net_rev = rev2 - trans - fixed
        return dict(sw=sw, net_rev=net_rev, crossings=np.sum(self.days * e["V2"]),
                    diverted=np.sum(self.days * e["V1"]), trips=np.sum(self.days * e["q"]))

    def objective(self, N, tau):
        a = self.annual(N, tau)
        return a["net_rev"] if self.p.objective == "revenue" else a["sw"]

    def best_toll(self, N: float):
        """Eq. 10 (Algorithm 3): coarse grid, then SciPy bounded scalar optimization. Returns (tau*, B(N))."""
        grid = np.concatenate([np.arange(0.5, 10.0, 0.5), np.arange(10.0, 41.0, 1.0)])
        vals = [self.objective(N, t) for t in grid]
        i = int(np.argmax(vals))
        lo, hi = max(0.01, grid[i] - 1.0), grid[i] + 1.0
        res = minimize_scalar(lambda t: -self.objective(N, t), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-4))
        tau = float(res.x)
        base = 0.0 if self.p.objective == "revenue" else self.annual(N, 0.0)["sw"]
        return tau, self.objective(N, tau) - base                        # Eq. 11

    def hourly_table(self, N: float, tau: float) -> pd.DataFrame:
        e0, e = self.equilibrium(N, 0.0), self.equilibrium(N, tau)
        return pd.DataFrame(dict(day_type=self.hours.day_type, hour=self.hours.hour,
                                 bridge_no_toll=e0["V2"], bridge_with_toll=e["V2"],
                                 diverted_to_garcon=e["V1"], trips_given_up=e0["q"] - e["q"],
                                 garcon_observed=N * self.g_obs))


# ------------------------------------------------------------------------------ benefit function
def benefit_curve(p: Params, data: pd.DataFrame, progress=None) -> pd.DataFrame:
    m = Market(p, data)
    Ns = np.linspace(0.5, p.N_max, p.n_grid)
    rows = []
    for i, N in enumerate(Ns):
        rows.append((N, *m.best_toll(N)))
        if progress:
            progress((i + 1) / len(Ns), f"Optimizing the toll at demand level {i + 1} of {len(Ns)}")
    return pd.DataFrame(rows, columns=["N", "toll", "B"])


def fit_benefit(df: pd.DataFrame, p: Params) -> dict:
    """Eq. 13 with b0 fixed at B(0) = -(c0 + c3); b1, b2 by least squares."""
    b0 = -p.fixed_M * 1e6
    X = np.column_stack([np.sqrt(df.N), df.N])
    b, *_ = np.linalg.lstsq(X, df.B - b0, rcond=None)
    fit = b0 + X @ b
    ss, st = np.sum((df.B - fit) ** 2), np.sum((df.B - df.B.mean()) ** 2)
    return dict(beta=(b0, float(b[0]), float(b[1])), r2=float(1 - ss / st),
                max_err=float(np.max(np.abs(df.B - fit)) / np.max(np.abs(df.B))))


def B_fit(beta, N):
    return beta[0] + beta[1] * np.sqrt(N) + beta[2] * N


# ------------------------------------------------------------------------------ timing
def timing(beta, p: Params) -> dict:
    """Eqs. 17-32. Returns l's, roots b1 b2, thresholds and values; 'ok' False with a message if none."""
    EU = lambda g: (1 + p.U) ** g
    kappa = lambda j: (j / 2) * p.eta + p.sigma ** 2 / 2 * (j / 2) * (j / 2 - 1) + p.lamJ * (EU(j / 2) - 1)
    k1, k2 = kappa(1), kappa(2)
    out = dict(ok=True, msg="", k1=k1, k2=k2)
    if not (p.rho > k1 and p.rho > k2):
        return dict(out, ok=False, msg="The discount rate must exceed κ₁ and κ₂ (Eq. 19). Lower the growth or raise ρ.")
    K = p.K_M * 1e6
    l0 = beta[0] * math.exp(-p.rho * p.Delta) / p.rho - K                          # Eq. 19
    l1 = beta[1] * math.exp((k1 - p.rho) * p.Delta) / (p.rho - k1)
    l2 = beta[2] * math.exp((k2 - p.rho) * p.Delta) / (p.rho - k2)
    F = lambda N: l0 + l1 * math.sqrt(N) + l2 * N                                    # Eq. 18

    def broot(r):                                                                    # Eq. 23
        psi = lambda b: 0.5 * p.sigma ** 2 * b * (b - 1) + p.eta * b + p.lamJ * EU(b) - (p.lamJ + r)
        if psi(1.0) >= 0:
            return float("nan")
        hi = 2.0
        while psi(hi) < 0:
            hi *= 2
        return brentq(psi, 1.0, hi, xtol=1e-14)

    b1, b2 = broot(p.rho), broot(p.rho + p.lam)
    out.update(l0=l0, l1=l1, l2=l2, b1=b1, b2=b2, F=F)
    if not b1 > 1:
        return dict(out, ok=False, msg="No root b₁ > 1: needs η + λJ·E[U] < ρ (Guo et al. 2023, Eq. 34).")

    def trigger(b):                                                                  # Eq. 26 / 32
        if l2 <= 0:
            return float("nan")
        D = l1 ** 2 * (2 * b - 1) ** 2 - 16 * l0 * l2 * b * (b - 1)
        if D < 0:
            return float("nan")
        x = (l1 * (1 - 2 * b) + math.sqrt(D)) / (4 * l2 * (b - 1))
        return x * x if x > 0 else float("nan")

    Ns = trigger(b1)
    if not Ns > 0:
        return dict(out, ok=False, msg="No finite trigger: the fitted benefit does not grow with demand (l₂ ≤ 0), "
                                       "so the authority never tolls under these inputs.")
    a1 = F(Ns) / Ns ** b1
    bt = (1 - p.eps) * b2 + p.eps * b1
    NS = trigger(bt)
    g = lambda N: (b2 * l0 + (b2 - 0.5) * l1 * math.sqrt(N) + (b2 - 1) * l2 * N
                   - p.eps * a1 * (b2 - b1) * N ** b1)                               # Eq. 29
    if p.eps >= 1 or p.lam == 0:
        NN = Ns
    elif g(1e-9) < 0 <= g(Ns):
        NN = brentq(g, 1e-9, Ns, xtol=1e-12)
    else:
        NN = float("nan")
    value = lambda Ni: F(Ni) * (1 / Ni) ** b1 if Ni > 1 else F(1.0)                  # value at N0 = 1
    out.update(Nstar=Ns, NN=NN, NS=NS, a1=a1, bt=bt,
               value=dict(time_consistent=value(Ns), naive=value(NN), sophisticated=value(NS)),
               value_fn=value)
    return out


def myopic_trigger(beta, p: Params):
    """Eq. 33: smallest demand from which B(N) - K >= 0 for all higher N (capital charged in the first year)."""
    K = p.K_M * 1e6
    h = lambda N: float(B_fit(beta, N)) - K
    if h(50.0) < 0:
        return float("nan")
    low = minimize_scalar(h, bounds=(1e-6, 50.0), method="bounded").x       # B(N) may dip before it rises
    if h(low) >= 0:
        return float(1e-6)
    return float(brentq(h, low, 50.0, xtol=1e-10))


def deterministic_start(beta, p: Params):
    """Eq. 34: sigma = lambda_J = 0, best start year by search."""
    kd = lambda j: j / 2 * p.eta
    if p.rho <= kd(2):
        return float("nan")
    K = p.K_M * 1e6
    F = lambda N: (beta[0] * math.exp(-p.rho * p.Delta) / p.rho - K
                   + sum(beta[j] * math.exp((kd(j) - p.rho) * p.Delta) / (p.rho - kd(j)) * N ** (j / 2) for j in (1, 2)))
    obj = lambda t: math.exp(-p.rho * t) * F(math.exp(p.eta * t))
    ts = np.arange(0, 80.25, 0.25)
    i = int(np.argmax([obj(t) for t in ts]))
    res = minimize_scalar(lambda t: -obj(t), bounds=(max(0.0, ts[i] - 0.25), min(80.0, ts[i] + 0.25)), method="bounded")
    return float(res.x) if obj(res.x) > 0 else float("inf")


def simulate_starts(p: Params, thresholds: dict) -> pd.DataFrame:
    """Eq. 15 paths (monthly steps); first year each threshold is reached (Eq. 22)."""
    rng = np.random.default_rng(p.seed)
    dt, steps = 1 / 12, int(p.horizon * 12)
    S = p.n_paths
    x = np.zeros(S)
    first = {k: np.full(S, np.inf) for k in thresholds}
    for i in range(steps + 1):
        N = np.exp(x)
        for k, th in thresholds.items():
            if np.isfinite(th):
                hit = (N >= th) & np.isinf(first[k])
                first[k][hit] = i * dt
        x += (p.eta - p.sigma ** 2 / 2) * dt + p.sigma * math.sqrt(dt) * rng.standard_normal(S)
        jumps = rng.random(S) < p.lamJ * dt
        x[jumps] += math.log(1 + p.U)
    return pd.DataFrame(first)


# ------------------------------------------------------------------------------ everything
RULES = [
    ("time_consistent", "Time-consistent", "Eq. 26 · Guo et al. (2023) Eq. 40"),
    ("naive", "Naïve", "Eq. 29 · Guo et al. (2018) Eq. 29"),
    ("sophisticated", "Sophisticated", "Eq. 32 · Guo et al. (2018) Eq. 38"),
    ("myopic", "Myopic", "Eq. 33 · Li and Guo (2017) Eqs. 38, 40"),
]


def run(p: Params, data: pd.DataFrame, progress=None) -> dict:
    curve = benefit_curve(p, data, progress)
    at1 = Market(p, data).best_toll(1.0)
    fit = fit_benefit(curve, p)
    T = timing(fit["beta"], p)
    res = dict(params=p, curve=curve, toll_2020=at1[0], B_2020=at1[1], fit=fit, timing=T,
               myopic=float("nan"), det_start=float("nan"), starts=None, table=None)
    if not T["ok"]:
        return res
    NM = myopic_trigger(fit["beta"], p)
    th = dict(time_consistent=T["Nstar"], naive=T["NN"], sophisticated=T["NS"], myopic=NM)
    if progress:
        progress(1.0, "Simulating demand paths")
    starts = simulate_starts(p, th)
    vals = dict(T["value"])
    if np.isfinite(NM):
        vals["myopic"] = T["value_fn"](NM)
    rows = []
    for key, name, src in RULES:
        s = starts[key]
        thr = th[key]
        v = vals.get(key, float("nan"))
        rows.append(dict(rule=name, equation=src, trigger=thr,
                         median_start=float(np.median(s)) if np.isfinite(thr) else float("nan"),
                         started_by_20=float(np.mean(s <= 20)) if np.isfinite(thr) else float("nan"),
                         value=v, cost_of_bias=(vals["time_consistent"] - v) if key != "time_consistent" else 0.0))
    res.update(myopic=NM, det_start=deterministic_start(fit["beta"], p), starts=starts, table=pd.DataFrame(rows))
    return res


if __name__ == "__main__":
    data = load_data()
    if data is None:
        raise SystemExit(f"No data: {DATA_FILE} is missing.")
    r = run(Params(), data)
    print(f"toll at 2020 demand ${r['toll_2020']:.2f}, B = ${r['B_2020']/1e6:.2f}M/yr, fit R2 {r['fit']['r2']:.3f}")
    print(r["table"].to_string(index=False))
    print("deterministic start year:", r["det_start"])
