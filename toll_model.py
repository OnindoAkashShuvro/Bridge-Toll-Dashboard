"""
Bridge toll timing model: whether, when and at what level to toll the Pensacola Bay Bridge.

Implements the manuscript "When to toll a bridge" (Shuvro, Guo and Ozguven). Equation numbers in the comments
refer to that manuscript; the source paper and equation of each one are given beside it.

Three scenarios (meeting of 9 Nov), each with its own annual objective and toll:
  Scenario 1  operator profit (both bridges): R1 + R2 - (C_A + C_M + c4 V2) - c4,1 V1 ........ Eq. 9a; Li and Guo (2017) Eqs. 30, 35;
                                                                                  Guo et al. (2018) Appendix F (producer surplus)
  Scenario 2  social welfare = consumer surplus + revenue - toll cost ......... Eq. 9b; Li and Guo (2017) Eq. 36
  Scenario 3  Mayor: minimize total cost TC = user cost (time + vehicle
              operating cost + tolls) + toll system cost, fixed demand ........ Eq. 9c; Guo et al. (2018) Eqs. 2-5 and
                                                                                  Appendix F; Guo et al. (2023) Eq. 7

Within-year market (one static equilibrium per hour and day type)
    Eq. 1-2   generalized cost, linear bridge delay ........ Li and Guo (2017), Eqs. 1, 3
    Eq. 3     exponential elastic demand, demand ~ N ....... Li and Guo (2017), Eq. 8; Guo et al. (2018), assumption 2
    Eq. 4     user equilibrium on two routes ............... Wardrop (1952)  (not in the three papers)
    Eq. 6-8   consumer surplus, revenue, toll system cost .. Guo et al. (2018) Eq. F.3; Li and Guo (2017) Eqs. 30-35
    Eq. 10-11 best toll and annual benefit B(N) ............ Li and Guo (2017) Eqs. 37-39
    Eq. 13    B(N) ~ b0 + b1 sqrt(N) + b2 N ................ form of Guo et al. (2023) Eqs. 9, 13 (fitted here)
Infinite horizon (continuous time)
    Eq. 14-19 jump-diffusion demand, payoff F(N) ........... Guo et al. (2023) Eqs. 18-29
    Eq. 20-32 present bias and triggers .................... Guo et al. (2018) Eqs. 15-38; Guo et al. (2023) Eqs. 33, 40
    Eq. 33-35 myopic rule, deterministic benchmark, cost of present bias
Finite horizon (discrete years, administrations of fixed length)
    Eq. 37-42 backward induction ........................... Li and Guo (2017) Eq. 36 discounting; Laibson (1997) discrete
                                                             quasi-hyperbolic weights as cited in Guo et al. (2018);
                                                             dynamic programming as in Dixit and Pindyck (1994)
Toll over time (Eq. 36): after the start, the toll is re-set every year to the scenario's best toll for that year's
demand (Li and Guo 2017, Definition 2: fixed location, adjustable toll level).

Simplifications in this dashboard (stated in the app as well):
  * the market is aggregated to one west-east origin-destination pair;
  * trips observed on the Garcon Point Bridge are held fixed; travelers on the Pensacola Bay Bridge divert to
    Garcon Point only when the bridge's cost reaches the Garcon route cost (Garcon treated as uncongested);
  * one toll applies to all hours; trip start hour stands in for crossing hour;
  * in Eq. 13 the constant b0 is fixed at B(0) (minus the annual toll system cost) and b1, b2 are fitted.

Solvers (all free, from SciPy): exact hourly equilibrium with the Lambert W function; toll level by a grid and
bounded scalar optimization; roots by Brent's method; finite horizon by backward induction on a demand lattice.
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
from scipy.stats import norm, poisson

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------------------- data
DATA_FILE = HERE / "data" / "market_hourly.csv"
COLUMNS = ["day_type", "hour", "garcon_point_veh", "pensacola_bay_veh"]
DAY_TYPES = ("weekday", "weekend")
DAYS_PER_YEAR = {"weekday": 261, "weekend": 104}
ROUTE = dict(L2=27.22, T2=34.04 / 60, L1=63.04, T1=57.35 / 60)   # INRIX market medians: km, h
GARCON_TOLLS = {"$4.50 (FY2020 SunPass, data period)": 4.50, "$2.30 (SunPass, from 28 Sep 2025)": 2.30}
VOT_WAGE_SHARE = 0.48   # Nakamura and Kockelman (2002), TR-A 36(5): value of time = 48% of the wage

SCENARIOS = {1: "Scenario 1: Profit maximization", 2: "Scenario 2: Social welfare maximization",
             3: "Scenario 3: Total cost minimization"}
AUTHORITIES = [("time_consistent", "Time-consistent"), ("naive", "Naïve"), ("sophisticated", "Sophisticated")]


def load_data(csv_text: str | None = None) -> pd.DataFrame | None:
    if csv_text and csv_text.strip():
        df = pd.read_csv(io.StringIO(csv_text.strip()))
        df = df.rename(columns={"alternative_route_veh": "garcon_point_veh", "bridge_veh": "pensacola_bay_veh"})
        df["day_type"] = df["day_type"].astype(str).str.strip().str.lower()
    elif DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
    else:
        return None
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing or len(df) != 48 or set(df.day_type) != set(DAY_TYPES):
        raise ValueError(f"Hourly data must have 48 rows and columns {COLUMNS}.")
    return df.sort_values(["day_type", "hour"]).reset_index(drop=True)[COLUMNS]


MODEL_VERSION = "2026-12-10a"   # app.py reloads this module when the version changes


@dataclass(frozen=True)
class Params:
    # travel market (illustrative, to be calibrated)
    xi: float = 20.0            # value of time ($/h)
    cv: float = 0.20            # vehicle operating cost ($/km)
    omega: float = 0.04         # demand sensitivity (1/$)
    delay_min: float = 10.0     # bridge delay in the busiest observed hour (min): sets t_m in Eq. 2
    tau1: float = 4.50          # existing Garcon Point toll ($)
    # route length (km) and travel time (min): bridge route (2) and alternative route (1); INRIX medians
    L2_km: float = ROUTE["L2"]
    T2_min: float = ROUTE["T2"] * 60
    L1_km: float = ROUTE["L1"]
    T1_min: float = ROUTE["T1"] * 60
    # toll system costs (meeting: C_P, C_M, C_A; Li and Guo 2017: c1+c2, c3, c0, c4)
    Cp_M: float = 10.0          # one-time capital and installation cost C_P ($M)
    Cm_M: float = 1.0           # annual operating and maintenance cost C_M ($M/yr)
    Ca_M: float = 1.0           # annual administration (fixed) cost C_A ($M/yr)
    c4: float = 0.10            # cost per toll transaction, Pensacola Bay Bridge ($)
    c4g: float = 0.10           # cost per toll transaction, Garcon Point ($)
    Delta: float = 2.0          # implementation lag (yr)
    # demand process
    eta: float = 0.025
    sigma: float = 0.08
    lamJ: float = 0.05
    U: float = -0.20
    # time preferences
    r: float = 0.06             # interest (discount) rate per year, 2%-11% in the meeting
    eps: float = 0.8            # present-bias factor (Guo et al. 2018 example)
    term: float = 4.0           # administration term (yr): fixed in the finite horizon, mean 1/lambda in the infinite one
    # horizon
    finite: bool = False
    H: int = 30
    # computation
    n_grid: int = 18
    N_max: float = 6.0
    n_paths: int = 2000
    sim_years: int = 50
    seed: int = 12345

    @property
    def rho(self):               # continuous rate equivalent to r
        return math.log(1 + self.r)

    @property
    def lam(self):
        return 1.0 / self.term

    @property
    def fixed(self):             # annual toll system cost C_A + C_M ($)
        return (self.Ca_M + self.Cm_M) * 1e6

    @property
    def K(self):
        return self.Cp_M * 1e6


# --------------------------------------------------------------------------- within-year market
class Market:
    """One equilibrium per hour and day type, vectorized over the 48 hours."""

    def __init__(self, p: Params, data: pd.DataFrame):
        self.p = p
        self.hours = data[["day_type", "hour"]].copy()
        self.v_obs = data.pensacola_bay_veh.to_numpy(float)
        self.g_obs = data.garcon_point_veh.to_numpy(float)
        self.days = data.day_type.map(DAYS_PER_YEAR).to_numpy(float)
        self.peak = float(self.v_obs.max())
        self.a = max(p.delay_min, 0.01) / 60.0 / self.peak                  # Eq. 2 slope (h per veh/h)
        median_flow = float(np.median(data.loc[data.day_type == "weekday", "pensacola_bay_veh"]))
        T2_free = max(p.T2_min / 60 - self.a * median_flow, 0.1 * p.T2_min / 60)
        self.A2 = p.xi * T2_free + p.cv * p.L2_km                         # Eq. 1 without delay and toll
        self.c1 = p.xi * p.T1_min / 60 + p.cv * p.L1_km + p.tau1            # Garcon route cost (incl. toll)
        self.b = p.xi * self.a
        mu_obs = self.A2 + self.b * self.v_obs
        self.qbar0 = self.v_obs * np.exp(p.omega * mu_obs)                   # Eq. 3 inverted at observed costs

    # ---- elastic demand (Scenarios 1 and 2)
    def equilibrium(self, N: float, tau: float):
        p, b = self.p, self.b
        qb = N * self.qbar0
        A = self.A2 + tau
        x = np.real(lambertw(p.omega * b * qb * np.exp(-p.omega * A))) / p.omega   # exact solution of Eqs. 2-3
        mu, V2 = A + x, x / b
        V1 = np.zeros_like(mu)
        over = mu > self.c1                                                  # Garcon route becomes used (Eq. 4)
        if over.any():
            mu = np.where(over, self.c1, mu)
            V2 = np.where(over, np.maximum(0.0, (self.c1 - A) / b), V2)
            q = qb * np.exp(-p.omega * mu)
            V1 = np.where(over, np.maximum(0.0, q - V2), 0.0)
        return dict(q=V1 + V2, V1=V1, V2=V2, mu=mu)

    # ---- fixed demand (Scenario 3: Guo et al. 2018, Appendix F)
    def equilibrium_fixed(self, N: float, tau: float):
        Q = self.equilibrium(N, 0.0)["q"]                                    # trips at no toll, held fixed
        A = self.A2 + tau
        all_bridge = A + self.b * Q <= self.c1
        V2 = np.where(all_bridge, Q, np.clip((self.c1 - A) / self.b, 0.0, Q))
        V1 = Q - V2
        mu = np.where(all_bridge, A + self.b * Q, self.c1)
        return dict(q=Q, V1=V1, V2=V2, mu=mu)

    def annual(self, N: float, tau: float) -> dict:
        """Annual totals for all three scenarios at demand N and toll tau (Garcon's observed trips omitted:
        they are the same with and without the new toll)."""
        p, D = self.p, self.days
        on = tau > 0
        e = self.equilibrium(N, tau)
        trans = p.c4 * np.sum(D * e["V2"]) if on else 0.0
        fixed = p.fixed if on else 0.0
        rev = tau * np.sum(D * e["V2"])                                      # Eq. 7, R2 (new toll)
        garcon = (p.tau1 - p.c4g) * np.sum(D * e["V1"])                      # R1 net of Bridge 1 transaction cost
        profit = rev + garcon - trans - fixed                                # Eq. 9a, one operator for both bridges
        cs = np.sum(D * e["q"]) / p.omega                                    # Eq. 6
        sw = cs + rev + garcon - trans - fixed                               # Eq. 9b
        f = self.equilibrium_fixed(N, tau)                                   # Eq. 9c
        user = np.sum(D * f["q"] * f["mu"])                                  # time + operating cost + tolls
        agency = (p.c4 * np.sum(D * f["V2"]) + p.fixed if on else 0.0) + p.c4g * np.sum(D * f["V1"])
        tc = user + agency
        return dict(profit=profit, sw=sw, tc=tc, revenue=rev, crossings=np.sum(D * e["V2"]),
                    diverted=np.sum(D * e["V1"]), trips=np.sum(D * e["q"]),
                    tc_user=user, tc_agency=agency, tc_crossings=np.sum(D * f["V2"]))

    def objective(self, scenario: int, N: float, tau: float) -> float:
        a = self.annual(N, tau)
        return {1: a["profit"], 2: a["sw"], 3: -a["tc"]}[scenario]

    def best_toll(self, scenario: int, N: float):
        """Eq. 10 for one scenario: grid, then SciPy bounded search. Returns (tau*, B(N)) with B from Eq. 11."""
        grid = np.concatenate([[0.05, 0.25], np.arange(0.5, 10.0, 0.5), np.arange(10.0, 41.0, 1.0)])
        vals = [self.objective(scenario, N, t) for t in grid]
        i = int(np.argmax(vals))
        lo, hi = max(0.01, grid[i] - 1.0), grid[i] + 1.0
        res = minimize_scalar(lambda t: -self.objective(scenario, N, t), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-4))
        tau = float(res.x)
        base = self.objective(scenario, N, 0.0)
        return tau, self.objective(scenario, N, tau) - base

    def hourly_table(self, N: float, tau: float) -> pd.DataFrame:
        e0, e = self.equilibrium(N, 0.0), self.equilibrium(N, tau)
        return pd.DataFrame(dict(day_type=self.hours.day_type, hour=self.hours.hour,
                                 bridge_no_toll=e0["V2"], bridge_with_toll=e["V2"],
                                 diverted_to_garcon=e["V1"], trips_given_up=e0["q"] - e["q"],
                                 garcon_observed=N * self.g_obs))


# ------------------------------------------------------------------------------ benefit function
def benefit_curve(p: Params, data: pd.DataFrame, scenario: int) -> pd.DataFrame:
    m = Market(p, data)
    Ns = np.linspace(0.25, p.N_max, p.n_grid)
    return pd.DataFrame([(N, *m.best_toll(scenario, N)) for N in Ns], columns=["N", "toll", "B"])


def fit_benefit(df: pd.DataFrame, p: Params) -> dict:
    """Eq. 13 with b0 fixed at B(0) = -(C_A + C_M); b1, b2 by least squares."""
    b0 = -p.fixed
    X = np.column_stack([np.sqrt(df.N), df.N])
    b, *_ = np.linalg.lstsq(X, df.B - b0, rcond=None)
    fit = b0 + X @ b
    ss, st = np.sum((df.B - fit) ** 2), np.sum((df.B - df.B.mean()) ** 2)
    return dict(beta=(b0, float(b[0]), float(b[1])), r2=float(1 - ss / st) if st > 0 else float("nan"),
                max_err=float(np.max(np.abs(df.B - fit)) / max(1.0, np.max(np.abs(df.B)))))


def B_fit(beta, N):
    return beta[0] + beta[1] * np.sqrt(N) + beta[2] * N


def B_interp(curve: pd.DataFrame, beta, N):
    """Computed B(N) inside the grid; Eq. 13 outside it."""
    N = np.asarray(N, float)
    inside = (N >= curve.N.iloc[0]) & (N <= curve.N.iloc[-1])
    return np.where(inside, np.interp(N, curve.N, curve.B), B_fit(beta, N))


def toll_interp(curve: pd.DataFrame, N):
    return np.interp(N, curve.N, curve.toll)


# ------------------------------------------------------------------------------ infinite horizon
def timing(beta, p: Params) -> dict:
    """Eqs. 17-32."""
    EU = lambda g: (1 + p.U) ** g
    kappa = lambda j: (j / 2) * p.eta + p.sigma ** 2 / 2 * (j / 2) * (j / 2 - 1) + p.lamJ * (EU(j / 2) - 1)
    k1, k2 = kappa(1), kappa(2)
    rho, lam = p.rho, p.lam
    out = dict(ok=True, msg="", k1=k1, k2=k2)
    if not (rho > k1 and rho > k2):
        return dict(out, ok=False, msg="Demand grows faster than the interest rate, so the value of tolling is unbounded: lower the growth or raise the interest rate.")
    l0 = beta[0] * math.exp(-rho * p.Delta) / rho - p.K                                # Eq. 19
    l1 = beta[1] * math.exp((k1 - rho) * p.Delta) / (rho - k1)
    l2 = beta[2] * math.exp((k2 - rho) * p.Delta) / (rho - k2)
    F = lambda N: l0 + l1 * math.sqrt(N) + l2 * N                                       # Eq. 18

    def broot(r):                                                                       # Eq. 23
        psi = lambda b: 0.5 * p.sigma ** 2 * b * (b - 1) + p.eta * b + p.lamJ * EU(b) - (p.lamJ + r)
        if psi(1.0) >= 0:
            return float("nan")
        hi = 2.0
        while psi(hi) < 0:
            hi *= 2
        return brentq(psi, 1.0, hi, xtol=1e-14)

    b1, b2 = broot(rho), broot(rho + lam)
    out.update(l0=l0, l1=l1, l2=l2, b1=b1, b2=b2, F=F)
    if not b1 > 1:
        return dict(out, ok=False, msg="Demand grows faster than the interest rate: lower the growth or raise the interest rate.")

    def trigger(b):                                                                     # Eq. 26 / 32
        if l2 <= 0:
            return float("nan")
        D = l1 ** 2 * (2 * b - 1) ** 2 - 16 * l0 * l2 * b * (b - 1)
        if D < 0:
            return float("nan")
        x = (l1 * (1 - 2 * b) + math.sqrt(D)) / (4 * l2 * (b - 1))
        return x * x if x > 0 else float("nan")

    Ns = trigger(b1)
    if not Ns > 0:
        return dict(out, ok=False, msg="Never toll: under this scenario the yearly benefit of tolling never grows "
                                       "enough to cover its cost, at any demand level.")
    a1 = F(Ns) / Ns ** b1
    bt = (1 - p.eps) * b2 + p.eps * b1
    NS = trigger(bt)
    g = lambda N: (b2 * l0 + (b2 - 0.5) * l1 * math.sqrt(N) + (b2 - 1) * l2 * N
                   - p.eps * a1 * (b2 - b1) * N ** b1)                                  # Eq. 29
    if p.eps >= 1:
        NN = Ns
    elif g(1e-9) < 0 <= g(Ns):
        NN = brentq(g, 1e-9, Ns, xtol=1e-12)
    else:
        NN = float("nan")
    value = lambda Ni: F(Ni) * (1 / Ni) ** b1 if Ni > 1 else F(1.0)
    out.update(Nstar=Ns, NN=NN, NS=NS, a1=a1, bt=bt,
               thresholds=dict(time_consistent=Ns, naive=NN, sophisticated=NS),
               value=dict(time_consistent=value(Ns), naive=value(NN), sophisticated=value(NS)), value_fn=value)
    return out


# ------------------------------------------------------------------------------ finite horizon
def lattice(p: Params, G: int = 301, lo: float = 0.02, hi: float = 30.0):
    """Log-demand grid and one-year transition matrix of the jump-diffusion (Eq. 15 over one year)."""
    x = np.linspace(math.log(lo), math.log(hi), G)
    edges = np.concatenate([[-np.inf], (x[:-1] + x[1:]) / 2, [np.inf]])
    P = np.zeros((G, G))
    nmax = 6
    w = poisson.pmf(np.arange(nmax + 1), p.lamJ)
    w = w / w.sum()
    for n in range(nmax + 1):
        m = (p.eta - p.sigma ** 2 / 2) + n * math.log(1 + p.U)
        cdf = norm.cdf((edges[None, :] - x[:, None] - m) / p.sigma)
        P += w[n] * np.diff(cdf, axis=1)
    return x, P / P.sum(axis=1, keepdims=True)


def finite_horizon(p: Params, curve: pd.DataFrame, beta) -> dict:
    """Eqs. 37-42: backward induction over years t = 0..H-1, administrations of fixed length p.term."""
    H, Ta, eps = int(p.H), max(1, int(round(p.term))), p.eps
    d = 1 / (1 + p.r)                                                       # Li and Guo (2017) Eq. 36 discounting
    lag = int(round(p.Delta))
    x, P = lattice(p)
    N = np.exp(x)
    B = B_interp(curve, beta, N)
    K = p.K

    def stop_payoff(weights):
        """S_t for all t: discounted weighted benefits from t + lag to H - 1, minus K (Eq. 38)."""
        R = np.zeros((H + 1, len(x)))
        for s in range(H - 1, -1, -1):
            R[s] = weights[s] * B + d * P @ R[s + 1]
        S = np.empty((H, len(x)))
        for t in range(H):
            if t + lag >= H:
                S[t] = -K
            else:
                v = R[t + lag]
                for _ in range(lag):
                    v = P @ v
                S[t] = d ** lag * v - K
        return S

    def weights_for(t):
        e = min((t // Ta + 1) * Ta, H)
        return np.array([1.0 if s < e else eps for s in range(H)])

    S_true = stop_payoff(np.ones(H))
    terms = sorted({(t // Ta) * Ta for t in range(H)})
    S_term = {t0: stop_payoff(weights_for(t0)) for t0 in terms}

    def true_value(stop):
        U = np.zeros((H + 1, len(x)))
        for t in range(H - 1, -1, -1):
            U[t] = np.where(stop[t], S_true[t], d * P @ U[t + 1])
        return U

    # time-consistent (Eq. 39)
    V = np.zeros((H + 1, len(x)))
    stop_tc = np.zeros((H, len(x)), bool)
    for t in range(H - 1, -1, -1):
        cont = d * P @ V[t + 1]
        stop_tc[t] = S_true[t] > cont
        V[t] = np.maximum(S_true[t], cont)

    # naive (Eq. 40): each administration plans as if later administrations shared its weights
    stop_nv = np.zeros((H, len(x)), bool)
    for t0 in terms:
        S = S_term[t0]
        J = np.zeros(len(x))
        Jt = {}
        for t in range(H - 1, t0 - 1, -1):
            cont = d * P @ J
            Jt[t] = cont
            J = np.maximum(S[t], cont)
        for t in range(t0, min(t0 + Ta, H)):
            stop_nv[t] = S[t] > Jt[t]

    # sophisticated (Eqs. 41-42): subgame-perfect, each administration anticipates the later ones
    stop_so = np.zeros((H, len(x)), bool)
    U_next, W_next = np.zeros(len(x)), np.zeros(len(x))
    for t in range(H - 1, -1, -1):
        t0 = (t // Ta) * Ta
        e = min(t0 + Ta, H)
        S = S_term[t0][t]
        cont = d * P @ W_next if t + 1 < e else eps * d * P @ U_next
        stop_so[t] = S > cont
        W_next = np.maximum(S, cont)
        U_next = np.where(stop_so[t], S_true[t], d * P @ U_next)

    i0 = int(np.argmin(np.abs(x)))                                          # N0 = 1
    pol = dict(time_consistent=stop_tc, naive=stop_nv, sophisticated=stop_so)
    values = {k: float(true_value(s)[0][i0]) for k, s in pol.items()}

    def thresholds(stop):
        th = np.full(H, np.inf)
        for t in range(H):
            if stop[t, -1]:
                bad = np.where(~stop[t])[0]
                th[t] = N[bad[-1] + 1] if len(bad) else N[0]
        return th

    return dict(thresholds={k: thresholds(s) for k, s in pol.items()}, values=values, value_tc=float(V[0][i0]))


# ------------------------------------------------------------------------------ simulation
def simulate_paths(p: Params, years: int) -> np.ndarray:
    """Monthly log-demand paths of Eq. 15 (rows: paths, columns: months 0..12*years)."""
    rng = np.random.default_rng(p.seed)
    steps, dt = int(years * 12), 1 / 12
    z = rng.standard_normal((p.n_paths, steps))
    jumps = rng.random((p.n_paths, steps)) < p.lamJ * dt
    inc = (p.eta - p.sigma ** 2 / 2) * dt + p.sigma * math.sqrt(dt) * z + jumps * math.log(1 + p.U)
    return np.concatenate([np.zeros((p.n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)


def start_years(p: Params, paths: np.ndarray, threshold) -> np.ndarray:
    """First time each path reaches the threshold (a number: monthly; an array per year: annual decisions)."""
    N = np.exp(paths)
    if np.ndim(threshold) == 0:
        if not np.isfinite(threshold):
            return np.full(len(N), np.inf)
        hit = N >= threshold
        return np.where(hit.any(axis=1), hit.argmax(axis=1) / 12.0, np.inf)
    th = np.asarray(threshold)
    Ny = N[:, ::12][:, :len(th)]
    hit = Ny >= th[None, :]
    return np.where(hit.any(axis=1), hit.argmax(axis=1).astype(float), np.inf)


def toll_paths(p: Params, paths: np.ndarray, starts: np.ndarray, curve: pd.DataFrame, years: int) -> np.ndarray:
    """Eq. 36: toll in each year = best toll for that year's demand, from the start plus the lag; 0 before."""
    Ny = np.exp(paths[:, ::12][:, :years])
    tolls = toll_interp(curve, Ny)
    t = np.arange(years)[None, :]
    active = t >= np.ceil(starts[:, None] + p.Delta)
    return np.where(active, tolls, 0.0)


# ------------------------------------------------------------------------------ everything
def run_scenario(p: Params, data: pd.DataFrame, scenario: int, paths: np.ndarray) -> dict:
    curve = benefit_curve(p, data, scenario)
    m = Market(p, data)
    at1 = m.best_toll(scenario, 1.0)
    fit = fit_benefit(curve, p)
    years = int(p.H) if p.finite else int(p.sim_years)
    res = dict(scenario=scenario, curve=curve, toll_2020=at1[0], B_2020=at1[1], fit=fit, ok=True, msg="",
               table=None, starts=None, tolls=None, years=years)
    rows, starts, tolls = [], {}, {}
    if p.finite:
        fh = finite_horizon(p, curve, fit["beta"])
        res["finite"] = fh
        for key, name in AUTHORITIES:
            th = fh["thresholds"][key]
            s = start_years(p, paths, th)
            starts[key], tolls[key] = s, toll_paths(p, paths, s, curve, years)
            v = fh["values"][key]
            rows.append(dict(authority=name, trigger=float(th[0]) if np.isfinite(th[0]) else float("nan"),
                             median_start=float(np.median(s)), started_share=float(np.mean(np.isfinite(s))),
                             value=v, cost_of_bias=fh["value_tc"] - v if key != "time_consistent" else 0.0))
        if all(not np.isfinite(fh["thresholds"][k]).any() for k, _ in AUTHORITIES):
            res.update(ok=False, msg=f"Never toll within {years} years: starting the toll never pays under this scenario.")
    else:
        T = timing(fit["beta"], p)
        res["timing"] = {k: v for k, v in T.items() if k not in ("F", "value_fn")}
        if not T["ok"]:
            res.update(ok=False, msg=T["msg"])
        for key, name in AUTHORITIES:
            th = T["thresholds"][key] if T["ok"] else float("nan")
            s = start_years(p, paths, th)
            starts[key], tolls[key] = s, toll_paths(p, paths, s, curve, years)
            v = T["value"][key] if T["ok"] else float("nan")
            rows.append(dict(authority=name, trigger=th,
                             median_start=float(np.median(s)) if T["ok"] else float("inf"),
                             started_share=float(np.mean(np.isfinite(s))) if T["ok"] else 0.0,
                             value=v, cost_of_bias=(T["value"]["time_consistent"] - v)
                             if T["ok"] and key != "time_consistent" else 0.0))
    res.update(table=pd.DataFrame(rows), starts=starts, tolls=tolls)
    return res


def run(p: Params, data: pd.DataFrame) -> dict:
    years = int(p.H) if p.finite else int(p.sim_years)
    paths = simulate_paths(p, years)
    return {sc: run_scenario(p, data, sc, paths) for sc in (1, 2, 3)}


if __name__ == "__main__":
    import time
    data = load_data()
    for fin in (False, True):
        t0 = time.time()
        R = run(Params(finite=fin), data)
        print(f"\n=== {'finite (30 yr)' if fin else 'infinite'} horizon, {time.time() - t0:.1f}s")
        for sc, r in R.items():
            print(SCENARIOS[sc], f"| toll at 2020 ${r['toll_2020']:.2f}, B ${r['B_2020'] / 1e6:.2f}M/yr, "
                  f"R2 {r['fit']['r2']:.3f}", "|", r["msg"])
            print(r["table"][["authority", "trigger", "median_start", "started_share", "value", "cost_of_bias"]]
                  .to_string(index=False))
