"""Calibrated bridge-toll timing model for the Pensacola Bay corridor (numerical results).

The code follows the manuscript "When to toll a bridge" (Sections 3-5):
  * within-year market: generalized cost (Eq. 1), linear bridge delay (Eq. 2), exponential elastic demand (Eq. 3),
    Wardrop user equilibrium on two routes (Eqs. 4-5), consumer surplus, revenue and toll system cost (Eqs. 6-8),
    three objectives (Eqs. 9a-9c), best toll and annual benefit (Eqs. 10-11), fitted benefit function (Eq. 13);
  * jump-diffusion demand (Eqs. 14-16), expected payoff of introducing the toll (Eqs. 17-19), quasi-hyperbolic
    authorities and thresholds (Eqs. 20-32), benchmarks and cost of present bias (Eqs. 33-35), toll path (Eq. 36),
    finite horizon (Eqs. 37-42) and asset-management measures (Eqs. 43-46).

Calibration (Section 5.6): every observed market trip is one origin-destination element w ("micro-OD") with its own
coordinates. Its observed route cost is computed from the fitted route time and distance; the cost of the route it
did not use is the observed cost plus the modelled cost difference between the two routes (never negative, so the
observed choice is an equilibrium). Potential demand is recovered by inverting Eq. (3) at the observed cost, so the
base-year model reproduces the observed hourly route flows exactly.

Solution methods (Section 4): the hourly equilibrium is solved exactly by a threshold (sorting) method that gives the
same solution as the convex program (5); Algorithm 2 (MSA) is implemented in `msa_cell` and used to verify it.
Algorithm 3 (grid + bounded golden-section refinement), Algorithm 4 (benefit fit, characteristic roots),
Algorithm 5 (thresholds, Monte Carlo) and Algorithm 6 (backward induction) follow the manuscript.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw
from scipy.stats import norm, poisson

import data_prep as dp

# ----------------------------------------------------------------------------- fixed geography (Wikipedia, 2026)
PBB = (30.395983, -87.185644)     # Pensacola Bay Bridge (US 98), length 4,765 m
GPB = (30.42139, -87.09083)       # Garcon Point Bridge (SR 281), length 5,616 m
EBB = (30.518947, -87.144069)     # I-10 Escambia Bay Bridge (waypoint for trips between the west side and SR 281)
DAYS = {"weekday": 261, "weekend": 104}
AUTH = ("time_consistent", "naive", "sophisticated")
AUTH_NAME = {"time_consistent": "Time-consistent", "naive": "Naïve", "sophisticated": "Sophisticated"}
SC_NAME = {1: "Profit maximization", 2: "Social welfare maximization", 3: "Total cost minimization"}


@dataclass(frozen=True)
class Params:
    # ---- travel market (2020 dollars)
    xi: float = 19.40 / 1.16 * 1.52     # value of time per vehicle-hour: USDOT (2024) $19.40/person-h (2023 $),
                                         # 1.52 persons/vehicle, deflated to 2020 $ by the USDOT factor 1.16
    cv: float = 0.56 / 1.16 / 1.609344  # vehicle operating cost per km: USDOT (2024) $0.56/mile (2023 $)
    omega: float = 0.10 / 4.50          # demand sensitivity (1/$): toll elasticity -0.10 (Hirschman et al., 1995)
                                         # at the existing $4.50 crossing toll
    tau1: float = 4.50                  # Garcon Point toll in the data period (SunPass, 2-axle)
    tau1_obs: float = 4.50              # toll travellers faced when the data were collected
    slope2: float = None                # PBB delay slope (min per veh/h, directional); None = estimate from INRIX
    slope1: float = 0.15 * (5.6165 / 88.5 * 60) / 1700.0   # Garcon: BPR secant, free-flow 88.5 km/h, 1,700 veh/h/dir
    # ---- toll system costs
    Cp: float = 5.0e6                   # one-time capital and installation C_P ($)
    Ca: float = 1.264e6 - 0.23 * 2.193e6  # administration C_A ($/yr): Garcon FY2019 operating expense less c4 x trans.
    Cm: float = 0.169e6                 # operating and maintenance C_M ($/yr): Garcon routine maintenance FY2011-2020
    c4: float = 0.23                    # cost per transaction, new toll (WSDOT 2007 lower bound)
    c41: float = 0.23                   # cost per transaction, Garcon Point
    Delta: float = 2.0                  # implementation lag (yr)
    # ---- demand process (estimated in `estimate_demand_process`)
    eta: float = 0.0
    sigma: float = 0.0
    lamJ: float = 0.0
    U: tuple = ((-0.08, 1.0),)          # jump sizes and probabilities
    # ---- time preferences and horizon
    r: float = 0.07
    eps: float = 0.8
    Ta: float = 4.0
    finite: bool = False
    H: int = 30
    # ---- computation
    N_grid: tuple = tuple(np.round(np.linspace(0.3, 4.0, 16), 4))
    tau_max: float = 30.0
    n_paths: int = 5000
    sim_years: int = 60
    seed: int = 20201215
    asset_life: float = 15.0            # used only by the annualized myopic rule
    tie_rule: str = "mirror"            # unexplained preference of trips whose observed route is modelled as dearer:
                                        # "mirror" = preferred by the modelled gap; "zero" = indifferent at base

    @property
    def rho(self):
        return math.log(1 + self.r)

    @property
    def lam(self):
        return 1.0 / self.Ta

    @property
    def fixed(self):
        return self.Ca + self.Cm

    def EU(self, g):
        return sum(p * (1 + u) ** g for u, p in self.U)


# ============================================================================ geometry and route-cost model
def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def end_class(side_, lon):
    """W = west of Escambia Bay; N = north of East Bay and east of Escambia Bay; E = east side."""
    if side_ in ("P", "EX_E"):
        return "E"
    if side_ in ("W", "EX_W"):
        return "W"
    if side_ == "N":
        return "N"
    return "W" if lon < EBB[1] else "N"          # EX_N


def via_distances(t: pd.DataFrame):
    """Waypoint (crow-fly) distance of each trip over Route 1 (Garcon Point) and Route 2 (Pensacola Bay)."""
    oc = [end_class(s, x) for s, x in zip(t.o_side, t.StartLocLon)]
    dc = [end_class(s, x) for s, x in zip(t.d_side, t.EndLocLon)]
    oe = np.array([c == "E" for c in oc])
    xl = np.where(oe, t.EndLocLat, t.StartLocLat); xo = np.where(oe, t.EndLocLon, t.StartLocLon)      # non-east end
    el = np.where(oe, t.StartLocLat, t.EndLocLat); eo = np.where(oe, t.StartLocLon, t.EndLocLon)      # east end
    xc = np.where(oe, dc, oc)
    isN = xc == "N"
    v2 = np.where(isN, hav(xl, xo, *EBB) + hav(*EBB, *PBB), hav(xl, xo, *PBB)) + hav(*PBB, el, eo)
    v1 = np.where(isN, hav(xl, xo, *GPB), hav(xl, xo, *EBB) + hav(*EBB, *GPB)) + hav(*GPB, el, eo)
    return v1, v2, xc


@dataclass
class RouteModel:
    k: dict          # circuity factor per route (observed distance / waypoint distance)
    a: dict          # time intercept (min)
    b: dict          # time per km (min/km)
    fit: dict        # fit statistics


def fit_route_model(m: pd.DataFrame) -> RouteModel:
    k, a, b, fit = {}, {}, {}, {}
    for r, v in (("Route 1", "via1"), ("Route 2", "via2")):
        s = m[m.Route == r]
        kk = float(np.sum(s.dist_km * s[v]) / np.sum(s[v] ** 2))
        X = np.c_[np.ones(len(s)), s.dist_km]
        coef, *_ = np.linalg.lstsq(X, s.dur_min, rcond=None)
        r2d = 1 - np.sum((s.dist_km - kk * s[v]) ** 2) / np.sum((s.dist_km - s.dist_km.mean()) ** 2)
        r2t = 1 - np.sum((s.dur_min - X @ coef) ** 2) / np.sum((s.dur_min - s.dur_min.mean()) ** 2)
        mape = float(np.median(np.abs(s.dist_km - kk * s[v]) / s.dist_km))
        k[r], a[r], b[r] = kk, float(coef[0]), float(coef[1])
        fit[r] = dict(n=len(s), k=kk, R2_distance=float(r2d), median_APE_distance=mape,
                      a_min=float(coef[0]), b_min_per_km=float(coef[1]), R2_time=float(r2t))
    return RouteModel(k, a, b, fit)


def estimate_delay_slope(m: pd.DataFrame, vol: pd.DataFrame, rm: RouteModel) -> dict:
    """Eq. (2) slope for the Pensacola Bay Bridge: OLS of route-2 trip time residual on directional hourly bridge
    volume with hour-by-day-type fixed effects (absorbing citywide time-of-day congestion)."""
    v = vol.set_index(["day_type", "hour", "south"])["Route 2"]
    s = m[m.Route == "Route 2"].copy()
    s["V"] = [v[(a, b, c)] for a, b, c in zip(s.day_type, s.hour, s.south)]
    s["res"] = s.dur_min - (rm.a["Route 2"] + rm.b["Route 2"] * s.dist_km)
    H = pd.get_dummies(s.hour.astype(str) + s.day_type).to_numpy(float)
    X = np.c_[s.V / 1000.0, s.south, H]
    coef, *_ = np.linalg.lstsq(X, s.res, rcond=None)
    e = s.res - X @ coef
    # cluster-robust (by day type, hour and direction) standard error
    XtX_inv = np.linalg.pinv(X.T @ X)
    g = s.day_type + s.hour.astype(str) + s.south.astype(str)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, idx in s.groupby(g).indices.items():
        sc = X[idx].T @ e.to_numpy()[idx]
        meat += np.outer(sc, sc)
    V = XtX_inv @ meat @ XtX_inv
    return dict(slope_min_per_1000vph=float(coef[0]), se_cluster=float(np.sqrt(V[0, 0])),
                se_ols=float(np.sqrt(XtX_inv[0, 0] * np.sum(e ** 2) / (len(s) - X.shape[1]))), n=len(s))


# ============================================================================ calibrated market
class Market:
    """Hourly directional cells (day type x hour x direction) with the micro-ODs of the selected segments."""

    def __init__(self, p: Params, segments=("market",), factors: dict | None = None, trips: pd.DataFrame | None = None,
                 slope2_est: float | None = None, rm: RouteModel | None = None, verbose=False):
        self.p = p
        f = factors or dp.expansion_factors()
        d = trips if trips is not None else dp.load_trips(f)
        if factors is not None:     # re-weight with the supplied factors
            key = d.Route.where(d.Route != "Both", "Route 2")
            d = d.assign(factor=[f[(r, t)] for r, t in zip(key, d.day_type)])
            d["vph"] = d.factor / d.day_type.map(dp.N_DAYS)
        vol = dp.bridge_volumes(d, f)
        d = d.copy()
        v1, v2, xc = via_distances(d)
        d["via1"], d["via2"], d["xclass"] = v1, v2, xc
        base = d[(d.segment == "market") & d.Route.isin(["Route 1", "Route 2"])]
        self.rm = rm or fit_route_model(base)
        self.delay = estimate_delay_slope(base, vol, self.rm)
        s2 = p.slope2 if p.slope2 is not None else (slope2_est if slope2_est is not None
                                                    else self.delay["slope_min_per_1000vph"] / 1000.0)
        self.slope2 = s2
        self.beta2 = p.xi * s2 / 60.0                  # $ per (veh/h) of directional volume, Eq. (2) in money
        self.beta1 = p.xi * p.slope1 / 60.0
        sel = d[d.segment.isin(segments) & d.Route.isin(["Route 1", "Route 2"])].copy()
        self.trips = sel
        # ---- modelled route costs (Eq. 1) on waypoint distances, and observed-route cost on observed distance
        rm_ = self.rm
        T = lambda r, km: (rm_.a[r] + rm_.b[r] * km) / 60.0
        dist1, dist2 = rm_.k["Route 1"] * sel.via1, rm_.k["Route 2"] * sel.via2
        L1m = p.xi * T("Route 1", dist1) + p.cv * dist1 + p.tau1_obs
        L2m = p.xi * T("Route 2", dist2) + p.cv * dist2
        on1 = (sel.Route == "Route 1").to_numpy()
        Lobs = (p.xi * T("Route 1", sel.dist_km) + p.cv * sel.dist_km + p.tau1_obs).where(on1, p.xi * T("Route 2", sel.dist_km) + p.cv * sel.dist_km)
        delta = np.where(on1, L2m - L1m, L1m - L2m)    # modelled cost of the other route minus the chosen one
        self.inconsistent = float(np.sum(sel.vph * (delta < 0)) / np.sum(sel.vph))
        self.inconsistent_by_route = {r: float(np.mean(delta[(sel.Route == r).to_numpy()] < 0)) for r in ("Route 1", "Route 2")}
        # ---- cells
        vv = vol.set_index(["day_type", "hour", "south"])
        cells = vol[["day_type", "hour", "south"]].copy().reset_index(drop=True)
        self.cells = cells
        C = len(cells)
        cid = {(a, b, c): i for i, (a, b, c) in enumerate(zip(cells.day_type, cells.hour, cells.south))}
        sel["cell"] = [cid[(a, b, c)] for a, b, c in zip(sel.day_type, sel.hour, sel.south)]
        # market flows by route in each cell (observed), background = all bridge traffic minus modelled flows
        mk1 = sel[on1].groupby("cell").vph.sum().reindex(range(C), fill_value=0).to_numpy()
        mk2 = sel[~on1].groupby("cell").vph.sum().reindex(range(C), fill_value=0).to_numpy()
        tot1 = vv["Route 1"].to_numpy()
        tot2 = vv["Route 2"].to_numpy()
        self.bg1 = np.maximum(tot1 - mk1, 0.0)
        self.bg2 = np.maximum(tot2 - mk2, 0.0)
        self.D1obs = self.beta1 * (mk1 + self.bg1)
        self.D2obs = self.beta2 * (mk2 + self.bg2)
        # average congestion cost already contained in the fitted route time (sample average over route-2 trips)
        mean_D2 = float(np.average(self.D2obs[sel.cell[~on1]], weights=sel.vph[~on1])) if (~on1).any() else 0.0
        mean_D1 = float(np.average(self.D1obs[sel.cell[on1]], weights=sel.vph[on1])) if on1.any() else 0.0
        # observed cell cost of the chosen route = route cost at average congestion - average + cell congestion
        cell = sel.cell.to_numpy()
        cong_obs = np.where(on1, self.D1obs[cell] - mean_D1, self.D2obs[cell] - mean_D2)
        cong_alt = np.where(on1, self.D2obs[cell] - mean_D2, self.D1obs[cell] - mean_D1)
        Lobs_cell = Lobs.to_numpy() + cong_obs
        delta_cell = delta + cong_alt - cong_obs              # modelled difference in this hour and direction
        self.inconsistent_cell = float(np.sum(sel.vph * (delta_cell < 0)) / np.sum(sel.vph))
        margin = np.abs(delta_cell) if p.tie_rule == "mirror" else np.maximum(delta_cell, 0.0)
        alt_cell = Lobs_cell + margin                         # the observed choice is an equilibrium
        # constants without congestion and without tolls (A_w1 excludes tau1, A_w2 excludes tau)
        L1c = np.where(on1, Lobs_cell, alt_cell)
        L2c = np.where(on1, alt_cell, Lobs_cell)
        A1 = L1c - p.tau1_obs - self.D1obs[cell]
        A2 = L2c - self.D2obs[cell]
        mu = np.minimum(L1c, L2c)
        qhat = sel.vph.to_numpy()
        qbar = qhat * np.exp(p.omega * mu)               # inversion of Eq. (3) at the observed cost (N0 = 1)
        sel["A1"], sel["A2"], sel["qbar"], sel["mu_obs"], sel["delta"] = A1, A2, qbar, mu, delta
        self.sel = sel
        # ---- padded arrays per cell, sorted by s0 = A1 - A2 (route 2 chosen when s > D2 - D1)
        n = int(sel.groupby("cell").size().max())
        self.n = n
        self.A1 = np.full((C, n), 0.0); self.A2 = np.full((C, n), 0.0)
        self.qb = np.zeros((C, n)); self.s0 = np.full((C, n), np.inf)
        self.obs_route = np.zeros((C, n), int); self.qhat = np.zeros((C, n))
        for c, g in sel.groupby("cell"):
            s0 = (g.A1 - g.A2).to_numpy()
            o = np.argsort(s0, kind="stable")
            k = len(g)
            self.A1[c, :k] = g.A1.to_numpy()[o]; self.A2[c, :k] = g.A2.to_numpy()[o]
            self.qb[c, :k] = g.qbar.to_numpy()[o]; self.s0[c, :k] = s0[o]
            self.obs_route[c, :k] = np.where(g.Route.to_numpy()[o] == "Route 1", 1, 2)
            self.qhat[c, :k] = g.vph.to_numpy()[o]
        self.days = cells.day_type.map(DAYS).to_numpy(float)
        self.mk1, self.mk2 = mk1, mk2
        if verbose:
            print("micro-ODs", len(sel), "cells", C, "max per cell", n, "inconsistent", self.inconsistent)

    # -------------------------------------------------------------------------------- equilibrium (exact)
    @staticmethod
    def _delay(beta, bg, S, om):
        """D solving D = beta (S e^{-om D} + bg): D = beta bg + W(om beta S e^{-om beta bg}) / om (Eqs. 2-3)."""
        z = om * beta * S * np.exp(-om * beta * bg)
        return beta * bg + np.real(lambertw(z)) / om

    def solve(self, N: float, tau: float, tau1: float | None = None, fixed_q: np.ndarray | None = None):
        """Exact equilibrium in every cell. Returns route flows (C x n) and link delay costs."""
        p = self.p
        tau1 = p.tau1 if tau1 is None else tau1
        om = p.omega
        s = self.s0 + tau1 - tau                                    # route 2 iff s > x = D2 - D1
        C, n = s.shape
        if fixed_q is None:
            c1 = N * self.qb * np.exp(-om * (self.A1 + tau1))
            c2 = N * self.qb * np.exp(-om * (self.A2 + tau))
        else:
            c1 = c2 = fixed_q
        S1 = np.concatenate([np.zeros((C, 1)), np.cumsum(c1, axis=1)], axis=1)            # first k on route 1
        S2 = np.concatenate([np.cumsum(c2[:, ::-1], axis=1)[:, ::-1], np.zeros((C, 1))], axis=1)
        b1, b2 = self.beta1, self.beta2
        BG1, BG2 = N * self.bg1, N * self.bg2              # background traffic grows with the demand level (A2)
        bg1, bg2 = BG1[:, None], BG2[:, None]
        if fixed_q is None:
            D1 = self._delay(b1, bg1, S1, om); D2 = self._delay(b2, bg2, S2, om)
        else:
            D1 = b1 * (S1 + bg1); D2 = b2 * (S2 + bg2)
        F = D2 - D1                                                  # x if the first k ODs use route 1
        s_ext = np.concatenate([s, np.full((C, 1), np.inf)], axis=1)
        ok = F <= s_ext
        k = ok.argmax(axis=1)                                        # smallest k with F_k <= s_k
        rows = np.arange(C)
        Fk = F[rows, k]
        s_prev = np.where(k > 0, s_ext[rows, np.maximum(k - 1, 0)], -np.inf)
        interior = Fk > s_prev
        phi = np.zeros(C)                                            # share of the tied OD (position k-1) on route 2
        D1s, D2s = D1[rows, k].copy(), D2[rows, k].copy()
        need = ~interior
        if need.any():
            r_ = rows[need]; j = k[need] - 1
            lo, hi = np.zeros(len(r_)), np.ones(len(r_))
            S2b, S1b = S2[r_, k[need]], S1[r_, j]
            cj1, cj2, sj = c1[r_, j], c2[r_, j], s[r_, j]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if fixed_q is None:
                    d2 = self._delay(b2, BG2[r_], S2b + mid * cj2, om)
                    d1 = self._delay(b1, BG1[r_], S1b + (1 - mid) * cj1, om)
                else:
                    d2 = b2 * (S2b + mid * cj2 + BG2[r_]); d1 = b1 * (S1b + (1 - mid) * cj1 + BG1[r_])
                g = d2 - d1 - sj
                lo = np.where(g < 0, mid, lo); hi = np.where(g < 0, hi, mid)
            ph = 0.5 * (lo + hi)
            phi[need] = ph
            if fixed_q is None:
                D2s[need] = self._delay(b2, BG2[r_], S2b + ph * cj2, om)
                D1s[need] = self._delay(b1, BG1[r_], S1b + (1 - ph) * cj1, om)
            else:
                D2s[need] = b2 * (S2b + ph * cj2 + BG2[r_]); D1s[need] = b1 * (S1b + (1 - ph) * cj1 + BG1[r_])
        idx = np.arange(n)[None, :]
        on2 = idx >= k[:, None]                                       # positions >= k use route 2
        share2 = on2.astype(float)
        tie = (~interior)
        share2[rows[tie], k[tie] - 1] = phi[tie]
        if fixed_q is None:
            f2 = c2 * np.exp(-om * D2s[:, None]); f1 = c1 * np.exp(-om * D1s[:, None])
        else:
            f2 = f1 = fixed_q
        v2 = share2 * f2
        v1 = (1 - share2) * f1
        L1 = self.A1 + tau1 + D1s[:, None]
        L2 = self.A2 + tau + D2s[:, None]
        mu = np.where(share2 >= 1, L2, np.where(share2 <= 0, L1, L2))
        return dict(v1=v1, v2=v2, q=v1 + v2, D1=D1s, D2=D2s, mu=mu, L1=L1, L2=L2)

    # -------------------------------------------------------------------------------- annual measures
    def annual(self, N: float, tau: float, tau1: float | None = None, need_tc: bool = True) -> dict:
        p = self.p
        tau1 = p.tau1 if tau1 is None else tau1
        on = tau > 0
        e = self.solve(N, tau, tau1)
        D = self.days
        V1 = float(np.sum(D * e["v1"].sum(1))); V2 = float(np.sum(D * e["v2"].sum(1)))
        Q = V1 + V2
        bgcost = float(np.sum(D * N * (e["D2"] * self.bg2 + e["D1"] * self.bg1)))  # background users' delay cost
        cs = float(np.sum(D * e["q"].sum(1))) / p.omega                           # Eq. (6)
        R1, R2 = tau1 * V1, tau * V2                                              # Eq. (7)
        PhiC = (p.Ca + p.Cm + p.c4 * V2) if on else 0.0                           # Eq. (8)
        G1 = R1 + R2 - PhiC - p.c41 * V1                                          # Eq. (9a)
        G2 = cs - bgcost + R1 + R2 - p.c41 * V1 - PhiC                            # Eq. (9b)
        uc = float(np.sum(D * np.sum(e["v1"] * e["L1"] + e["v2"] * e["L2"], 1)))  # user generalized cost, Eq. (45)
        out = dict(V1=V1, V2=V2, Q=Q, CS=cs, R1=R1, R2=R2, PhiC=PhiC, G1=G1, G2=G2, UC=uc, bgcost=bgcost,
                   NR=R2 - PhiC, CR=(R2 / PhiC) if PhiC > 0 else np.nan)
        if need_tc:
            q0 = self.solve(N, 0.0, tau1)["q"]                                    # no-toll demand held fixed
            f = self.solve(N, tau, tau1, fixed_q=q0)
            V1f = float(np.sum(D * f["v1"].sum(1))); V2f = float(np.sum(D * f["v2"].sum(1)))
            user = float(np.sum(D * np.sum(f["v1"] * f["L1"] + f["v2"] * f["L2"], 1)))
            bgf = float(np.sum(D * N * (f["D2"] * self.bg2 + f["D1"] * self.bg1)))
            agency = ((p.Ca + p.Cm + p.c4 * V2f) if on else 0.0) + p.c41 * V1f
            out.update(TC=user + bgf + agency, G3=-(user + bgf + agency), V1f=V1f, V2f=V2f)
        return out

    def objective(self, sc: int, N: float, tau: float, tau1=None) -> float:
        a = self.annual(N, tau, tau1, need_tc=(sc == 3))
        return a[f"G{sc}"]

    def best_toll(self, sc: int, N: float, tau1=None, step: float = 0.25):
        """Algorithm 3: coarse grid then bounded golden-section (Brent) refinement. Returns (tau*, B, G(0))."""
        p = self.p
        G0 = self.objective(sc, N, 0.0, tau1)
        grid = np.arange(step, p.tau_max + 1e-9, step)
        vals = np.array([self.objective(sc, N, t, tau1) for t in grid])
        i = int(np.argmax(vals))
        lo, hi = max(1e-3, grid[i] - step), min(p.tau_max, grid[i] + step)
        res = minimize_scalar(lambda t: -self.objective(sc, N, t, tau1), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-3))
        t = float(res.x); Gt = -float(res.fun)
        if vals[i] > Gt:
            t, Gt = float(grid[i]), float(vals[i])
        return t, Gt - G0, G0


# ============================================================================ Algorithm 2 (MSA), verification
def msa_cell(mk: Market, c: int, N: float, tau: float, tau1: float, iters: int = 20000, tol: float = 1e-5):
    p = mk.p
    k = np.isfinite(mk.s0[c]); A1, A2, qb = mk.A1[c, k], mk.A2[c, k], mk.qb[c, k] * N
    v1 = np.zeros(k.sum()); v2 = np.zeros(k.sum())
    for it in range(1, iters + 1):
        D1 = mk.beta1 * (v1.sum() + N * mk.bg1[c]); D2 = mk.beta2 * (v2.sum() + N * mk.bg2[c])
        L1, L2 = A1 + tau1 + D1, A2 + tau + D2
        mu = np.minimum(L1, L2); q = qb * np.exp(-p.omega * mu)
        y1 = np.where(L1 < L2, q, 0.0); y2 = np.where(L1 < L2, 0.0, q)
        v1 += (y1 - v1) / it; v2 += (y2 - v2) / it
        if it % 50 == 0:
            D1 = mk.beta1 * (v1.sum() + N * mk.bg1[c]); D2 = mk.beta2 * (v2.sum() + N * mk.bg2[c])
            L1, L2 = A1 + tau1 + D1, A2 + tau + D2
            mu = np.minimum(L1, L2)
            gap = np.sum(v1 * (L1 - mu) + v2 * (L2 - mu)) / max(np.sum(v1 * L1 + v2 * L2), 1e-12)
            res = np.max(np.abs(qb * np.exp(-p.omega * mu) - v1 - v2) / np.maximum(qb * np.exp(-p.omega * mu), 1e-12))
            if gap < tol and res < tol:
                break
    return dict(V1=v1.sum(), V2=v2.sum(), iters=it, gap=gap, resid=res)


# ============================================================================ benefit function (Algorithm 4)
def benefit_curve(mk: Market, sc: int, tau1=None) -> pd.DataFrame:
    """B(N) on the demand grid (Algorithm 4, step 1) with the market outcome at the best toll and at no toll."""
    rows = []
    for N in mk.p.N_grid:
        t, B, G0 = mk.best_toll(sc, float(N), tau1)
        a = mk.annual(float(N), t, tau1)
        a0 = mk.annual(float(N), 0.0, tau1)
        rows.append(dict(N=float(N), toll=t, B=B, G0=G0, V1=a["V1"], V2=a["V2"], Q=a["Q"], R1=a["R1"], R2=a["R2"],
                         PhiC=a["PhiC"], NR=a["NR"], CR=a["CR"], UC=a["UC"], dCS=a["CS"] - a0["CS"],
                         dbg=a["bgcost"] - a0["bgcost"], dTC=a["TC"] - a0["TC"], V1_0=a0["V1"], V2_0=a0["V2"],
                         Q_0=a0["Q"], UC_0=a0["UC"], dG1=a["G1"] - a0["G1"], dG2=a["G2"] - a0["G2"]))
    return pd.DataFrame(rows)


def fit_benefit(curve: pd.DataFrame, p: Params) -> dict:
    """Eq. (13) with beta0 = -(C_A + C_M) and beta1, beta2 by least squares."""
    b0 = -p.fixed
    X = np.column_stack([np.sqrt(curve.N), curve.N])
    b, *_ = np.linalg.lstsq(X, curve.B - b0, rcond=None)
    fit = b0 + X @ b
    ss, st = np.sum((curve.B - fit) ** 2), np.sum((curve.B - curve.B.mean()) ** 2)
    return dict(beta=(b0, float(b[0]), float(b[1])), r2=float(1 - ss / st) if st > 0 else float("nan"),
                max_rel_err=float(np.max(np.abs(curve.B - fit)) / max(1.0, np.max(np.abs(curve.B)))))


def B_fit(beta, N):
    return beta[0] + beta[1] * np.sqrt(N) + beta[2] * N


def B_interp(curve, beta, N):
    N = np.asarray(N, float)
    inside = (N >= curve.N.iloc[0]) & (N <= curve.N.iloc[-1])
    return np.where(inside, np.interp(N, curve.N, curve.B), B_fit(beta, N))


# ============================================================================ demand process (Algorithm 4, step 3)
AADT = {  # Pensacola Bay Bridge, FDOT site 580261 (two-way AADT)
    2013: 51831, 2014: 53281, 2015: 49166, 2016: 54156, 2017: 56835, 2018: 57500,   # FL-AL TPO CMP (2020), App. B
    2020: 56000, 2021: 54500, 2022: 55000, 2023: 57500, 2024: 58000, 2025: 58000}   # FDOT TDA historical AADT


def estimate_demand_process() -> dict:
    """Diffusion part from year-to-year log changes in undisturbed years; jump part from identified events.
    Undisturbed pairs: 2013-2018 and 2023-2025 (2019 missing; 2020-2022 affected by Hurricane Sally closure
    and single-span operation until February 2023)."""
    pairs = [(y, y + 1) for y in range(2013, 2018)] + [(2023, 2024), (2024, 2025)]
    dl = np.array([math.log(AADT[b] / AADT[a]) for a, b in pairs])
    sigma = float(np.std(dl, ddof=1))
    m = float(np.mean(dl))                         # E[d ln N] = eta - sigma^2/2 in years without jumps
    eta = m + sigma ** 2 / 2
    # jump size: 2018 -> 2022 shortfall relative to the diffusion trend (Sally closure Sep 2020 - May 2021)
    U = AADT[2022] / (AADT[2018] * math.exp(4 * m)) - 1
    lamJ = 2 / 26                                  # corridor-disrupting hurricanes 2000-2025: Ivan (2004), Sally (2020)
    return dict(eta=eta, sigma=sigma, mean_dlnN=m, U=U, lamJ=lamJ, n_pairs=len(pairs),
                changes=dict(zip([f"{a}-{b}" for a, b in pairs], np.round(dl, 4))))


# ============================================================================ infinite horizon (Eqs. 17-32)
def timing(beta, p: Params) -> dict:
    kappa = lambda j: (j / 2) * p.eta + p.sigma ** 2 / 2 * (j / 2) * (j / 2 - 1) + p.lamJ * (p.EU(j / 2) - 1)
    k1, k2 = kappa(1), kappa(2)
    rho, lam = p.rho, p.lam
    out = dict(ok=True, msg="", k1=k1, k2=k2)
    if not (rho > k1 and rho > k2):
        return dict(out, ok=False, msg="rho <= kappa")
    l0 = beta[0] * math.exp(-rho * p.Delta) / rho - p.Cp                            # Eq. (19)
    l1 = beta[1] * math.exp((k1 - rho) * p.Delta) / (rho - k1)
    l2 = beta[2] * math.exp((k2 - rho) * p.Delta) / (rho - k2)
    F = lambda N: l0 + l1 * math.sqrt(N) + l2 * N                                  # Eq. (18)

    def broot(r):                                                                  # Eq. (23)
        psi = lambda b: 0.5 * p.sigma ** 2 * b * (b - 1) + p.eta * b + p.lamJ * p.EU(b) - (p.lamJ + r)
        if psi(1.0) >= 0:
            return float("nan")
        hi = 2.0
        while psi(hi) < 0:
            hi *= 2
        return brentq(psi, 1.0, hi, xtol=1e-14)

    b1, b2 = broot(rho), broot(rho + lam)
    out.update(l0=l0, l1=l1, l2=l2, b1=b1, b2=b2)
    if not b1 > 1:
        return dict(out, ok=False, msg="b1 <= 1")

    def trigger(b):                                                                # Eqs. (26), (32)
        if l2 <= 0:
            return float("nan")
        D = l1 ** 2 * (2 * b - 1) ** 2 - 16 * l0 * l2 * b * (b - 1)
        if D < 0:
            return float("nan")
        x = (l1 * (1 - 2 * b) + math.sqrt(D)) / (4 * l2 * (b - 1))
        return x * x if x > 0 else float("nan")

    Ns = trigger(b1)
    if not Ns > 0:
        return dict(out, ok=False, msg="never: F(N) never positive")
    a1 = F(Ns) / Ns ** b1
    bt = (1 - p.eps) * b2 + p.eps * b1
    NS = trigger(bt)
    g = lambda N: (b2 * l0 + (b2 - 0.5) * l1 * math.sqrt(N) + (b2 - 1) * l2 * N - p.eps * a1 * (b2 - b1) * N ** b1)
    if p.eps >= 1:
        NN = Ns
    elif g(1e-9) < 0 <= g(Ns):
        NN = brentq(g, 1e-9, Ns, xtol=1e-12)                                     # Eq. (29)
    else:
        NN = float("nan")
    V0 = F(Ns) * (1.0 / Ns) ** b1 if Ns > 1 else F(1.0)                          # V(N0), N0 = 1
    def value(Ni):                                                                # value of a threshold policy
        if not np.isfinite(Ni):
            return float("nan")
        return F(Ni) * (1.0 / Ni) ** b1 if Ni > 1 else F(1.0)
    L = {k: V0 - value(v) for k, v in (("naive", NN), ("sophisticated", NS))}       # Eq. (35)
    out.update(Nstar=Ns, NN=NN, NS=NS, a1=a1, bt=bt, V0=V0, F1=F(1.0),
               thresholds=dict(time_consistent=Ns, naive=NN, sophisticated=NS), L=L)
    return out


def deterministic_time(beta, p: Params) -> float:
    """Eq. (34): best introduction time without uncertainty (sigma = lambda_J = 0), N_t = e^{eta t}."""
    q = replace(p, sigma=0.0, lamJ=0.0)
    rho = q.rho
    k1, k2 = q.eta / 2, q.eta
    if not (rho > k2):
        return float("nan")
    l0 = beta[0] * math.exp(-rho * q.Delta) / rho - q.Cp
    l1 = beta[1] * math.exp((k1 - rho) * q.Delta) / (rho - k1)
    l2 = beta[2] * math.exp((k2 - rho) * q.Delta) / (rho - k2)
    ts = np.linspace(0, 200, 20001)
    N = np.exp(q.eta * ts)
    val = np.exp(-rho * ts) * (l0 + l1 * np.sqrt(N) + l2 * N)
    i = int(np.argmax(val))
    return float(ts[i]) if val[i] > 0 else float("inf")


# ============================================================================ simulation (Algorithm 5)
def simulate_paths(p: Params, years: int | None = None) -> np.ndarray:
    """Monthly log-demand paths of Eq. (15), N0 = 1."""
    years = years or p.sim_years
    rng = np.random.default_rng(p.seed)
    steps, dt = int(years * 12), 1 / 12
    z = rng.standard_normal((p.n_paths, steps))
    nj = rng.poisson(p.lamJ * dt, (p.n_paths, steps))
    sizes = np.array([u for u, _ in p.U]); probs = np.array([w for _, w in p.U])
    jl = np.zeros((p.n_paths, steps))
    if p.lamJ > 0:
        mx = int(nj.max())
        for k in range(1, mx + 1):
            pick = rng.choice(len(sizes), size=(p.n_paths, steps), p=probs)
            jl += (nj >= k) * np.log1p(sizes[pick])
    inc = (p.eta - p.sigma ** 2 / 2) * dt + p.sigma * math.sqrt(dt) * z + jl
    return np.concatenate([np.zeros((p.n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)


def first_passage(paths: np.ndarray, threshold) -> np.ndarray:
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


def summarize_times(t: np.ndarray, horizons=(10, 20, 30)) -> dict:
    s = np.sort(np.asarray(t, float))
    q = lambda a: float(s[min(len(s) - 1, max(0, int(math.ceil(a * len(s))) - 1))])
    out = dict(p10=q(0.10), median=q(0.5), p90=q(0.90))
    for h in horizons:
        out[f"P(<= {h} yr)"] = float(np.mean(s <= h))
    return out


def myopic_times(p: Params, paths: np.ndarray, curve, beta, annualized=False) -> np.ndarray:
    """Eq. (33) along simulated yearly demand: first year with B(N_t) - C_P >= 0 (capital in the first year);
    annualized variant: B(N_t) - C_P * CRF(r, asset life) >= 0."""
    Ny = np.exp(paths[:, ::12])
    B = B_interp(curve, beta, Ny)
    cap = p.Cp * (p.r / (1 - (1 + p.r) ** (-p.asset_life))) if annualized else p.Cp
    hit = B - cap >= 0
    return np.where(hit.any(axis=1), hit.argmax(axis=1).astype(float), np.inf)


def toll_paths(p: Params, paths, starts, curve, years):
    Ny = np.exp(paths[:, ::12][:, :years])
    tolls = np.interp(Ny, curve.N, curve.toll)
    t = np.arange(years)[None, :]
    active = t >= np.ceil(starts[:, None] + p.Delta)
    return np.where(active, tolls, 0.0)


# ============================================================================ finite horizon (Algorithm 6)
def lattice(p: Params, G: int = 1201, lo: float = 0.2, hi: float = 10.0):
    x = np.linspace(math.log(lo), math.log(hi), G)
    edges = np.concatenate([[-np.inf], (x[:-1] + x[1:]) / 2, [np.inf]])
    P = np.zeros((G, G))
    nmax = 6
    w = poisson.pmf(np.arange(nmax + 1), p.lamJ); w = w / w.sum()
    sizes = [(math.log1p(u), pr) for u, pr in p.U]
    # distribution of the sum of n jumps (enumerate combinations by convolution)
    dist = {0: {0.0: 1.0}}
    for n in range(1, nmax + 1):
        nd = {}
        for v, pv in dist[n - 1].items():
            for ls, pr in sizes:
                nd[round(v + ls, 12)] = nd.get(round(v + ls, 12), 0.0) + pv * pr
        dist[n] = nd
    sd = max(p.sigma, 1e-6)
    for n in range(nmax + 1):
        for js, pj in dist[n].items():
            m = (p.eta - p.sigma ** 2 / 2) + js
            cdf = norm.cdf((edges[None, :] - x[:, None] - m) / sd)
            P += w[n] * pj * np.diff(cdf, axis=1)
    return x, P / P.sum(axis=1, keepdims=True)


def finite_horizon(p: Params, curve, beta) -> dict:
    H, Ta, eps = int(p.H), max(1, int(round(p.Ta))), p.eps
    d = 1 / (1 + p.r)
    lag = int(round(p.Delta))
    x, P = lattice(p)
    N = np.exp(x)
    B = B_interp(curve, beta, N)
    K = p.Cp

    def stop_payoff(weights):                                              # Eq. (38)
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

    def weights_for(t0):
        e = min((t0 // Ta + 1) * Ta, H)
        return np.array([1.0 if s < e else eps for s in range(H)])

    S_true = stop_payoff(np.ones(H))
    terms = sorted({(t // Ta) * Ta for t in range(H)})
    S_term = {t0: stop_payoff(weights_for(t0)) for t0 in terms}

    def true_value(stop):
        U = np.zeros((H + 1, len(x)))
        for t in range(H - 1, -1, -1):
            U[t] = np.where(stop[t], S_true[t], d * P @ U[t + 1])
        return U

    V = np.zeros((H + 1, len(x))); stop_tc = np.zeros((H, len(x)), bool)
    for t in range(H - 1, -1, -1):                                         # Eq. (39)
        cont = d * P @ V[t + 1]
        stop_tc[t] = S_true[t] > cont
        V[t] = np.maximum(S_true[t], cont)
    stop_nv = np.zeros((H, len(x)), bool)
    for t0 in terms:                                                       # Eq. (40)
        S = S_term[t0]; J = np.zeros(len(x)); Jt = {}
        for t in range(H - 1, t0 - 1, -1):
            cont = d * P @ J; Jt[t] = cont; J = np.maximum(S[t], cont)
        for t in range(t0, min(t0 + Ta, H)):
            stop_nv[t] = S[t] > Jt[t]
    stop_so = np.zeros((H, len(x)), bool)                                  # Eqs. (41)-(42)
    U_next, W_next = np.zeros(len(x)), np.zeros(len(x))
    for t in range(H - 1, -1, -1):
        t0 = (t // Ta) * Ta; e = min(t0 + Ta, H)
        S = S_term[t0][t]
        cont = d * P @ W_next if t + 1 < e else eps * d * P @ U_next
        stop_so[t] = S > cont
        W_next = np.maximum(S, cont)
        U_next = np.where(stop_so[t], S_true[t], d * P @ U_next)
    i0 = int(np.argmin(np.abs(x)))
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


# ============================================================================ full run for one scenario
def deterministic_time_numeric(p: Params, curve, beta) -> float:
    """Eq. (34) with F^D from the computed B(N), N_t = e^{eta t}:
    e^{-rho t} F^D(N_t) = int_{t+Delta}^inf e^{-rho u} B(e^{eta u}) du - e^{-rho t} C_P."""
    du = 0.01
    u = np.arange(0, 400 + du, du)
    f = np.exp(-p.rho * u) * B_on_grid(curve, beta, np.exp(p.eta * u))
    tail = np.concatenate([np.cumsum((f[::-1][1:] + f[::-1][:-1]) / 2 * du)[::-1], [0.0]])   # int_u^400
    ts = np.arange(0, 100 + 1e-9, 0.05)
    idx = np.minimum(np.round((ts + p.Delta) / du).astype(int), len(u) - 1)
    val = tail[idx] - np.exp(-p.rho * ts) * p.Cp
    i = int(np.argmax(val))
    return float(ts[i]) if val[i] > 0 else float("inf")


def run_scenario(p: Params, curve: pd.DataFrame, paths: np.ndarray, sc: int) -> dict:
    """Thresholds, introduction years and benchmarks for one scenario. Infinite horizon: thresholds from the
    numerical solution with the computed B(N) (primary) and from the closed forms with Eq. (13) (reported)."""
    fit = fit_benefit(curve, p)
    beta = fit["beta"]
    out = dict(scenario=sc, fit=fit, curve=curve)
    if p.finite:
        fh = finite_horizon(p, curve, beta)
        out["finite"] = fh
        th = {k: fh["thresholds"][k] for k in AUTH}
        out["thresholds"] = {k: float(v[0]) for k, v in th.items()}
        starts = {k: first_passage(paths, th[k]) for k in AUTH}
        out["values"] = fh["values"]; out["L"] = {k: fh["value_tc"] - fh["values"][k] for k in ("naive", "sophisticated")}
        out["closed_form"] = {}
    else:
        T = timing(beta, p)
        out["closed_form"] = dict(thresholds=T.get("thresholds", {k: float("nan") for k in AUTH}), L=T.get("L", {}),
                                  ok=T["ok"], msg=T["msg"])
        num = infinite_numeric(p, curve, beta)
        out["numeric"] = num
        out["thresholds"] = num["thresholds"]
        starts = {k: first_passage(paths, num["thresholds"][k]) for k in AUTH}
        out["L"] = num["L"]
    out["starts"] = starts
    out["times"] = {k: summarize_times(v) for k, v in starts.items()}
    out["tM"] = summarize_times(myopic_times(p, paths, curve, beta))
    out["tM_annualized"] = summarize_times(myopic_times(p, paths, curve, beta, annualized=True))
    out["tD"] = deterministic_time_numeric(p, curve, beta)
    out["tD_closed"] = deterministic_time(beta, p)
    return out


# ============================================================================ infinite horizon, numerical (Algorithm 5 with
# F(N) evaluated directly from the computed B(N) instead of Eq. (13); selves arrive at rate lambda as in Eq. (20)).
# Monthly steps on a fine log-demand grid; stopping regions are of threshold form, so each authority's threshold is
# found by comparing the exact values of threshold policies (sparse linear solves).
def B_on_grid(curve, beta, N):
    """Computed B(N) inside the computed range; outside it, Eq. (13) shifted to join the end points."""
    N = np.asarray(N, float)
    lo, hi = curve.N.iloc[0], curve.N.iloc[-1]
    Bin = np.interp(N, curve.N, curve.B)
    above = B_fit(beta, N) - B_fit(beta, hi) + curve.B.iloc[-1]
    return np.where(N > hi, above, np.where(N < lo, curve.B.iloc[0], Bin))


import scipy.sparse as sp
import scipy.sparse.linalg as spla


def monthly_kernel(p: Params, G: int = 1201, lo: float = 0.25, hi: float = 8.0, dt: float = 1 / 12):
    """Monthly transition of ln N on a uniform grid (jump-diffusion, at most two jumps per month), banded."""
    x = np.linspace(math.log(lo), math.log(hi), G)
    dx = x[1] - x[0]
    lam = p.lamJ * dt
    w = poisson.pmf(np.arange(3), lam); w = w / w.sum()
    sizes = [(math.log1p(u), pr) for u, pr in p.U]
    comp = [(0.0, w[0])]
    dist = {0.0: 1.0}
    for n in range(1, 3):
        nd = {}
        for v, pv in dist.items():
            for ls, pr in sizes:
                nd[round(v + ls, 12)] = nd.get(round(v + ls, 12), 0.0) + pv * pr
        dist = nd
        comp += [(js, w[n] * pj) for js, pj in dist.items()]
    sd = max(p.sigma * math.sqrt(dt), 0.5 * dx)               # floor: half a grid step (only binds when sigma ~ 0)
    mu = (p.eta - p.sigma ** 2 / 2) * dt
    kmin = int(math.floor((min(js for js, _ in comp) + mu - 8 * sd) / dx)) - 1
    kmax = int(math.ceil((max(js for js, _ in comp) + mu + 8 * sd) / dx)) + 1
    ks = np.arange(kmin, kmax + 1)
    ker = np.zeros(len(ks))
    for js, pr in comp:
        m = mu + js
        ker += pr * (norm.cdf(((ks + 0.5) * dx - m) / sd) - norm.cdf(((ks - 0.5) * dx - m) / sd))
    rows, cols, vals = [], [], []
    for k, pk in zip(ks, ker):
        if pk < 1e-15:
            continue
        i = np.arange(G); j = np.clip(i + k, 0, G - 1)
        rows.append(i); cols.append(j); vals.append(np.full(G, pk))
    P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(G, G))
    P = sp.diags(1.0 / np.asarray(P.sum(axis=1)).ravel()) @ P
    return x, P.tocsr(), dt, (max(0, -kmin), max(0, kmax))


def infinite_numeric(p: Params, curve, beta, G: int = 1201) -> dict:
    from scipy.linalg import solve_banded
    x, P, dt, (lb, ub) = monthly_kernel(p, G)
    N = np.exp(x)
    d = math.exp(-p.rho * dt)
    B = B_on_grid(curve, beta, N)
    Pd = P.toarray()
    def banded(keep):                                       # band storage of I - d keep P
        M = np.eye(G) - d * keep * Pd
        ab = np.zeros((lb + ub + 1, G))
        for k in range(-lb, ub + 1):                        # diagonal k: a[i, i+k]
            if k >= 0:
                ab[ub - k, k:] = np.diagonal(M, k)
            else:
                ab[ub - k, :G + k] = np.diagonal(M, k)
        return ab
    ab1 = banded(1.0)
    Gv = solve_banded((lb, ub), ab1, B * dt)                # E int_0^inf e^{-rho s} B(N_s) ds
    v = Gv.copy()
    for _ in range(int(round(p.Delta / dt))):
        v = P @ v
    F = math.exp(-p.rho * p.Delta) * v - p.Cp               # Eq. (17) on the grid
    i0 = int(np.argmin(np.abs(x)))
    lam = p.lam * dt
    pos = np.where(F > 0)[0]
    if len(pos) == 0:
        inf = float("inf")
        return dict(ok=False, thresholds={k: inf for k in AUTH}, V0=0.0, values={}, L={"naive": np.nan, "sophisticated": np.nan},
                    F1=float(F[i0]), grid_step=float(x[1] - x[0]))
    iF = int(pos[0])
    abk = {1.0: ab1, 1 - lam: banded(1 - lam)}

    def value(ith, keep=1.0, extra=None):
        W = F.copy()
        if ith == 0:
            return W
        Fs = np.where(np.arange(G) >= ith, F, 0.0)
        rhs = (d * keep * (P @ Fs))[:ith]
        if extra is not None:
            rhs = rhs + d * extra[:ith]
        W[:ith] = solve_banded((lb, ub), abk[keep][:, :ith], rhs)
        return W

    def best_threshold(keep=1.0, extra=None):
        iref = max(iF - 1, 0)
        f = lambda i: value(int(i), keep, extra)[iref]
        lo_, hi_ = iF, G - 1                                 # integer golden-section on a unimodal value
        cache = {}
        g = lambda i: cache.setdefault(i, f(i))
        while hi_ - lo_ > 3:
            m1 = lo_ + int(round((hi_ - lo_) * 0.382)); m2 = lo_ + int(round((hi_ - lo_) * 0.618))
            if g(m1) < g(m2):
                lo_ = m1
            else:
                hi_ = m2
        return max(range(lo_, hi_ + 1), key=g)

    itc = best_threshold()
    V = value(itc)
    PV = P @ V
    inv = best_threshold(keep=1 - lam, extra=lam * p.eps * PV)
    isx = inv
    for _ in range(60):
        Ux = value(isx)
        new = best_threshold(keep=1 - lam, extra=lam * p.eps * (P @ Ux))
        if new == isx:
            break
        isx = new
    th = dict(time_consistent=float(N[itc]), naive=float(N[inv]), sophisticated=float(N[isx]))
    vals = {k: float(value(i)[i0]) for k, i in (("time_consistent", itc), ("naive", inv), ("sophisticated", isx))}
    V0 = vals["time_consistent"]
    return dict(ok=True, thresholds=th, V0=V0, values=vals, L={k: V0 - vals[k] for k in ("naive", "sophisticated")},
                F1=float(F[i0]), grid_step=float(x[1] - x[0]), F=F, N=N)
