"""Web layer of the calibrated bridge-toll timing model.

The model itself is `analysis/bridge_model.py`, the code used for the numerical results of the manuscript and the
UTC report. This module builds its within-year market from the published input files in `data/` (groups of
INRIX trips, see `analysis/make_web_inputs.py`) or from hourly counts entered for another corridor, and adds the
census-tract outputs used by the map.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "analysis"))
import bridge_model as bm  # noqa: E402

MODEL_VERSION = "2026-12-10-web2"
DATA = HERE / "data"
AUTH, AUTH_NAME, SC_NAME = bm.AUTH, bm.AUTH_NAME, bm.SC_NAME
DAYS = bm.DAYS
CAL = json.loads((DATA / "calibration.json").read_text())
GARCON_TOLLS = {"$4.50 (FY2020 SunPass rate, data period)": 4.50, "$2.30 (since 28 September 2025)": 2.30}
VOT_WAGE_SHARE = 0.48            # Nakamura and Kockelman (2002)


def base_params(**kw) -> bm.Params:
    """Calibrated values of the case study (Table 3 of the manuscript), with the estimated demand process."""
    d = bm.estimate_demand_process()
    p = bm.Params(eta=d["eta"], sigma=d["sigma"], lamJ=d["lamJ"], U=((d["U"], 1.0),),
                  slope2=CAL["delay_slope_route2_min_per_vph"])
    return replace(p, **kw) if kw else p


def load_groups():
    """Groups expanded to their members: each member carries the group's averages and its own preference offset."""
    g = pd.read_csv(DATA / "market_groups.csv")
    sp = pd.read_csv(DATA / "group_spread.csv", dtype={"offsets": str}).set_index("group").offsets
    rows = []
    for r in g.itertuples(index=False):
        offs = [float(x) for x in sp.get(r.group, "0").split()]
        for o in offs:
            d = r._asdict(); d["vph"] = r.vph / len(offs); d["extra"] = o
            rows.append(d)
    c = pd.read_csv(DATA / "cells.csv")
    t = pd.read_csv(DATA / "group_tracts.csv", dtype={"geoid": str})
    return pd.DataFrame(rows), c, t


def load_tracts() -> dict:
    return json.loads((DATA / "tracts.geojson").read_text())


# ================================================================================ market from published groups
class WebMarket(bm.Market):
    """bm.Market calibrated from groups of trips instead of single trips (same steps, see bm.Market.__init__).

    groups: one row per group with cell, route (1 or 2), vph (expanded veh/h), route times T1m, T2m, Tobs (h) and
    lengths d1m, d2m, dobs (km), and optionally `extra` ($), an added route preference used for entered corridors.
    cells: day_type, hour, south, total_route1, total_route2 (all traffic on each bridge, veh/h).
    """

    def __init__(self, p: bm.Params, groups: pd.DataFrame, cells: pd.DataFrame):
        self.p = p
        g = groups.reset_index(drop=True).copy()
        self.groups = g
        self.slope2 = p.slope2
        self.beta2 = p.xi * p.slope2 / 60.0
        self.beta1 = p.xi * p.slope1 / 60.0
        on1 = (g.route == 1).to_numpy()
        L1m = p.xi * g.T1m + p.cv * g.d1m + p.tau1_obs
        L2m = p.xi * g.T2m + p.cv * g.d2m
        Lobs = (p.xi * g.Tobs + p.cv * g.dobs + np.where(on1, p.tau1_obs, 0.0)).to_numpy()
        delta = np.where(on1, L2m - L1m, L1m - L2m)
        w = g.vph.to_numpy()
        self.inconsistent = float(np.sum(w * (delta < 0)) / np.sum(w))
        self.cells = cells[["day_type", "hour", "south"]].reset_index(drop=True)
        C = len(self.cells)
        cell = g.cell.to_numpy()
        mk1 = np.bincount(cell[on1], weights=w[on1], minlength=C)
        mk2 = np.bincount(cell[~on1], weights=w[~on1], minlength=C)
        self.bg1 = np.maximum(cells.total_route1.to_numpy() - mk1, 0.0)
        self.bg2 = np.maximum(cells.total_route2.to_numpy() - mk2, 0.0)
        self.D1obs = self.beta1 * (mk1 + self.bg1)
        self.D2obs = self.beta2 * (mk2 + self.bg2)
        mean_D2 = float(np.average(self.D2obs[cell[~on1]], weights=w[~on1])) if (~on1).any() else 0.0
        mean_D1 = float(np.average(self.D1obs[cell[on1]], weights=w[on1])) if on1.any() else 0.0
        cong_obs = np.where(on1, self.D1obs[cell] - mean_D1, self.D2obs[cell] - mean_D2)
        cong_alt = np.where(on1, self.D2obs[cell] - mean_D2, self.D1obs[cell] - mean_D1)
        Lobs_cell = Lobs + cong_obs
        delta_cell = delta + cong_alt - cong_obs
        margin = np.abs(delta_cell) if p.tie_rule == "mirror" else np.maximum(delta_cell, 0.0)
        if "extra" in g:
            margin = np.maximum(margin + g.extra.to_numpy(), 0.0)
        alt_cell = Lobs_cell + margin
        L1c = np.where(on1, Lobs_cell, alt_cell)
        L2c = np.where(on1, alt_cell, Lobs_cell)
        A1 = L1c - p.tau1_obs - self.D1obs[cell]
        A2 = L2c - self.D2obs[cell]
        mu = np.minimum(L1c, L2c)
        qbar = w * np.exp(p.omega * mu)
        n = int(np.bincount(cell, minlength=C).max())
        self.n = n
        self.A1 = np.zeros((C, n)); self.A2 = np.zeros((C, n)); self.qb = np.zeros((C, n))
        self.s0 = np.full((C, n), np.inf); self.qhat = np.zeros((C, n)); self.gid = np.full((C, n), -1)
        self.obs_route = np.zeros((C, n), int)
        s0 = A1 - A2
        for c in range(C):
            idx = np.flatnonzero(cell == c)
            o = idx[np.argsort(s0[idx], kind="stable")]
            k = len(o)
            self.A1[c, :k], self.A2[c, :k], self.qb[c, :k], self.s0[c, :k] = A1[o], A2[o], qbar[o], s0[o]
            self.qhat[c, :k], self.gid[c, :k] = w[o], g.group.to_numpy()[o] if "group" in g else o
            self.obs_route[c, :k] = np.where(on1[o], 1, 2)
        self.days = self.cells.day_type.map(DAYS).to_numpy(float)
        self.mk1, self.mk2 = mk1, mk2

    def scaled(self, factor_by_group: dict) -> "WebMarket":
        """Copy with the potential demand of each group multiplied by its factor (census-tract growth);
        background traffic in each cell grows with the flow-weighted mean factor of the cell's groups."""
        m = object.__new__(WebMarket)
        m.__dict__.update(self.__dict__)
        f = np.vectorize(lambda i: factor_by_group.get(int(i), 1.0) if i >= 0 else 1.0)(self.gid)
        m.qb = self.qb * f
        wsum = self.qhat.sum(1)
        fc = np.where(wsum > 0, (self.qhat * f).sum(1) / np.where(wsum > 0, wsum, 1), 1.0)
        m.bg1, m.bg2 = self.bg1 * fc, self.bg2 * fc
        return m


def custom_groups(hourly: pd.DataFrame, L1: float, T1: float, L2: float, T2: float, bg_share: float,
                  spread: float, K: int = 10):
    """Groups for an entered corridor from hourly counts (columns day_type, hour, bridge_veh,
    alternative_route_veh). Assumptions: traffic is split equally between the two directions; a share bg_share of
    each bridge's traffic is outside the competing market; route preferences of the travelers on each route are
    spread evenly over [0, spread] dollars around the modelled cost difference (K groups per route and cell)."""
    rows, cells = [], []
    c = 0
    for dt in ("weekday", "weekend"):
        h_ = hourly[hourly.day_type == dt].set_index("hour")
        for hr in range(24):
            v2 = float(h_.bridge_veh.get(hr, 0.0)); v1 = float(h_.alternative_route_veh.get(hr, 0.0))
            for so in (0, 1):
                cells.append(dict(day_type=dt, hour=hr, south=so, total_route1=v1 / 2 / max(1e-9, 1 - bg_share),
                                  total_route2=v2 / 2 / max(1e-9, 1 - bg_share)))
                for r, v, Lo, To in ((1, v1, L1, T1), (2, v2, L2, T2)):
                    if v <= 0:
                        continue
                    for k in range(K):
                        rows.append(dict(group=len(rows), cell=c, day_type=dt, hour=hr, south=so, route=r, trips=0,
                                         vph=v / 2 / K, T1m=T1 / 60, T2m=T2 / 60, d1m=L1, d2m=L2, Tobs=To / 60,
                                         dobs=Lo, extra=spread * (k + 0.5) / K))
                c += 1
    return pd.DataFrame(rows), pd.DataFrame(cells)


# ================================================================================ full run (cached by the app)
def web_curve(mk: WebMarket, sc: int, step_done=None) -> pd.DataFrame:
    """bm.benefit_curve with a 50-cent toll grid before the bounded refinement (faster on the web server)."""
    rows = []
    for j, N in enumerate(mk.p.N_grid):
        if step_done:
            step_done(j)
        t, B, G0 = mk.best_toll(sc, float(N), None, step=0.5)
        a, a0 = mk.annual(float(N), t), mk.annual(float(N), 0.0)
        rows.append(dict(N=float(N), toll=t, B=B, G0=G0, V1=a["V1"], V2=a["V2"], Q=a["Q"], R1=a["R1"], R2=a["R2"],
                         PhiC=a["PhiC"], NR=a["NR"], CR=a["CR"], UC=a["UC"], dCS=a["CS"] - a0["CS"],
                         dbg=a["bgcost"] - a0["bgcost"], dTC=a["TC"] - a0["TC"], V1_0=a0["V1"], V2_0=a0["V2"],
                         Q_0=a0["Q"], UC_0=a0["UC"], dG1=a["G1"] - a0["G1"], dG2=a["G2"] - a0["G2"]))
    return pd.DataFrame(rows)


def market_key(p: bm.Params) -> tuple:
    """Parameters that change the benefit curves (the timing parameters do not)."""
    return (p.xi, p.cv, p.omega, p.tau1, p.tau1_obs, p.slope2, p.slope1, p.Ca, p.Cm, p.c4, p.c41, p.tie_rule,
            p.N_grid, p.tau_max)


def curves(p: bm.Params, groups: pd.DataFrame, cells: pd.DataFrame, scen=(1, 2, 3), progress=None) -> dict:
    import time as _time
    mk = WebMarket(p, groups, cells)
    out = {}
    n, t0 = len(p.N_grid), _time.time()
    total = n * len(scen)
    for i, sc in enumerate(scen):
        def step(j, i=i, sc=sc):
            if progress:
                done = i * n + j
                left = (_time.time() - t0) / done * (total - done) if done else None
                eta = f", about {max(1, round(left)):d} s left" if left is not None else ""
                progress(done / total, f"Re-solving {SC_NAME[sc].lower()}: demand level {j + 1} of {n}{eta}")
        out[sc] = web_curve(mk, sc, step)
    return out


def timing(p: bm.Params, cv: dict, groups: pd.DataFrame, cells: pd.DataFrame) -> dict:
    """Thresholds, decision times and toll paths for given benefit curves."""
    mk = WebMarket(p, groups, cells)
    paths = bm.simulate_paths(p)
    out = {}
    for sc, curve in cv.items():
        r = bm.run_scenario(p, curve, paths, sc)
        yrs = p.H if p.finite else 40
        r["toll_q"] = {}
        for k in AUTH:
            tp = bm.toll_paths(p, paths, r["starts"][k], curve, yrs)
            r["toll_q"][k] = {q: np.quantile(tp, q, axis=0) for q in (0.1, 0.5, 0.9)}
        r["starts"] = {k: v.astype(np.float32) for k, v in r["starts"].items()}
        r.pop("numeric", None)
        r["years"] = yrs
        t0 = mk.best_toll(sc, 1.0, None, step=0.5)[0] if sc != 3 else 0.0     # exact optimum at the base demand
        a, a0 = mk.annual(1.0, t0, need_tc=True), mk.annual(1.0, 0.0, need_tc=True)
        r["base"] = dict(toll=t0, a=a, a0=a0, gain={1: a["G1"] - a0["G1"], 2: a["G2"] - a0["G2"],
                                                    3: -(a["TC"] - a0["TC"])}[sc])
        out[sc] = r
    out["inconsistent"] = mk.inconsistent
    return out


PRECOMPUTED = DATA / "precomputed_curves.json"


def load_precomputed() -> dict:
    """Benefit curves for the default inputs (both Garcon Point tolls), made with `python precompute.py`.
    Stored as JSON so that the file does not depend on the pandas version."""
    try:
        raw = json.loads(PRECOMPUTED.read_text())
    except Exception:
        return {}
    out = {}
    for item in raw:
        key = tuple(tuple(k) if isinstance(k, list) else k for k in item["key"])
        out[key] = {int(sc): pd.DataFrame(rec) for sc, rec in item["curves"].items()}
    return out


def save_precomputed(entries: dict):
    items = [dict(key=[list(k) if isinstance(k, tuple) else k for k in key],
                  curves={str(sc): df.to_dict(orient="list") for sc, df in cv.items()}) for key, cv in entries.items()]
    PRECOMPUTED.write_text(json.dumps(items))


def find_precomputed(data_key: str, mkey: tuple):
    """Pre-computed curves whose market parameters equal mkey (to rounding)."""
    for k, v in load_precomputed().items():
        if k[0] != data_key or len(k) != len(mkey) + 1:
            continue
        same = True
        for x, y in zip(k[1:], mkey):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                same &= bool(np.isclose(float(x), float(y), rtol=1e-6, atol=1e-12))
            elif isinstance(x, tuple) and isinstance(y, tuple):
                same &= len(x) == len(y) and bool(np.allclose(np.asarray(x, float), np.asarray(y, float)))
            else:
                same &= (x == y)
        if same:
            return v
    return None


# ================================================================================ census tracts
def tract_factors(tract_share: pd.DataFrame, growth: dict, external_growth: float) -> dict:
    """Demand factor of each group: the mean growth of its trip ends (share-weighted)."""
    t = tract_share.assign(f=[1 + (external_growth if g == "external" else growth.get(g, 0.0)) for g in tract_share.geoid])
    return (t.share * t.f).groupby(t.group).sum().to_dict()


def tract_outcomes(mk: WebMarket, tau: float, tract_share: pd.DataFrame, N: float = 1.0) -> pd.DataFrame:
    """Per tract, per average day: market trips (each trip split equally between its two end tracts), trips on each
    route without and with the toll, trips moved to route 1, trips not made, tolls paid and change in consumer
    surplus. Trips with an end outside the two counties are counted only at their internal end."""
    p = mk.p
    e0, e1 = mk.solve(N, 0.0), mk.solve(N, tau)
    D = mk.days[:, None] / 365.0
    vals = {"q0": e0["q"], "q1": e1["q"], "v1_0": e0["v1"], "v1_1": e1["v1"], "v2_0": e0["v2"], "v2_1": e1["v2"]}
    gid = mk.gid.ravel()
    ok = gid >= 0
    G = pd.DataFrame({k: (v * D).ravel()[ok] for k, v in vals.items()})
    G["group"] = gid[ok]
    G = G.groupby("group").sum()
    G["toll_paid"] = tau * G.v2_1
    G["dCS"] = (G.q1 - G.q0) / p.omega
    t = tract_share[tract_share.geoid != "external"].merge(G, left_on="group", right_index=True)
    cols = ["q0", "q1", "v1_0", "v1_1", "v2_0", "v2_1", "toll_paid", "dCS"]
    out = t[cols].mul(t.share, axis=0).groupby(t.geoid).sum()
    out["moved_to_route1"] = out.v1_1 - out.v1_0
    out["not_made"] = out.q0 - out.q1
    out["share_route2"] = out.v2_0 / out.q0.where(out.q0 > 0)
    out["dCS_per_trip"] = out.dCS / out.q0.where(out.q0 > 0)
    return out.reset_index()


def route_ratios(mk: WebMarket, tau: float, N: float = 1.0) -> dict:
    """Corridor-level responses per observed route, used for zones entered for another corridor."""
    e0, e1 = mk.solve(N, 0.0), mk.solve(N, tau)
    D = mk.days[:, None]
    out = {}
    for r in (1, 2):
        m = mk.obs_route == r
        q0 = float(np.sum((e0["q"] * D)[m])); q1 = float(np.sum((e1["q"] * D)[m]))
        moved = float(np.sum(((e1["v1"] - e0["v1"]) * D)[m]))
        paid = float(np.sum((tau * e1["v2"] * D)[m]))
        out[r] = dict(kept=q1 / q0 if q0 else 1.0, moved=moved / q0 if q0 else 0.0, toll_per_trip=paid / q0 if q0 else 0.0,
                      dCS_per_trip=(q1 - q0) / mk.p.omega / q0 if q0 else 0.0)
    return out
