"""Base case and sensitivity cases of the numerical results.

Each function returns pandas tables (and the raw objects needed for figures). Benefit curves are cached on disk
because the within-year optimization is the slow step; every other case re-uses them when the parameter it
changes does not enter the within-year market (sigma, lambda_J, U, eps, T_a, r, H, Delta, C_P).
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd

import bridge_model as bm
import data_prep as dp

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
CACHE = OUT / "cache"
CACHE.mkdir(exist_ok=True)
SCEN = (1, 2, 3)


# ------------------------------------------------------------------------------------------------ base setup
def base_params() -> bm.Params:
    d = bm.estimate_demand_process()
    return bm.Params(eta=d["eta"], sigma=d["sigma"], lamJ=d["lamJ"], U=((d["U"], 1.0),))


_MK = {}


def market(p: bm.Params, segments=("market",), factors=None, tag="base") -> bm.Market:
    key = (tag, segments, p.xi, p.cv, p.omega, p.slope2, p.slope1, p.tau1_obs, p.tie_rule)
    if key not in _MK:
        _MK[key] = bm.Market(p, segments=segments, factors=factors)
    mk = _MK[key]
    mk.p = p                      # cost and toll parameters that do not change the calibration
    return mk


def curves(p: bm.Params, segments=("market",), factors=None, tag="base", scen=SCEN, tau1=None) -> dict:
    """Benefit curves for the scenarios (cached by the market-relevant parameters)."""
    relevant = dict(tag=tag, seg=segments, xi=p.xi, cv=p.cv, om=p.omega, s2=p.slope2, s1=p.slope1, tie=p.tie_rule,
                    t1o=p.tau1_obs, t1=p.tau1 if tau1 is None else tau1, Ca=p.Ca, Cm=p.Cm, c4=p.c4, c41=p.c41,
                    grid=p.N_grid, tmax=p.tau_max)
    h = hashlib.md5(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:12]
    out = {}
    for sc in scen:
        f = CACHE / f"curve_{h}_{sc}.pkl"
        if f.exists():
            out[sc] = pd.read_pickle(f)
        else:
            mk = market(p, segments, factors, tag)
            c = bm.benefit_curve(mk, sc, tau1)
            c.to_pickle(f)
            out[sc] = c
    return out


def outcomes_row(res: dict, p: bm.Params, curve: pd.DataFrame) -> dict:
    """One row of standard outputs: tau*(N0), B(N0), thresholds, introduction-time statistics, benchmarks, L."""
    c1 = curve.iloc[(curve.N - 1.0).abs().argmin()]
    row = dict(toll_N0=float(np.interp(1.0, curve.N, curve.toll)), B_N0_M=float(np.interp(1.0, curve.N, curve.B)) / 1e6,
               R2_fit=res["fit"]["r2"])
    for k in bm.AUTH:
        row[f"N_{k}"] = res["thresholds"].get(k, np.nan)
        t = res["times"][k]
        row[f"t50_{k}"] = t["median"]; row[f"P10_{k}"] = t["P(<= 10 yr)"]; row[f"P30_{k}"] = t["P(<= 30 yr)"]
    row["tM_median"] = res["tM"]["median"]; row["tD"] = res["tD"]
    cf = res.get("closed_form", {}).get("thresholds", {})
    for k in bm.AUTH:
        row[f"Ncf_{k}"] = cf.get(k, np.nan)
    for k in ("naive", "sophisticated"):
        row[f"L_{k}_M"] = res["L"].get(k, np.nan) / 1e6 if res["L"] else np.nan
    return row


def run_all_scen(p: bm.Params, cv: dict, paths=None, scen=SCEN) -> dict:
    paths = bm.simulate_paths(p, p.H if p.finite else p.sim_years) if paths is None else paths
    return {sc: bm.run_scenario(p, cv[sc], paths, sc) for sc in scen}


# ------------------------------------------------------------------------------------------------ calibration
def calibration_tables(p: bm.Params) -> dict:
    mk = market(p)
    dproc = bm.estimate_demand_process()
    e = mk.solve(1.0, 0.0, p.tau1)
    rep = pd.DataFrame(dict(cell_V1_model=e["v1"].sum(1), cell_V1_obs=mk.mk1,
                            cell_V2_model=e["v2"].sum(1), cell_V2_obs=mk.mk2))
    # MSA verification on the 5 busiest cells, with and without a toll
    rows = []
    for c in np.argsort(-mk.mk2)[:5]:
        for tau in (0.0, 3.0):
            r = bm.msa_cell(mk, int(c), 1.0, tau, p.tau1)
            ex = mk.solve(1.0, tau, p.tau1)
            rows.append(dict(cell=int(c), day_type=mk.cells.day_type[c], hour=int(mk.cells.hour[c]),
                             south=int(mk.cells.south[c]), toll=tau, MSA_V1=r["V1"], exact_V1=ex["v1"][c].sum(),
                             MSA_V2=r["V2"], exact_V2=ex["v2"][c].sum(), MSA_iterations=r["iters"], MSA_gap=r["gap"]))
    msa = pd.DataFrame(rows)
    return dict(route_model=pd.DataFrame(mk.rm.fit).T, delay=mk.delay, beta1=mk.beta1, beta2=mk.beta2,
                inconsistent=mk.inconsistent, inconsistent_by_route=mk.inconsistent_by_route,
                inconsistent_cell=mk.inconsistent_cell, reproduction=rep, msa=msa, demand_process=dproc,
                n_microOD=len(mk.sel), n_cells=len(mk.cells))


# ------------------------------------------------------------------------------------------------ base_case
def base_case(p: bm.Params):
    cv = curves(p)
    paths = bm.simulate_paths(p)
    res = run_all_scen(p, cv, paths)
    tab = pd.DataFrame({bm.SC_NAME[sc]: outcomes_row(res[sc], p, cv[sc]) for sc in SCEN}).T
    # market outcome at the best toll at N0 = 1 for each scenario
    mk = market(p)
    rows = {}
    for sc in SCEN:
        t = float(np.interp(1.0, cv[sc].N, cv[sc].toll))
        a, a0 = mk.annual(1.0, t), mk.annual(1.0, 0.0)
        rows[bm.SC_NAME[sc]] = dict(toll=t, V2_M=a["V2"] / 1e6, V2_0_M=a0["V2"] / 1e6, V1_M=a["V1"] / 1e6,
                                    V1_0_M=a0["V1"] / 1e6, trips_M=a["Q"] / 1e6, trips_0_M=a0["Q"] / 1e6,
                                    R2_M=a["R2"] / 1e6, dR1_M=(a["R1"] - a0["R1"]) / 1e6, PhiC_M=a["PhiC"] / 1e6,
                                    dCS_M=(a["CS"] - a0["CS"]) / 1e6, dbg_M=-(a["bgcost"] - a0["bgcost"]) / 1e6,
                                    dSW_M=(a["G2"] - a0["G2"]) / 1e6, dTC_M=(a["TC"] - a0["TC"]) / 1e6,
                                    dProfit_M=(a["G1"] - a0["G1"]) / 1e6)
    market_tab = pd.DataFrame(rows).T
    # hourly weekday flows at the welfare-maximizing toll
    t2 = float(np.interp(1.0, cv[2].N, cv[2].toll))
    e0, e2 = mk.solve(1.0, 0.0), mk.solve(1.0, t2)
    hourly = mk.cells.assign(V2_0=e0["v2"].sum(1), V2_t=e2["v2"].sum(1), V1_0=e0["v1"].sum(1), V1_t=e2["v1"].sum(1),
                             Q_0=e0["q"].sum(1), Q_t=e2["q"].sum(1), D2_0=e0["D2"], D2_t=e2["D2"])
    return dict(table=tab, market=market_tab, res=res, curves=cv, hourly=hourly, toll_sw=t2)


def market_robustness(p: bm.Params):
    """Sensitivity of the base results to the two calibrated market parameters with most uncertainty."""
    rows = {}
    variants = {
        "Base": p,
        "Bridge delay slope from BPR (capacity 3,240 veh/h/dir)": replace(p, slope2=0.15 * (4.7652 / 72.4 * 60) / 3240.0),
        "Bridge delay slope x 2": replace(p, slope2=2 * market(p).slope2),
        "omega for toll elasticity -0.05": replace(p, omega=0.05 / 4.50),
        "omega for toll elasticity -0.45 (Odeck and Brathen, 2008)": replace(p, omega=0.45 / 4.50),
        "Unexplained route preference set to zero (indifference)": replace(p, tie_rule="zero"),
    }
    paths = bm.simulate_paths(p)
    for name, q in variants.items():
        cv = curves(q, scen=(1, 2))
        res = run_all_scen(q, cv, paths, scen=(1, 2))
        for sc in (1, 2):
            r = outcomes_row(res[sc], q, cv[sc])
            rows[(name, bm.SC_NAME[sc])] = {k: r[k] for k in ("toll_N0", "B_N0_M", "N_time_consistent", "N_naive",
                                                             "N_sophisticated", "t50_time_consistent", "t50_naive")}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------ volatility, jumps, present_bias, interest_rate
def sweep(p: bm.Params, field: str, values, scen=(1, 2), extra=None):
    cv = curves(p, scen=scen)
    rows = []
    for v in values:
        q = replace(p, **{field: v}) if extra is None else replace(p, **extra(v))
        paths = bm.simulate_paths(q)
        for sc in scen:
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc]); r.update(value=v, scenario=bm.SC_NAME[sc])
            rows.append(r)
    return pd.DataFrame(rows)


def volatility(p):
    vals = [0.0001, 0.5 * p.sigma, p.sigma, 1.5 * p.sigma, 2 * p.sigma, 3 * p.sigma]
    return sweep(p, "sigma", vals)


def jumps(p):
    a = sweep(p, "lamJ", [0.0, 0.04, p.lamJ, 0.15, 0.25])
    a["U"] = "downward only"
    u = p.U[0][0]
    b = sweep(p, "lamJ", [0.0, 0.04, p.lamJ, 0.15, 0.25], extra=lambda v: dict(lamJ=v, U=((u, 0.5), (-u, 0.5))))
    b["U"] = "two-sided (+/-)"
    return pd.concat([a, b], ignore_index=True)


def present_bias(p):
    rows = []
    for Ta in (4.0, 8.0):
        t = sweep(p, "eps", [round(x, 2) for x in np.linspace(0, 1, 11)], extra=lambda v, Ta=Ta: dict(eps=v, Ta=Ta))
        t["Ta"] = Ta
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def interest_rate(p):
    return sweep(p, "r", [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11])


# ------------------------------------------------------------------------------------------------ garcon_toll
def garcon_toll(p):
    paths = bm.simulate_paths(p)
    rows, cvs = [], {}
    for name, t1 in (("$4.50 (FY2020 SunPass)", 4.50), ("$2.30 (SunPass from 28 Sep 2025)", 2.30)):
        q = replace(p, tau1=t1)
        cv = curves(q, scen=(1, 2), tau1=t1)
        cvs[name] = cv
        mk = market(q)
        for sc in (1, 2):
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc])
            a0 = mk.annual(1.0, 0.0, t1)
            r.update(tau1=name, scenario=bm.SC_NAME[sc], V1_notoll_M=a0["V1"] / 1e6, V2_notoll_M=a0["V2"] / 1e6)
            rows.append(r)
    return dict(table=pd.DataFrame(rows), curves=cvs)


# ------------------------------------------------------------------------------------------------ costs_and_lag
def lifetime(p: bm.Params, curve, starts, paths, H=30):
    """Eq. (44): Pi = E[sum_{s=t_I+Delta}^{H-1} delta^{s-t_I} NR(tau_s; N_s)] - C_P and payback T_pb (years)."""
    d = 1 / (1 + p.r)
    Ny = np.exp(paths[:, ::12][:, :H])
    NR = np.interp(Ny, curve.N, curve.NR)
    Pi, Tpb = [], []
    for i, t in enumerate(starts):
        if not np.isfinite(t) or t >= H:
            continue
        t0 = int(math.ceil(t)); s0 = int(math.ceil(t + p.Delta))
        cum, pb = 0.0, np.inf
        for s in range(s0, H):
            cum += d ** (s - t0) * NR[i, s]
            if pb == np.inf and cum >= p.Cp:
                pb = s - s0 + 1
        Pi.append(cum - p.Cp); Tpb.append(pb)
    Pi, Tpb = np.array(Pi), np.array(Tpb)
    return dict(Pi_mean_M=float(Pi.mean()) / 1e6 if len(Pi) else np.nan,
                Tpb_median=float(np.median(Tpb)) if len(Tpb) else np.nan, n=len(Pi))


def costs_and_lag(p):
    paths = bm.simulate_paths(p)
    cv = curves(p, scen=(1, 2))
    # (a) lag and capital cost sweeps (do not change B(N))
    sw = []
    for D in (1.0, 2.0, 3.0, 4.0):
        q = replace(p, Delta=D)
        for sc in (1, 2):
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc]); r.update(param="Delta (yr)", value=D, scenario=bm.SC_NAME[sc]); sw.append(r)
    for Cp in (3.2e6, 5.0e6, 7.8e6, 15.6e6):
        q = replace(p, Cp=Cp)
        for sc in (1, 2):
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc]); r.update(param="C_P ($M)", value=Cp / 1e6, scenario=bm.SC_NAME[sc]); sw.append(r)
    sweeps = pd.DataFrame(sw)
    # (b) asset-management measures at the base (Eqs. 43-45) for each scenario and authority
    am = []
    for sc in (1, 2):
        res = bm.run_scenario(p, cv[sc], paths, sc)
        c = cv[sc]
        at = lambda col: float(np.interp(1.0, c.N, c[col]))
        for k in bm.AUTH:
            lt = lifetime(p, c, res["starts"][k], paths)
            am.append(dict(scenario=bm.SC_NAME[sc], authority=bm.AUTH_NAME[k], toll_N0=at("toll"),
                           R2_M=at("R2") / 1e6, PhiC_M=at("PhiC") / 1e6, NR_M=at("NR") / 1e6, CR=at("CR"),
                           UC_M=at("UC") / 1e6, UC0_M=at("UC_0") / 1e6, Pi_M=lt["Pi_mean_M"], Tpb=lt["Tpb_median"],
                           paths_started=lt["n"]))
    asset = pd.DataFrame(am)
    # (c) elasticities e_{Y,X} by central differences of +/-10% (Eq. 46)
    def measures(q, cvq):
        out = {}
        for sc in (1, 2):
            res = bm.run_scenario(q, cvq[sc], paths, sc)
            c = cvq[sc]
            at = lambda col: float(np.interp(1.0, c.N, c[col]))
            lt = lifetime(q, c, res["starts"]["time_consistent"], paths)
            out[sc] = dict(toll=at("toll"), B=at("B"), Nstar=res["thresholds"]["time_consistent"], NR=at("NR"),
                           CR=at("CR"), UC=at("UC"), dSW=at("dG2"), Pi=lt["Pi_mean_M"])
        return out
    el = []
    for X, field in (("C_P", "Cp"), ("C_M", "Cm"), ("C_A", "Ca"), ("c4", "c4")):
        x0 = getattr(p, field)
        hi, lo = replace(p, **{field: 1.1 * x0}), replace(p, **{field: 0.9 * x0})
        mh = measures(hi, curves(hi, scen=(1, 2))); ml = measures(lo, curves(lo, scen=(1, 2)))
        m0 = measures(p, cv)
        for sc in (1, 2):
            for Y in m0[sc]:
                y0 = m0[sc][Y]
                e = (mh[sc][Y] - ml[sc][Y]) / (0.2 * y0) if (y0 not in (0, None) and np.isfinite(y0)) else np.nan
                el.append(dict(scenario=bm.SC_NAME[sc], X=X, Y=Y, elasticity=e, base=y0, plus10=mh[sc][Y], minus10=ml[sc][Y]))
    return dict(sweeps=sweeps, asset=asset, elasticity=pd.DataFrame(el))


# ------------------------------------------------------------------------------------------------ myopic_rule
def myopic_rule(p):
    cv = curves(p, scen=(1, 2))
    paths = bm.simulate_paths(p)
    rows = []
    for sc in (1, 2):
        res = bm.run_scenario(p, cv[sc], paths, sc)
        beta = res["fit"]["beta"]
        base = dict(scenario=bm.SC_NAME[sc], N_star=res["thresholds"]["time_consistent"],
                    t50_time_consistent=res["times"]["time_consistent"]["median"], tD=res["tD"])
        rows.append(dict(base, rule="Myopic, capital in first year (Eq. 33)",
                         **bm.summarize_times(bm.myopic_times(p, paths, cv[sc], beta))))
        for L in (10, 15, 20, 30):
            q = replace(p, asset_life=L)
            rows.append(dict(base, rule=f"Myopic, capital annualized over {L} yr",
                             **bm.summarize_times(bm.myopic_times(q, paths, cv[sc], beta, annualized=True))))
        rows.append(dict(base, rule="Time-consistent threshold N*", **res["times"]["time_consistent"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ market_definition
def market_definition(p):
    paths = bm.simulate_paths(p)
    rows, info = [], {}
    for name, seg in (("West-east market (base)", ("market",)),
                      ("+ east-north", ("market", "east_north")),
                      ("+ east-north + external-north", ("market", "east_north", "extnorth_east"))):
        cv = curves(p, segments=seg, tag=name, scen=(1, 2))
        mk = market(p, seg, tag=name)
        info[name] = dict(microODs=len(mk.sel), route1_trips=int((mk.sel.Route == "Route 1").sum()),
                          route2_trips=int((mk.sel.Route == "Route 2").sum()), inconsistent=mk.inconsistent)
        for sc in (1, 2):
            res = bm.run_scenario(p, cv[sc], paths, sc)
            r = outcomes_row(res, p, cv[sc]); r.update(market=name, scenario=bm.SC_NAME[sc], **info[name])
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ finite_horizon
def finite_horizon(p):
    cv = curves(p, scen=(1, 2))
    rows, thr = [], {}
    for H in (None, 10, 20, 30):
        q = p if H is None else replace(p, finite=True, H=H)
        paths = bm.simulate_paths(q, q.H if q.finite else q.sim_years)
        for sc in (1, 2):
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc]); r.update(horizon="Infinite" if H is None else f"H = {H}", scenario=bm.SC_NAME[sc])
            if H is not None:
                for k in bm.AUTH:
                    thr[(H, sc, k)] = res["finite"]["thresholds"][k]
                    r[f"value_{k}_M"] = res["finite"]["values"][k] / 1e6
            rows.append(r)
    return dict(table=pd.DataFrame(rows), thresholds=thr)


# ------------------------------------------------------------------------------------------------ value_of_time
def value_of_time(p, wage=21.72, occupancy=1.52):
    paths = bm.simulate_paths(p)
    rows = []
    for name, xi in (("USDOT (2024) value, $%.2f/veh-h" % p.xi, p.xi),
                     ("48%% of the May 2020 Pensacola MSA mean wage, $%.2f/veh-h" % (0.48 * wage * occupancy),
                      0.48 * wage * occupancy)):
        q = replace(p, xi=xi)
        cv = curves(q, scen=(1, 2))
        for sc in (1, 2):
            res = bm.run_scenario(q, cv[sc], paths, sc)
            r = outcomes_row(res, q, cv[sc]); r.update(VOT=name, xi=xi, scenario=bm.SC_NAME[sc])
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ demand_expansion
def demand_expansion(p):
    paths = bm.simulate_paths(p)
    base = dp.expansion_factors()
    trips = dp.load_trips(base)
    ef = pd.read_excel(dp.SCALED, sheet_name="Expansion_Factors")
    # INRIX daily trips by bridge and day type (for re-computed factors)
    variants = {"Bridge-specific factors (base)": base}
    pbb_trips = float(ef.loc[ef.Bridge == "Pensacola Bay Bridge", "INRIX_Average_Daily_Trips"].iloc[0])
    for aadt in (54500, 58000):
        f = dict(base); f[("Route 2", "weekday")] = f[("Route 2", "weekend")] = aadt / pbb_trips
        variants[f"PBB AADT {aadt:,} instead of 56,000"] = f
    # one common factor for both bridges (total reference volume / total INRIX trips, by day type)
    cal = pd.read_excel(dp.SCALED, sheet_name="Calibration_Summary").set_index("DayType")
    fc = {}
    for t, T in (("weekday", "Weekday"), ("weekend", "Weekend")):
        com = (cal.loc[T, "Scaled_Pensacola"] + cal.loc[T, "Scaled_Garcon"]) / (cal.loc[T, "Raw_Pensacola"] + cal.loc[T, "Raw_Garcon"])
        fc[("Route 1", t)] = fc[("Route 2", t)] = float(com)
    variants["One common factor for both bridges"] = fc
    # weekend sample: leave one weekend day out when computing the Garcon weekend factor
    g = trips[trips.Garcon_Point_Bridge.astype(str).str.lower() == "true"]
    wk = g[g.day_type == "weekend"].groupby("date").size()
    ref_we = float(ef.loc[(ef.Bridge == "Garcon Point Bridge") & (ef.DayType == "Weekend"), "Reference_Daily_Volume"].iloc[0])
    for day in wk.index:
        f = dict(base); f[("Route 1", "weekend")] = ref_we / float(wk.drop(day).mean())
        variants[f"Garcon weekend factor without {day}"] = f
    rows = []
    for name, f in variants.items():
        cv = curves(p, factors=f, tag=name, scen=(1, 2))
        for sc in (1, 2):
            res = bm.run_scenario(p, cv[sc], paths, sc)
            r = outcomes_row(res, p, cv[sc])
            r.update(variant=name, scenario=bm.SC_NAME[sc], f_PBB=f[("Route 2", "weekday")],
                     f_GPB_wd=f[("Route 1", "weekday")], f_GPB_we=f[("Route 1", "weekend")])
            rows.append(r)
    return pd.DataFrame(rows)
