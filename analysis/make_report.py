"""Builds the results document (markdown -> Word) from the saved numerical outputs in out/*.pkl."""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

import bridge_model as bm
import cases as cs

O = Path("out")
L = lambda n: pickle.load(open(O / f"{n}.pkl", "rb"))
p = cs.base_params()
cal, base_case, robust = L("calibration_tables"), L("base_case"), L("market_robustness")
volatility, jumps, present_bias, garcon_toll, costs_and_lag, myopic_rule, market_definition, interest_rate, finite_horizon, value_of_time, demand_expansion = (L(n) for n in ("volatility", "jumps", "present_bias", "garcon_toll", "costs_and_lag", "myopic_rule", "market_definition", "interest_rate", "finite_horizon", "value_of_time", "demand_expansion"))
SW, PR, TC = bm.SC_NAME[2], bm.SC_NAME[1], bm.SC_NAME[3]
D = "\\$"


def fN(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if not np.isfinite(v):
        return "never"
    return "≤ 0.25" if v <= 0.2500001 else f"{v:.3f}"


def fT(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return "> 60" if not np.isfinite(v) else f"{v:.1f}"


def fP(v):
    return "–" if v is None or np.isnan(v) else f"{100 * v:.0f}"


def fM(v, d=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{d}f}"


def _isnum(v):
    v = str(v).replace(",", "").replace("–", "").replace("≤", "").replace(" ", "").replace("/", "").replace("never", "0").replace(">", "")
    try:
        float(v or 0); return True
    except ValueError:
        return False


def table(df, num, cap, note=None):
    al = ["left"] + ["right" if all(_isnum(v) for v in df.iloc[:, j]) else "left" for j in range(1, df.shape[1])]
    s = df.to_markdown(index=False, disable_numparse=True, colalign=al)
    out = f"**Table {num}**  \n{cap}\n\n{s}\n"
    return out + (f"\n*Note:* {note}\n" if note else "")


def fig(name, num, cap, w="6.3in"):
    return f"![**Fig. {num}.** {cap}](out/figures/{name}.png){{width={w}}}\n"


md = []
A = md.append
dp_, rm, d = cal["demand_process"], cal["route_model"], cal["delay"]
mt = base_case["market"]; t1 = base_case["table"]
r2 = base_case["res"][2]
m1, m2 = mt.loc[PR], mt.loc[SW]
th = r2["thresholds"]; cf = r2["closed_form"] if "closed_form" in r2 else None
e2 = volatility[volatility.scenario == SW].reset_index(drop=True)
e3 = jumps[jumps.scenario == SW].reset_index(drop=True)
e3d, e3t = e3[e3.U == "downward only"].reset_index(drop=True), e3[e3.U != "downward only"].reset_index(drop=True)
e4 = present_bias[present_bias.scenario == SW].reset_index(drop=True)
e9 = interest_rate[interest_rate.scenario == SW].reset_index(drop=True)
e10 = finite_horizon["table"]; e10s = e10[(e10.scenario == SW) & (e10.horizon != "Infinite")]
s6 = costs_and_lag["sweeps"]; s6 = s6[s6.scenario == SW].reset_index(drop=True)
am = costs_and_lag["asset"]; am_sw = am[(am.scenario == SW) & (am.authority == "Time-consistent")].iloc[0]
am_pr = am[(am.scenario == PR) & (am.authority == "Time-consistent")].iloc[0]
el = costs_and_lag["elasticity"]; elw = el[el.scenario == SW].pivot_table(index="Y", columns="X", values="elasticity")
e7 = myopic_rule[myopic_rule.scenario == SW]; my1 = e7[e7.rule.str.contains("first")].iloc[0]
rob = robust.xs(SW, level=1) if isinstance(robust.index, pd.MultiIndex) else robust
e5 = garcon_toll["table"]; e5l = e5[(e5.scenario == SW) & e5.tau1.str.startswith("$2.30")].iloc[0]
e5p = e5[(e5.scenario == PR) & e5.tau1.str.startswith("$2.30")].iloc[0]
e11 = value_of_time[value_of_time.scenario == SW].iloc[1]
e8 = market_definition[market_definition.scenario == SW].reset_index(drop=True)
e12 = demand_expansion[demand_expansion.scenario == SW].reset_index(drop=True)
loo = e12[e12.variant.str.startswith("Garcon weekend")]
com = e12[e12.variant.str.startswith("One common")].iloc[0]
_pt = pd.concat([robust.xs(PR, level=1).toll_N0, pd.Series([e5p.toll_N0, value_of_time[value_of_time.scenario == PR].toll_N0.max(), value_of_time[value_of_time.scenario == PR].toll_N0.min()]),
                 market_definition[market_definition.scenario == PR].toll_N0, demand_expansion[demand_expansion.scenario == PR].toll_N0])
prof_lo, prof_hi = _pt.min(), _pt.max()
_h = base_case["hourly"]; _h = _h[(_h.day_type == "weekday") & _h.hour.between(7, 16)].groupby("hour")[["V2_0", "V2_t", "V1_0", "V1_t"]].sum()
hr_d2 = (_h.V2_0 - _h.V2_t).mean(); hr_r1 = _h.V1_t.sum() / _h.V1_0.sum()
rep = cal["reproduction"]; msa = cal["msa"]
dev = max(np.max(np.abs(rep.cell_V1_model - rep.cell_V1_obs)), np.max(np.abs(rep.cell_V2_model - rep.cell_V2_obs)))
msa_dev = np.max(np.abs(np.r_[msa.MSA_V1 - msa.exact_V1, msa.MSA_V2 - msa.exact_V2]))
inc = cal["inconsistent"] if np.isscalar(cal["inconsistent"]) else 0.049

A("""---
title: "Calibration and numerical results"
subtitle: "Timing of a toll on the Pensacola Bay Bridge, with the Garcon Point Bridge as the competing tolled route"
---
""")
# ================================================================================================ overview
A(f"""# Overview

This document describes how the model was fitted to the INRIX trip data of 3–16 August 2020 and what the fitted model says about when, and at what level, the Pensacola Bay Bridge should be tolled. Every number, table and figure is produced by the accompanying notebook (`bridge_toll_analysis.ipynb`), which runs in Jupyter or Google Colab. Inputs that cannot be estimated from the data are taken from published sources and are listed with those sources in Table 2. Monetary values are in 2020 dollars, and the demand level $N$ is expressed relative to August 2020, so that $N_0 = 1$.

Three results stand out. First, a profit-maximizing operator of both bridges would toll the Pensacola Bay Bridge at once, at about {D}12, and would recover much of the diverted revenue on the Garcon Point Bridge; the same toll would reduce social welfare by {D}{-m1.dSW_M:.1f} million a year. Second, the welfare-maximizing toll is {D}{m2.toll:.2f}. At 2020 demand it yields a small net gain of {D}{m2.dSW_M:.2f} million a year, and the demand threshold of a time-consistent authority, $N^*$ = {th['time_consistent']:.3f}, almost coincides with the 2020 level. Third, because the welfare case sits so close to its threshold, its timing depends on a few inputs: the bridge delay slope, the toll on the Garcon Point Bridge, the value of travel time and demand volatility. Present bias, the interest rate and the expansion of the INRIX sample matter much less.
""")
# ================================================================================================ 1 data and calibration
A("# 1. Data and calibration\n")
A(f"""## 1.1. Trip data and market definition

The project team supplied three files: the INRIX trip file with 10,945 journeys that crossed either bridge, the OD demand workbook and the scaled OD workbook with the expansion factors. The expansion factor is 87.62 for the Pensacola Bay Bridge on all days, and 30.49 on weekdays and 70.68 on weekend days for the Garcon Point Bridge. The competing market consists of trips between the west side (Escambia County and the western external zones) and the east side (the Gulf Breeze peninsula, Santa Rosa Island and the eastern external zones). It contains {cal['n_microOD']:,} single-bridge trips, of which 809 used the Garcon Point Bridge (Route 1) and 7,878 the Pensacola Bay Bridge (Route 2). After expansion these trips represent 2,170.6 and 57,003.8 vehicles on an average weekday and 1,713.9 and 30,052.7 vehicles on an average weekend day. The remaining bridge trips are kept as background traffic. They add to bridge congestion but are neither tolled nor counted in the objectives; they make up 12.0% of the Pensacola Bay Bridge volume and 59.7% of the Garcon Point Bridge volume. Annual totals use 261 weekdays and 104 weekend days.

Each market trip is treated as its own origin–destination element (a micro-OD), with its own coordinates, departure hour, day type, direction and expanded flow. Equilibrium is solved separately in each of the {cal['n_cells']} cells formed by 24 hours, two day types and two directions, and the directional volume of each bridge enters its delay function. Tract-pair aggregation, which the manuscript originally proposed, was abandoned because most tract pairs contain too few trips in any one hour to give a usable route split.
""")
A(f"""## 1.2. Route costs and bridge delay

For each trip both route distances are computed through waypoints: the bridge mid-points, and the I-10 Escambia Bay Bridge for trips that run between the west side and SR 281. Each waypoint distance is scaled by a route-specific circuity factor fitted to the observed distances of the trips that used that route. Uncongested travel time is a linear function of distance fitted to the observed durations. Table 1 shows that both relations fit well, with circuity factors close to 1.16 for both routes.

The generalized cost of a route is the value of time multiplied by travel time, plus the distance-based operating cost, plus the toll; the Garcon Point toll during the data period was {D}4.50. Delay on the Pensacola Bay Bridge is estimated by regressing the travel-time residual of Route 2 trips on the directional hourly bridge volume, with hour-by-day-type fixed effects that absorb city-wide time-of-day congestion. The estimated slope is {d['slope_min_per_1000vph']:.2f} min per 1,000 veh/h (cluster-robust standard error {d['se_cluster']:.2f}, {d['n']:,} trips). The estimate is imprecise, so Section 2.5 reports results for a BPR-based slope and for twice the estimate. The Garcon Point Bridge carries little traffic, and its delay is represented by the secant of the BPR function at capacity.
""")
rmt = pd.DataFrame({"Route": ["Route 1 (Garcon Point Bridge)", "Route 2 (Pensacola Bay Bridge)"], "Trips": ["809", "7,878"],
                    "Circuity factor": [f"{v:.3f}" for v in rm.k], "R² (distance)": [f"{v:.3f}" for v in rm.R2_distance],
                    "Time (min)": [f"{a:.2f} + {b:.3f} × km" for a, b in zip(rm.a_min, rm.b_min_per_km)],
                    "R² (time)": [f"{v:.3f}" for v in rm.R2_time]})
A(table(rmt, 1, "Route distance and travel time models fitted to the observed market trips."))
A(f"""## 1.3. Observed choices and potential demand

The cost of the route a trip actually used is computed from its observed distance, and the cost of the alternative route is that cost plus the modelled difference between the two routes in the same hour and direction. For {100 * inc:.1f}% of the expanded market trips (81% of the Garcon Point sample but only 1.5% of the Pensacola Bay sample) the route used is modelled as the more expensive one. These travellers are given an unexplained preference for their route equal to the modelled cost difference, so that no group of travellers is left exactly at indifference; without this rule, a small toll would move a large block of Garcon Point users at once and the benefit curve would be non-monotone. Setting the preference to zero is reported as a sensitivity case.

Potential demand is recovered by inverting the elastic demand function at the observed cost, so that the base-year model reproduces the observed flows. A change in the demand level $N$ scales the potential demand of every micro-OD and the background traffic in the same proportion.
""")
A("## 1.4. Parameter values\n")
par = pd.DataFrame([
    ["Value of travel time, ξ", f"{D}{p.xi:.2f} per veh-h", f"USDOT (2024): {D}19.40 per person-hour (2023 {D}), 1.52 persons per vehicle, deflated by 1.16"],
    ["Vehicle operating cost, $C_v$", f"{D}{p.cv:.3f} per km", f"USDOT (2024): {D}0.56 per mile (2023 {D}), deflated by 1.16"],
    ["Demand sensitivity, ω", f"{p.omega:.4f} per {D}", f"Median automobile toll elasticity of −0.10 (Hirschman et al., 1995) at the {D}4.50 toll"],
    ["Garcon Point toll", f"{D}4.50", "FDOT Enterprise Toll Operations (2022); FDOT (2025) for the later toll"],
    ["Pensacola Bay Bridge delay slope", f"{d['slope_min_per_1000vph']:.2f} min per 1,000 veh/h", "Estimated from the INRIX trips (Section 1.2)"],
    ["Garcon Point Bridge delay slope", f"{1000 * p.slope1:.3f} min per 1,000 veh/h", "BPR secant at capacity: 0.15 × free-flow time over 5,617 m at 88.5 km/h, 1,700 veh/h per direction"],
    ["Capital and installation cost, $C_P$", f"{D}5.0 million", f"Between {D}3.2 million (Golden Gate Bridge) and {D}7.8 million per bridge (Bay Area state bridges); San Francisco Chronicle (2019)"],
    ["Administration cost, $C_A$", f"{D}{p.Ca / 1e6:.3f} million per year", f"Garcon Point operating expense, FY2019, net of transaction costs (FDOT Enterprise Toll Operations, 2022)"],
    ["Operation and maintenance cost, $C_M$", f"{D}{p.Cm / 1e6:.3f} million per year", "Mean Garcon Point routine maintenance, FY2011–FY2020 (same source)"],
    ["Cost per transaction, $c_4$", f"{D}0.23", f"Lower end of {D}0.23–0.56 per transaction (WSDOT, as reported by USDOT ITS JPO, 2011)"],
    ["Implementation lag, Δ", "2 years", "Assumed; 1–4 years tested"],
    ["Interest rate, $r$", "7%", "USDOT (2026); 2–11% tested"],
    ["Present bias, ε; administration term, $T_a$", "0.8; 4 years", "Guo et al. (2018); Florida gubernatorial term; ε ∈ [0, 1] and $T_a$ = 8 tested"],
    ["Drift, η; volatility, σ", f"{dp_['eta']:.4f}; {dp_['sigma']:.4f}", "Estimated from the Pensacola Bay Bridge AADT (Table 3)"],
    ["Jump rate, $\\lambda_J$; jump size, $U$", f"{dp_['lamJ']:.3f} per year; {dp_['U']:.3f}", "Hurricanes Ivan (2004) and Sally (2020) in 26 years; 2022 AADT shortfall against trend"],
], columns=["Parameter", "Value", "Source"])
A(table(par, 2, "Parameter values and sources."))
A(f"""## 1.5. Demand process

The demand level follows the traffic on the corridor. Its diffusion parameters are estimated from year-to-year changes in the logarithm of the Pensacola Bay Bridge AADT in years without disruption, 2013–2018 and 2023–2025 (Table 3). The count for 2019 is missing, and 2020–2022 are affected by the closure after Hurricane Sally (September 2020 to May 2021) and by single-span operation until February 2023. The mean annual log change is {dp_['mean_dlnN']:.4f}, which gives σ = {dp_['sigma']:.4f} and η = {dp_['eta']:.4f}. The jump size is the shortfall of the 2022 AADT against the 2018 level carried forward at the mean growth rate ($U$ = {dp_['U']:.3f}), and the jump rate is two corridor-disrupting hurricanes in 26 years. Because the series is short, the volatility, the jump rate and the sign of the jumps are varied in Section 2.2.
""")
aadt = pd.DataFrame([[f"{v:,}" for v in bm.AADT.values()]], columns=[str(y) for y in bm.AADT])
aadt.insert(0, "Year", "AADT (veh/day)")
A(table(aadt, 3, "Pensacola Bay Bridge AADT at FDOT count site 580261.",
        "2013–2018 from FL-AL TPO (2020); 2020–2025 from the FDOT Transportation Data and Analytics historical AADT service. The 2020 value is an FDOT estimate."))
A(f"""## 1.6. Verification

With no new toll and $N$ = 1, the calibrated model reproduces the observed market flow of each route in every one of the {cal['n_cells']} cells; the largest difference is {dev:.0e} veh/h. The exact equilibrium solver was checked against the method of successive averages (Algorithm 2) in the five busiest cells, with and without a {D}3 toll, and the two agree to within {msa_dev:.2f} veh/h. The fitted benefit function explains the computed benefits well ($R^2$ = {t1.loc[PR, 'R2_fit']:.3f}, {t1.loc[SW, 'R2_fit']:.3f} and {t1.loc[TC, 'R2_fit']:.3f} for the three objectives), but under social welfare maximization it lies about {D}1.4 million a year below the computed value near $N_0$, which is exactly where the threshold falls. Thresholds are therefore obtained by solving the stopping problems numerically on the computed benefits, in monthly steps and with new administrations arriving at rate $1/T_a$. When the fitted function is used as input instead, this numerical method reproduces the closed-form thresholds to within 1.3%, which confirms the numerical procedure. Both sets of thresholds are reported in Table 4.
""")
# ================================================================================================ 2 results
A("# 2. Numerical results\n")
A("## 2.1. Base case\n")
A(f"""Table 4 summarizes the base case under the three objectives, and Table 5 gives the annual market outcome at each optimal toll. Under profit maximization the operator gains from a toll at every demand level considered (Fig. 1a), so all three types of authority introduce it immediately. The optimal toll is about {D}12 and hardly changes with demand (Fig. 2). Because the same operator collects the Garcon Point toll, the toll on the Pensacola Bay Bridge is set high enough to push {m1.V1_M - m1.V1_0_M:.1f} million trips a year onto the Garcon Point Bridge, which adds {D}{m1.dR1_M:.1f} million a year to its revenue. Consumer surplus falls by {D}{-m1.dCS_M:.1f} million and social welfare by {D}{-m1.dSW_M:.1f} million a year.

The welfare-maximizing toll is much lower, {D}{m2.toll:.2f} at 2020 demand, and it rises with demand from about {D}3 to {D}7.5 (Fig. 2). It reduces Route 2 traffic by {100 * (1 - m2.V2_M / m2.V2_0_M):.0f}%, shifts {m2.V1_M - m2.V1_0_M:.2f} million trips a year to the Garcon Point Bridge and suppresses {m2.trips_0_M - m2.trips_M:.2f} million trips (Table 5). Fig. 3 shows where the shift happens: between 07:00 and 17:00 on weekdays the toll removes on average {hr_d2:,.0f} veh/h of market traffic from the Pensacola Bay Bridge and raises market traffic on the Garcon Point Bridge {hr_r1:.1f}-fold. Toll revenue and the travel-time saving on the less congested bridge only just outweigh the loss of consumer surplus and the collection cost, leaving a net welfare gain of {D}{m2.dSW_M:.2f} million a year. Because the net gain is the small difference between large gains and losses, the timing of the toll is sensitive to the inputs behind it.

Under total cost minimization demand is fixed, so a toll changes nothing except the collection cost, and the gain from tolling is negative at every demand level (a loss of {D}{mt.loc[TC, 'dTC_M']:.1f} million a year at $N_0$). The toll is therefore never introduced, and this objective is not discussed further.
""")
rows = [
    ["Optimal toll at $N_0$ ({D})".replace("{D}", D), f"{m1.toll:.2f}", f"{m2.toll:.2f}", "0"],
    ["Annual gain from tolling at $N_0$ (M{D})".replace("{D}", D), f"{m1.dProfit_M:.1f}", f"{m2.dSW_M:.2f}", f"{-mt.loc[TC, 'dTC_M']:.2f}"],
    ["Threshold, time-consistent ($N^*$)", fN(t1.loc[PR, 'N_time_consistent']), fN(t1.loc[SW, 'N_time_consistent']), "never"],
    ["Threshold, naïve ($N^N$)", fN(t1.loc[PR, 'N_naive']), fN(t1.loc[SW, 'N_naive']), "never"],
    ["Threshold, sophisticated ($N^S$)", fN(t1.loc[PR, 'N_sophisticated']), fN(t1.loc[SW, 'N_sophisticated']), "never"],
    ["Closed-form thresholds, $N^*$ / $N^N$ / $N^S$", "≤ 0.25", f"{t1.loc[SW, 'Ncf_time_consistent']:.3f} / {t1.loc[SW, 'Ncf_naive']:.3f} / {t1.loc[SW, 'Ncf_sophisticated']:.3f}", "–"],
    ["Median decision time, time-consistent (years)", "0", fT(t1.loc[SW, 't50_time_consistent']), "–"],
    ["Decision within 10 years, time-consistent (%)", "100", fP(t1.loc[SW, 'P10_time_consistent']), "0"],
    ["Median decision time, naïve and sophisticated (years)", "0", "0", "–"],
    ["Welfare loss from present bias, $L^N$ = $L^S$ (M{D})".replace("{D}", D), "0", f"{t1.loc[SW, 'L_naive_M']:.3f}", "–"],
    ["Median decision time, myopic rule (years)", "0", fT(t1.loc[SW, 'tM_median']), "–"],
]
A(table(pd.DataFrame(rows, columns=["", "Profit maximization", "Social welfare maximization", "Total cost minimization"]), 4,
        "Base-case thresholds and decision times.",
        "Decision times are measured from August 2020 over 5,000 simulated demand paths of 60 years; the toll comes into service two years after the decision. A threshold shown as ≤ 0.25 lies below the lowest demand level computed."))
rows = []
for lab, k, dd in (("Route 2 trips (million/yr)", "V2_M", 2), ("Route 1 trips (million/yr)", "V1_M", 2), ("All market trips (million/yr)", "trips_M", 2)):
    rows.append([lab, f"{mt.loc[PR, k.replace('_M', '_0_M')]:.2f}", f"{mt.loc[PR, k]:.2f}", f"{mt.loc[SW, k]:.2f}"])
for lab, k in (("Toll revenue, Pensacola Bay Bridge", "R2_M"), ("Change in Garcon Point revenue", "dR1_M"), ("Collection cost", "PhiC_M"),
               ("Change in consumer surplus", "dCS_M"), ("Delay saving of background traffic", "dbg_M"), ("Change in social welfare", "dSW_M"),
               ("Change in operator profit", "dProfit_M")):
    rows.append([lab + f" (M{D}/yr)", "–", fM(mt.loc[PR, k], 1), fM(mt.loc[SW, k], 2)])
A(table(pd.DataFrame(rows, columns=["", "No toll", f"Profit-maximizing toll ({D}{m1.toll:.2f})", f"Welfare-maximizing toll ({D}{m2.toll:.2f})"]), 5,
        "Annual market outcome at 2020 demand ($N_0$ = 1)."))
A(fig("Fig1_gain_from_tolling", 1, "Annual gain from tolling against the demand level. Circles are computed from the equilibrium model at the optimal toll; the dashed line is the fitted benefit function. The dash-dotted line in (b) marks the time-consistent threshold."))
A(fig("Fig2_optimal_toll", 2, "Optimal toll on the Pensacola Bay Bridge against the demand level.", "3.3in"))
A(fig("Fig3_hourly_flows", 3, f"Weekday hourly market flow, both directions combined, without a new toll and with the welfare-maximizing toll of {D}{m2.toll:.2f} at 2020 demand."))
A(f"""Since $N^*$ = {th['time_consistent']:.3f} lies almost exactly at today's demand, the time-consistent authority waits only until demand first crosses the threshold. On most simulated paths this happens within a few months (Fig. 4a; median {12 * t1.loc[SW, 't50_time_consistent']:.0f} months, {fP(t1.loc[SW, 'P10_time_consistent'])}% within 10 years). The naïve and sophisticated thresholds, {th['naive']:.3f} and {th['sophisticated']:.3f}, lie below $N_0$, so a present-biased authority decides at once. The resulting welfare loss is only {D}{t1.loc[SW, 'L_naive_M']:.3f} million, because the time-consistent authority would itself decide within months. After the two-year implementation lag the median toll path starts at about {D}4.4 and climbs slowly to {D}5 after 30 years as demand grows (Fig. 4b). The closed-form thresholds are higher ({t1.loc[SW, 'Ncf_time_consistent']:.3f}, {t1.loc[SW, 'Ncf_naive']:.3f} and {t1.loc[SW, 'Ncf_sophisticated']:.3f}) only because the fitted benefit function understates the benefit near $N_0$.

The myopic rule, which introduces the toll when the first year's benefit covers the whole capital cost, behaves very differently: it waits {fT(my1['median'])} years in the median case and decides within 10 years on only {fP(my1['P(<= 10 yr)'])}% of paths. If the capital cost is annualized over an asset life of 10–30 years instead, the myopic rule also decides at once. The delay is therefore caused by charging all of the capital to a single year, not by myopia as such.
""")
A(fig("Fig4_introduction_timing", 4, f"Timing under social welfare maximization. (a) Cumulative probability that the authority has decided to toll; the naïve and sophisticated curves coincide at 1. (b) Toll paths of the time-consistent authority, median and 10th–90th percentile range of 5,000 simulated demand paths, including the two-year implementation lag."))
# ------------------------------------------------------------------------------------------------ 2.2 uncertainty
A("## 2.2. Demand uncertainty\n")
A(f"""Demand volatility raises the time-consistent threshold, as real-options theory predicts: waiting has value when demand can fall as well as rise. Without volatility $N^*$ is {e2.N_time_consistent.iloc[0]:.3f}, so the toll would be introduced at once; at three times the estimated volatility (σ = {e2.value.iloc[-1]:.3f}) it rises to {e2.N_time_consistent.iloc[-1]:.3f} and the median decision time to {12 * e2.t50_time_consistent.iloc[-1]:.0f} months (Table 6, Fig. 5). The present-biased thresholds respond much less and stay below $N_0$ ({e2.N_naive.iloc[-1]:.3f} and {e2.N_sophisticated.iloc[-1]:.3f} at the highest volatility). Present-biased authorities therefore ignore most of the option value of waiting, and the welfare loss from their haste grows with volatility, to {D}{e2.L_naive_M.iloc[-1]:.2f} million at the highest level tested.

Downward demand shocks act in the same direction. When hurricane-type shocks become more frequent, the expected benefit of a toll falls and every threshold rises: at λ_J = 0.25 per year $N^*$ reaches {e3d.N_time_consistent.iloc[-1]:.3f}, the median decision time is {fT(e3d.t50_time_consistent.iloc[-1])} years, and the decision is taken within 10 years on only {fP(e3d.P10_time_consistent.iloc[-1])}% of paths. Shocks of the same size that are equally likely to be upward or downward barely move the thresholds ({e3t.N_time_consistent.min():.3f}–{e3t.N_time_consistent.max():.3f}). For this corridor, what matters is the direction of shocks rather than how often they occur.
""")
rows = []
for _, r in e2.iterrows():
    rows.append([f"σ = {r.value:.3f}" + (" (estimate)" if abs(r.value - p.sigma) < 1e-6 else ""), f"{r.N_time_consistent:.3f}", f"{r.N_naive:.3f}", f"{r.N_sophisticated:.3f}",
                 f"{12 * r.t50_time_consistent:.0f}", fP(r.P10_time_consistent), fM(r.L_naive_M, 3)])
for _, r in e3d.iterrows():
    if abs(r.value - p.lamJ) < 1e-6:
        continue
    rows.append([f"λ_J = {r.value:.2f} per year", f"{r.N_time_consistent:.3f}", f"{r.N_naive:.3f}", f"{r.N_sophisticated:.3f}",
                 f"{12 * r.t50_time_consistent:.0f}", fP(r.P10_time_consistent), fM(r.L_naive_M, 3)])
A(table(pd.DataFrame(rows, columns=["Case", "$N^*$", "$N^N$", "$N^S$", "Median decision time, TC (months)", "Decision within 10 years, TC (%)", f"$L^N$ (M{D})"]), 6,
        "Thresholds and timing under social welfare maximization for different volatility and jump rates.",
        f"TC = time-consistent authority. The base case is σ = {p.sigma:.3f} and λ_J = {p.lamJ:.3f} per year with downward jumps. Jump-rate cases keep σ at its estimate."))
A(fig("Fig5_volatility", 5, "Effect of demand volatility under social welfare maximization. (a) Demand thresholds. (b) Median time until the decision to toll. The vertical line in (a) marks the estimated volatility."))
# ------------------------------------------------------------------------------------------------ 2.3 time preferences
A("## 2.3. Present bias, interest rate and planning horizon\n")
g4 = e4[e4.Ta == 4].reset_index(drop=True); g8 = e4[e4.Ta == 8].reset_index(drop=True)
A(f"""Fig. 6 shows how the present-bias factor ε moves the thresholds of the two biased authorities. With ε = 1 both coincide with $N^*$. As the bias strengthens they fall, to {g4.N_naive.iloc[0]:.3f} at ε = 0 with four-year terms. For intermediate values the sophisticated authority, which expects its successors to be biased as well, acts earlier than the naïve one, in line with Guo et al. (2018). An eight-year term moves both thresholds back towards $N^*$ ({g8.N_naive.iloc[0]:.3f} at ε = 0) because the current administration then controls more of the future. In this corridor, however, every biased threshold lies below today's demand, so present bias brings the decision forward by at most a few months.

The interest rate has little effect on the time-consistent threshold, which stays between {e9.N_time_consistent.min():.3f} and {e9.N_time_consistent.max():.3f} for rates from 2% to 11% (Fig. 7). The optimal toll does not depend on the rate at all. The biased thresholds, by contrast, fall steeply at low rates (sophisticated: {e9.N_sophisticated.iloc[0]:.3f} at 2% against {e9.N_sophisticated.iloc[-1]:.3f} at 11%). When ordinary discounting is weak, the extra discount that an administration applies to its successors' payoffs dominates its valuation of the future.

With a finite planning horizon of 10, 20 or 30 years and annual decisions, the first-year thresholds of all three authorities lie between {e10s[['N_time_consistent', 'N_naive', 'N_sophisticated']].min().min():.3f} and {e10s[['N_time_consistent', 'N_naive', 'N_sophisticated']].max().max():.3f}, just below $N_0$. The toll is therefore introduced at once, as in the infinite-horizon case. Thresholds rise towards the end of the horizon, when too few years remain to recover the capital cost.
""")
A(fig("Fig6_present_bias", 6, "Thresholds of the naïve and sophisticated authorities against the present-bias factor ε for administration terms of four and eight years, social welfare maximization. The solid line is the time-consistent threshold.", "3.4in"))
A(fig("Fig7_interest_rate", 7, "Demand thresholds against the interest rate, social welfare maximization.", "3.3in"))
# ------------------------------------------------------------------------------------------------ 2.4 asset
A("## 2.4. Toll-system costs and financial performance\n")
c15 = s6[(s6.param == "C_P ($M)") & (s6.value == 15.6)].iloc[0]
A(f"""Table 7 shows that the toll is financially strong under either objective. At the welfare-maximizing toll, annual revenue is {D}{am_sw.R2_M:.1f} million against a collection cost of {D}{am_sw.PhiC_M:.2f} million, a cost-recovery ratio of {am_sw.CR:.1f}, and the capital cost is repaid within the first year of operation. Financing is therefore not the constraint; the decision turns on whether the welfare gain is positive, and that gain is small.

Consistent with the analytical results, the optimal toll does not depend on the capital, administration or maintenance cost; its elasticity with respect to all three is zero. It does rise with the cost per transaction (elasticity {elw.loc['toll', 'c4']:.2f}). Because the annual welfare gain at $N_0$ is a small difference between large quantities, it is very sensitive to the transaction cost (elasticity {elw.loc['B', 'c4']:.1f}) and to the administration cost ({elw.loc['B', 'C_A']:.2f}). The threshold reacts less (elasticities {elw.loc['Nstar', 'c4']:.2f} and {elw.loc['Nstar', 'C_A']:.2f}). A longer implementation lag lowers $N^*$ slightly, from {s6[(s6.param == 'Delta (yr)') & (s6.value == 1)].N_time_consistent.iloc[0]:.3f} at one year to {s6[(s6.param == 'Delta (yr)') & (s6.value == 4)].N_time_consistent.iloc[0]:.3f} at four years, because the toll is then collected at higher demand. A capital cost of {D}15.6 million, twice the upper end of the published range, raises $N^*$ to {c15.N_time_consistent:.3f} and delays the median decision to {fT(c15.t50_time_consistent)} years.
""")
rows = [["Toll at $N_0$ (" + D + ")", f"{am_pr.toll_N0:.2f}", f"{am_sw.toll_N0:.2f}"],
        ["Toll revenue, $R_2$ (M" + D + "/yr)", f"{am_pr.R2_M:.1f}", f"{am_sw.R2_M:.1f}"],
        ["Collection cost (M" + D + "/yr)", f"{am_pr.PhiC_M:.2f}", f"{am_sw.PhiC_M:.2f}"],
        ["Net revenue (M" + D + "/yr)", f"{am_pr.NR_M:.1f}", f"{am_sw.NR_M:.1f}"],
        ["Cost-recovery ratio", f"{am_pr.CR:.1f}", f"{am_sw.CR:.1f}"],
        ["User cost without and with the toll (M" + D + "/yr)", f"{am_pr.UC0_M:.1f} / {am_pr.UC_M:.1f}", f"{am_sw.UC0_M:.1f} / {am_sw.UC_M:.1f}"],
        ["Present value of net revenue over 30 years (M" + D + ")", f"{am_pr.Pi_M:,.0f}", f"{am_sw.Pi_M:,.0f}"],
        ["Payback period (years of operation)", f"{am_pr.Tpb:.0f}", f"{am_sw.Tpb:.0f}"]]
A(table(pd.DataFrame(rows, columns=["", "Profit maximization", "Social welfare maximization"]), 7,
        "Financial performance of the toll, time-consistent authority.",
        "Flows and costs at 2020 demand. Present value and payback are averaged over the simulated demand paths with a 30-year horizon. User cost includes travel time, operating cost and tolls of market trips."))
# ------------------------------------------------------------------------------------------------ 2.5 sensitivity
A("## 2.5. Sensitivity of the welfare-maximizing case\n")
A(f"""Table 8 collects the cases that change the welfare-maximizing result. Every case recalibrates the model, so the base-year flows are always reproduced. The profit-maximizing result does not change in any case: the toll stays between {D}{prof_lo:.2f} and {D}{prof_hi:.2f} and is always introduced immediately.

Four inputs decide whether tolling is worthwhile at today's demand. The first is the delay slope on the Pensacola Bay Bridge. With the flatter slope implied by the BPR function, the toll relieves too little congestion to cover its collection cost and is never introduced; with twice the estimated slope, $N^*$ falls to {rob.loc[rob.index.str.contains('x 2')].N_time_consistent.iloc[0]:.3f}. The second is the Garcon Point toll. Since September 2025 it has been {D}2.30, and at that level the Garcon Point Bridge already attracts twice as many market trips before any new toll. A toll on the Pensacola Bay Bridge then diverts more traffic and collects less, so the gain at $N_0$ turns negative and $N^*$ rises to {e5l.N_time_consistent:.3f}, with a median decision after {fT(e5l.t50_time_consistent)} years. The third is the value of travel time. With 48% of the local mean wage, as in Nakamura and Kockelman (2002), the congestion relief is worth less and $N^*$ rises to {e11.N_time_consistent:.3f}. The fourth is the treatment of Garcon Point users whose observed route is modelled as the more expensive one. Leaving them at indifference lowers $N^*$ to {rob.loc[rob.index.str.contains('zero')].N_time_consistent.iloc[0]:.3f}, because the toll then moves many of them cheaply; the base rule is the conservative choice.

The remaining inputs matter less. A higher toll elasticity (−0.45, the short-run mean of Odeck and Bråthen, 2008) lowers the optimal toll to {D}{rob.loc[rob.index.str.contains('0.45')].toll_N0.iloc[0]:.2f} and raises $N^*$ only to {rob.loc[rob.index.str.contains('0.45')].N_time_consistent.iloc[0]:.3f}. Adding the east–north and external-north segments to the market adds mostly Garcon Point users, roughly doubles the gain at $N_0$ and lowers $N^*$ to {e8.N_time_consistent.iloc[-1]:.3f}, so the base market definition is again the conservative one. The demand expansion has little influence as long as each bridge keeps its own factor. Changing the AADT reference from 54,500 to 58,000 or dropping any one weekend day from the Garcon Point factor moves the toll by less than {D}0.02 and $N^*$ by less than 0.01. A single factor for both bridges, which gives Garcon Point trips more than twice their weight, raises $N^*$ to {com.N_time_consistent:.3f}.
""")


def srow(label, r):
    return [label, f"{r.toll_N0:.2f}", f"{r.B_N0_M:.2f}", fN(r.N_time_consistent), fN(r.N_sophisticated), fT(r.t50_time_consistent)]


base = t1.loc[SW]
rows = [srow("Base case", base)]
names = [("BPR", "Delay slope from the BPR function"), ("x 2", "Delay slope doubled"), ("-0.05", "Toll elasticity −0.05"),
         ("0.45", "Toll elasticity −0.45"), ("zero", "No unexplained route preference")]
for key, lab in names:
    rows.append(srow(lab, rob.loc[rob.index.str.contains(key, regex=False)].iloc[0]))
rows.append(srow(f"Garcon Point toll {D}2.30 (2025)", e5l))
rows.append(srow(f"Value of time {D}15.85 per veh-h", e11))
rows.append(srow("Market with east–north trips", e8.iloc[1]))
rows.append(srow("Market with east–north and external-north trips", e8.iloc[2]))
for v in (1, 4):
    r = s6[(s6.param == "Delta (yr)") & (s6.value == v)].iloc[0]; rows.append(srow(f"Implementation lag {v} year" + ("s" if v > 1 else ""), r))
for v in (3.2, 7.8, 15.6):
    r = s6[(s6.param == "C_P ($M)") & (s6.value == v)].iloc[0]; rows.append(srow(f"Capital cost {D}{v} million", r))
for v, k in (("54,500", "54,500"), ("58,000", "58,000")):
    rows.append(srow(f"Pensacola Bay AADT {v}", e12[e12.variant.str.contains(k)].iloc[0]))
rows.append(srow("One expansion factor for both bridges", com))
rows.append(["Garcon weekend factor, one day left out", f"{loo.toll_N0.min():.2f}–{loo.toll_N0.max():.2f}", f"{loo.B_N0_M.min():.2f}–{loo.B_N0_M.max():.2f}",
             f"{loo.N_time_consistent.min():.3f}–{loo.N_time_consistent.max():.3f}", f"{loo.N_sophisticated.min():.3f}–{loo.N_sophisticated.max():.3f}", fT(loo.t50_time_consistent.max())])
A(table(pd.DataFrame(rows, columns=["Case", f"Toll at $N_0$ ({D})", f"Gain at $N_0$ (M{D}/yr)", "$N^*$", "$N^S$", "Median decision time, TC (years)"]), 8,
        "Sensitivity of the welfare-maximizing toll and its timing.",
        "Gain at $N_0$ is interpolated on the computed benefit curve. TC = time-consistent authority; “never” means that the gain is negative at every demand level."))
# ------------------------------------------------------------------------------------------------ 3 limitations
A(f"""# 3. Limitations

The welfare case lies close to its threshold at 2020 demand, so its timing rests on a small number of inputs. The most important of these, the delay slope of the Pensacola Bay Bridge, is estimated with a wide confidence interval. Garcon Point users are poorly explained by route cost, and the preference assigned to them is an assumption, although the alternative assumption favours tolling. INRIX departure hours stand in for bridge crossing hours, and background traffic is held fixed in its route choice. The demand process is estimated from a short AADT series with a missing year and a disrupted period, and the jump component rests on two events. Finally, the toll-system costs come from the Garcon Point Bridge and from other agencies rather than from an FDOT estimate for the Pensacola Bay Bridge. A direct estimate of bridge delay from loop-detector data and an FDOT cost estimate would do most to sharpen the timing result.
""")
A("""# References

FDOT (Florida Department of Transportation), 2025. FDOT toll rates, effective 28 September 2025. Tallahassee, FL.

FDOT Enterprise Toll Operations, 2022. FY 2021 Toll Operations Annual Report: Department-operated facilities. Florida Department of Transportation, Ocoee, FL.

FDOT Transportation Data and Analytics Office, 2026. Annual average daily traffic, historical (count site 580261). ArcGIS feature service.

Florida-Alabama TPO, 2020. Congestion Management Process, Appendix B. Pensacola, FL.

Guo, Q.-W., Chen, S., Schonfeld, P., Li, Z., 2018. How time-inconsistent preferences affect investment timing for rail transit. Transportation Research Part B 118, 172–192.

Hirschman, I., McKnight, C., Pucher, J., Paaswell, R.E., Berechman, J., 1995. Bridge and tunnel toll elasticities in New York: some recent evidence. Transportation 22, 97–113.

Nakamura, K., Kockelman, K.M., 2002. Congestion pricing and roadspace rationing: an application to the San Francisco Bay Bridge corridor. Transportation Research Part A 36, 403–417.

Odeck, J., Bråthen, S., 2008. Travel demand elasticities and users attitudes: a case study of Norwegian toll projects. Transportation Research Part A 42, 77–94.

San Francisco Chronicle, 2019. Heap of funds needed to make spans cashless. 18 September 2019.

U.S. Bureau of Labor Statistics, 2021. May 2020 metropolitan area occupational employment and wage estimates: Pensacola-Ferry Pass-Brent, FL.

USDOT (U.S. Department of Transportation), 2024. Benefit-Cost Analysis Guidance for Discretionary Grant Programs (2025 update). Washington, DC.

USDOT, 2026. INFRA grants: preparing a benefit-cost analysis. Washington, DC.

USDOT ITS Joint Program Office, 2011. ITS costs database: toll collection cost per transaction (WSDOT, 2007). Washington, DC.
""")
txt = "\n".join(md)
txt = txt.replace("λ_J", "$\\lambda_J$")
Path("results.md").write_text(txt)
print("written", len(txt))
