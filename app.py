"""Streamlit dashboard for the bridge toll timing model.  Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import toll_model as tm

# Streamlit Cloud can keep an older copy of toll_model in memory after a redeploy.
# Reload it when it does not match the version this page was written for.
if getattr(tm, "MODEL_VERSION", None) != "2026-12-10a":
    tm = importlib.reload(tm)

st.set_page_config(page_title="Bridge Toll Timing", page_icon="🌉", layout="wide")

# ------------------------------------------------------------------------- black / white styling
st.markdown("""
<style>
html { font-size: 19px; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, label, [data-testid="stWidgetLabel"] p { font-size: 1.05rem !important; }
[data-testid="stCaptionContainer"] { font-size: 0.95rem !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p, [data-testid="stMetricValue"] div { font-size: 2.0rem !important; }
.stTabs [data-baseweb="tab"] p { font-size: 1.15rem !important; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"], .main, .block-container {
    background-color: #000000 !important; color: #FFFFFF !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background-color: #0b0b0b !important; }
h1, h2, h3, h4, h5, h6, p, label, span, li, div, .stMarkdown { color: #FFFFFF; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #FFFFFF !important; }
[data-testid="stMetric"] { background:#111111; border:1px solid #2a2a2a; border-radius:8px; padding:10px 14px; }
input, textarea, [data-baseweb="select"] > div { background-color:#141414 !important; color:#FFFFFF !important; font-size:1rem !important; }
.stTabs [data-baseweb="tab"] { color:#FFFFFF; }
.stDownloadButton button, .stButton button { background:#141414; color:#FFFFFF; border:1px solid #4FA3FF; }
.stDownloadButton button:hover, .stButton button:hover { background:#4FA3FF; color:#000000; }
code { color:#9fd0ff; background:#111111; }
</style>
""", unsafe_allow_html=True)

PLOT = dict(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000",
            font=dict(color="#FFFFFF", size=16), title_font=dict(size=19),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=14), orientation="h", yanchor="top", y=-0.25, x=0),
            margin=dict(l=10, r=10, t=60, b=70))
COLOR = {"time_consistent": "#FFFFFF", "naive": "#FFB347", "sophisticated": "#FF6B8B", "blue": "#4FA3FF", "grey": "#9AA5AD"}
M = 1e6


def styled(fig, title=None, h=420):
    fig.update_layout(**PLOT, height=h, title=title)
    fig.update_xaxes(gridcolor="#222222", zerolinecolor="#444444", tickfont=dict(size=14), title_font=dict(size=16))
    fig.update_yaxes(gridcolor="#222222", zerolinecolor="#444444", tickfont=dict(size=14), title_font=dict(size=16))
    return fig


if "chart_reset" not in st.session_state:
    st.session_state.chart_reset = 0


def chart(where, fig, key):
    zoom = st.session_state.get("allow_zoom", False)
    if not zoom:
        fig.update_layout(dragmode=False)
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
    cfg = {"displayModeBar": True, "displaylogo": False, "scrollZoom": False, "doubleClick": "reset",
           "modeBarButtonsToRemove": ["lasso2d", "select2d"] + ([] if zoom else ["zoom2d", "pan2d", "zoomIn2d",
                                                                                  "zoomOut2d", "autoScale2d"])}
    where.plotly_chart(fig, width="stretch", config=cfg, key=f"{key}-{st.session_state.chart_reset}")


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def money(v):
    return "–" if v is None or not np.isfinite(v) else ("−" if v < 0 else "") + f"${abs(v) / M:,.2f}M"


def times(v):
    if v is None or not np.isfinite(v):
        return "never"
    return f"now (below {BASE} demand)" if v <= 1 else f"{v:.2f}× {BASE} demand"


def short(v):
    if v is None or not np.isfinite(v):
        return "–"
    s = "−" if v < 0 else ""
    v = abs(v)
    return f"{s}${v / 1e9:.2f}B/yr" if v >= 1e9 else f"{s}${v / 1e6:.1f}M/yr"


DEFAULT_DATA = tm.load_data()
if DEFAULT_DATA is None:
    st.error("Hourly demand data not found: data/market_hourly.csv is missing from the app folder.")
    st.stop()


def template_csv():
    t = DEFAULT_DATA.rename(columns={"garcon_point_veh": "alternative_route_veh", "pensacola_bay_veh": "bridge_veh"})
    return csv_bytes(t[["day_type", "hour", "bridge_veh", "alternative_route_veh"]])


# ------------------------------------------------------------------------- sidebar: inputs
d = tm.Params()
ss = st.session_state
sb = st.sidebar
sb.title("Inputs")
sb.caption("Illustrative values, not calibrated.")

sb.toggle("Allow zoom and pan on charts", value=False, key="allow_zoom")
if sb.button("↺ Reset all charts to original view"):
    ss.chart_reset += 1

with sb.expander("Bridge and route data", expanded=False):
    source = st.radio("Bridge", ["Pensacola Bay Bridge (INRIX 2020)", "Enter values"],
                      help="Enter values: run the same model with another bridge's traffic, routes and tolls.")
    CUSTOM = source == "Enter values"
    if not CUSTOM:
        BR, ALT, BASE = "Pensacola Bay Bridge", "Garcon Point", "2020"
        DATA = DEFAULT_DATA
        g_label = st.selectbox("Existing Garcon Point toll", list(tm.GARCON_TOLLS))
        tau1 = tm.GARCON_TOLLS[g_label]
        L2, T2, L1, T1 = d.L2_km, d.T2_min, d.L1_km, d.T1_min
    else:
        BR = st.text_input("Name of the bridge to be tolled", "Bridge") or "Bridge"
        ALT = st.text_input("Name of the alternative route", "Alternative route") or "Alternative route"
        BASE = str(st.number_input("Year of the traffic data", 1990, 2100, 2024, 1))
        st.markdown("**Hourly traffic** (vehicles per hour, 24 weekday and 24 weekend rows)")
        st.download_button("⬇ Template (CSV)", template_csv(), "hourly_traffic_template.csv", "text/csv")
        up = st.file_uploader("Upload hourly traffic (CSV)", type="csv")
        DATA = DEFAULT_DATA
        if up is not None:
            try:
                DATA = tm.load_data(up.getvalue().decode("utf-8-sig"))
            except Exception as err:
                st.error(f"Could not read the file: {err}")
        if up is None or DATA is DEFAULT_DATA:
            st.caption("No valid file yet: the Pensacola Bay hourly counts are used until one is uploaded.")
        st.markdown("**Routes** (typical trip between the two sides)")
        L2 = st.number_input(f"Trip length via {BR} (km)", 0.1, 500.0, round(d.L2_km, 2), 0.5)
        T2 = st.number_input(f"Trip time via {BR} (min)", 0.5, 600.0, round(d.T2_min, 1), 0.5)
        L1 = st.number_input(f"Trip length via {ALT} (km)", 0.1, 500.0, round(d.L1_km, 2), 0.5)
        T1 = st.number_input(f"Trip time via {ALT} (min)", 0.5, 600.0, round(d.T1_min, 1), 0.5)
        tau1 = st.number_input(f"Existing toll on {ALT} ($)", 0.0, 50.0, 0.0, 0.25)

with sb.expander("Planning horizon and time preferences", expanded=True):
    horizon = st.radio("Planning horizon", ["Infinite", "Finite"], horizontal=True,
                       help="Infinite: the continuous-time model of Guo et al. (2018, 2023). Finite: decisions once a "
                            "year up to the horizon, solved by backward induction.")
    finite = horizon == "Finite"
    if finite:
        ss.setdefault("H", 30)
        ss["H_slider"], ss["H_box"] = ss["H"], ss["H"]
        st.slider("Horizon (years)", 5, 100, key="H_slider", on_change=lambda: ss.update(H=ss["H_slider"]))
        st.number_input("or type the horizon (years)", 5, 100, step=1, key="H_box",
                        on_change=lambda: ss.update(H=int(ss["H_box"])))
    r = st.slider("Interest rate r (%)", 2.0, 11.0, d.r * 100, 0.5) / 100
    term = st.number_input("Administration term (years)", 1, 20, int(d.term), 1,
                           help="Finite horizon: each administration lasts exactly this long (4 or 8 years are "
                                "examples). Infinite horizon: the average time between new decision-makers.")
    eps = st.slider("Present bias ε (1 = none)", 0.0, 1.0, d.eps, 0.05,
                    help="Weight an administration gives to benefits after its own term.")

with sb.expander("Travel market", expanded=False):
    vot_mode = st.radio("Value of time", ["Enter value", "From hourly wage"], horizontal=True)
    if vot_mode == "Enter value":
        xi = st.number_input("Value of time ($/hour)", 1.0, 200.0, d.xi, 1.0)
    else:
        wage = st.number_input("Hourly wage ($/hour)", 1.0, 400.0, 40.0, 1.0)
        xi = tm.VOT_WAGE_SHARE * wage
        st.caption(f"Value of time = 48% of the wage = ${xi:.2f}/hour (Nakamura and Kockelman, 2002).")
    cv = st.number_input("Vehicle operating cost ($/km)", 0.0, 2.0, d.cv, 0.01)
    omega = st.number_input("Demand sensitivity ω (per $)", 0.005, 0.5, d.omega, 0.005, format="%.3f")
    delay = st.number_input("Bridge delay in the busiest hour (min)", 0.5, 60.0, d.delay_min, 0.5)

with sb.expander("Toll system costs", expanded=False):
    Cp = st.number_input("Capital cost Cₚ ($M, once)", 0.0, 500.0, d.Cp_M, 0.5)
    Cm = st.number_input("Maintenance cost Cₘ ($M per year)", 0.0, 50.0, d.Cm_M, 0.1)
    Ca = st.number_input("Administration cost Cₐ ($M per year)", 0.0, 50.0, d.Ca_M, 0.1)
    c4 = st.number_input("Cost per toll transaction ($)", 0.0, 5.0, d.c4, 0.01)
    Delta = st.number_input("Time to set up the toll (years)", 0.0, 10.0, d.Delta, 1.0)

with sb.expander("Demand growth and shocks", expanded=False):
    eta = st.number_input("Average growth per year", -0.05, 0.10, d.eta, 0.001, format="%.3f")
    sigma = st.number_input("Volatility", 0.005, 0.5, d.sigma, 0.005, format="%.3f")
    lamJ = st.number_input("Shocks per year", 0.0, 2.0, d.lamJ, 0.01)
    U = st.number_input("Shock size (share of demand lost)", -0.9, 0.0, d.U, 0.01)

with sb.expander("Computation", expanded=False):
    n_paths = st.number_input("Simulated demand paths", 200, 20000, d.n_paths, 200)

params = tm.Params(xi=xi, cv=cv, omega=omega, delay_min=delay, tau1=tau1, L2_km=L2, T2_min=T2, L1_km=L1, T1_min=T1, Cp_M=Cp, Cm_M=Cm,
                   Ca_M=Ca, c4=c4, Delta=Delta, eta=eta, sigma=sigma, lamJ=lamJ, U=U, r=r, eps=eps, term=term,
                   finite=finite, H=int(ss.get("H", 30)), n_paths=int(n_paths))


@st.cache_data(show_spinner=False, max_entries=24)
def solve(p: tm.Params, data: pd.DataFrame):
    return tm.run(p, data)


st.title("🌉 Bridge Toll Timing")
with st.status("Running the model on the server …", expanded=False) as status:
    R = solve(params, DATA)
    status.update(label="Model solved", state="complete")

YEARS = R[1]["years"]
DEM = f"Demand (× {'August 2020' if not CUSTOM else BASE + ' data'})"

st.markdown("**Show decision-makers**")
_cb = st.columns([1, 1, 1, 3])
SHOW = [(k, n) for (k, n), col in zip(tm.AUTHORITIES, _cb)
        if col.checkbox(n, value=True, key=f"show_{k}")]
if not SHOW:
    st.info("Tick at least one decision-maker to see the lines in the charts.")
tab0, tab1, tab2, tab5, tab3, tab4 = st.tabs(["Toll over time", "When to toll", "Within-year market", "Compare runs", "Data", "Model"])

# ------------------------------------------------------------------------- tab 0: toll over time, three scenarios
with tab0:
    cols = st.columns(3)
    for col, sc in zip(cols, (1, 2, 3)):
        res = R[sc]
        fig = go.Figure()
        yrs = np.arange(YEARS)
        for key, name in SHOW:
            fig.add_scatter(x=yrs, y=np.median(res["tolls"][key], axis=0), name=name, mode="lines",
                            line=dict(color=COLOR[key], width=3, shape="hv"))
        fig.update_xaxes(title="Years")
        fig.update_yaxes(title="Toll ($)", rangemode="tozero")
        fig = styled(fig, tm.SCENARIOS[sc].replace(": ", ":<br>"), 430)
        fig.update_layout(margin=dict(l=10, r=10, t=95, b=70))
        chart(col, fig, f"path{sc}")
        if not res["ok"]:
            col.info(res["msg"])
        else:
            t = res["table"].set_index("authority")
            col.caption(f"Best toll at {BASE} demand: ${res['toll_2020']:.2f}. Median start: "
                        + ", ".join(f"{n.lower()} " + ("now" if v == 0 else (f"after year {YEARS}" if not np.isfinite(v) else f"year {v:.0f}"))
                                    for n, v in t.median_start.items()) + ".")
    st.caption(f"Median toll across {params.n_paths:,} simulated demand paths. Once tolling starts, the toll is "
               f"reset every year to the best toll for that year's demand. "
               + (f"Finite horizon of {YEARS} years." if finite else f"Infinite horizon; first {YEARS} years shown."))

# ------------------------------------------------------------------------- tab 1: timing for one scenario
with tab1:
    sc = st.radio("Scenario", [1, 2, 3], format_func=lambda s: tm.SCENARIOS[s], horizontal=True)
    res = R[sc]
    curve, fit, table = res["curve"], res["fit"], res["table"]
    c = st.columns(4)
    c[0].metric(f"Best toll, {BASE}", f"${res['toll_2020']:.2f}")
    c[1].metric(f"Annual gain, {BASE}", short(res["B_2020"]))
    first = table.set_index("authority").loc["Time-consistent", "trigger"]
    c[2].metric("Start threshold", "now" if np.isfinite(first) and first <= 1 else ("never" if not np.isfinite(first) else f"{first:.2f}×"))
    c[3].metric("Curve fit (R²)", f"{fit['r2']:.3f}")
    if not res["ok"]:
        st.info(res["msg"])
    if not finite and np.isfinite(fit["r2"]) and fit["r2"] < 0.98 and res["ok"]:
        st.warning(f"The smooth benefit curve fits the computed benefits only approximately (R² = {fit['r2']:.3f}); "
                   "the start thresholds inherit this error.")
    if sc == 3:
        st.caption("With trips held fixed, a toll only adds to what travelers pay and to the agency's costs, so it "
                   "can never lower total cost in this corridor.")

    left, right = st.columns(2)
    fig = go.Figure()
    xs = np.linspace(0.05, params.N_max, 200)
    fig.add_scatter(x=xs, y=tm.B_fit(fit["beta"], xs) / M, name="Smooth fit", mode="lines",
                    line=dict(color=COLOR["blue"], width=3))
    fig.add_scatter(x=curve.N, y=curve.B / M, name="Computed", mode="markers",
                    marker=dict(size=9, color="#000000", line=dict(color=COLOR["blue"], width=2)),
                    customdata=curve.toll, hovertemplate="demand %{x:.2f}×: $%{y:.2f}M, toll $%{customdata:.2f}<extra></extra>")
    fig.add_hline(y=0, line_color="#666666")
    fig.add_vline(x=1, line_dash="dash", line_color=COLOR["grey"], annotation_text=BASE, annotation_position="top")
    for key, name in SHOW:
        th = table.set_index("authority").loc[name, "trigger"]
        if np.isfinite(th) and th <= params.N_max:
            fig.add_vline(x=th, line_color=COLOR[key], line_width=2)
    fig.update_xaxes(title=DEM)
    fig.update_yaxes(title="$M per year")
    chart(left, styled(fig, "Annual benefit of tolling and start thresholds"), "B")
    left.caption("Vertical lines: start thresholds of the decision-makers ticked above (white: time-consistent, "
                 "orange: naïve, pink: sophisticated)" + (" in year 0." if finite else "."))

    fig = go.Figure()
    yrs = np.arange(0, YEARS + 0.5, 0.5)
    for key, name in SHOW:
        s = res["starts"][key]
        fig.add_scatter(x=yrs, y=[100 * np.mean(s <= y) for y in yrs], name=name, mode="lines",
                        line=dict(color=COLOR[key], width=3))
    fig.update_xaxes(title="Years")
    fig.update_yaxes(title="% of demand paths tolled", range=[0, 100])
    chart(right, styled(fig, "When does tolling start?"), "T")

    show = pd.DataFrame({
        "Decision-maker": table.authority,
        "Start when demand reaches": table.trigger.map(times),
        "Median start": [("now" if v == 0 else (f"year {v:.1f}" if np.isfinite(v) else f"after year {YEARS}"))
                         for v in table.median_start],
        f"Started within {YEARS} years": table.started_share.map(lambda v: f"{100 * v:.0f}%"),
        f"Value at {BASE} demand": table.value.map(money),
        "Cost of present bias": [money(v) if a != "Time-consistent" else "–" for v, a in zip(table.cost_of_bias, table.authority)],
    })
    show = show[show["Decision-maker"].isin([n for _, n in SHOW])]
    st.subheader("Results by decision-maker")
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Value: expected present value of tolling under the unbiased discount rate. Cost of present bias: value "
               "lost compared with the time-consistent authority."
               + (" Finite horizon: thresholds shown are those of year 0." if finite else ""))
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Results (CSV)", csv_bytes(table), f"results_scenario{sc}.csv", "text/csv")
    c2.download_button("⬇ Benefit curve and best tolls (CSV)", csv_bytes(curve), f"benefit_curve_scenario{sc}.csv", "text/csv")

# ------------------------------------------------------------------------- tab 2: one demand level
with tab2:
    mk = tm.Market(params, DATA)
    c1, c2, c3 = st.columns(3)
    sc2 = c1.selectbox("Scenario", [1, 2, 3], format_func=lambda s: tm.SCENARIOS[s], key="sc2")
    N_sel = c2.slider(DEM, 0.5, float(params.N_max), 1.0, 0.1)
    tau_best, _ = mk.best_toll(sc2, N_sel)
    tau_sel = c3.number_input(f"Toll on {BR} ($)", 0.0, 40.0, round(tau_best, 2), 0.25)
    a0, a1 = mk.annual(N_sel, 0.0), mk.annual(N_sel, tau_sel)
    c = st.columns(4)
    c[0].metric("Best toll here", f"${tau_best:.2f}")
    c[1].metric("Profit", short(a1["profit"]))
    c[2].metric("Welfare gain", short(a1["sw"] - a0["sw"]))
    c[3].metric("Change in total cost", short(a1["tc"] - a0["tc"]))

    grid = np.linspace(0.0, max(10.0, 1.5 * tau_best), 61)
    rows = []
    for t in grid:
        a = mk.annual(N_sel, t)
        rows.append(dict(toll=t, op_profit=a["profit"] / M, welfare_gain=(a["sw"] - a0["sw"]) / M,
                         total_cost_saving=(a0["tc"] - a["tc"]) / M))
    sweep = pd.DataFrame(rows)
    left, right = st.columns(2)
    fa = go.Figure()
    fa.add_scatter(x=sweep.toll, y=sweep.op_profit, name="Scenario 1: profit", line=dict(color=COLOR["naive"], width=3))
    fa.add_scatter(x=sweep.toll, y=sweep.welfare_gain, name="Scenario 2: social welfare gain", line=dict(color=COLOR["blue"], width=3))
    fa.add_scatter(x=sweep.toll, y=sweep.total_cost_saving, name="Scenario 3: total cost saving", line=dict(color=COLOR["sophisticated"], width=3))
    fa.add_vline(x=tau_sel, line_dash="dot", line_color="#888888")
    fa.add_hline(y=0, line_color="#555555")
    fa.update_xaxes(title="Toll ($)"); fa.update_yaxes(title="$M per year vs no toll")
    chart(left, styled(fa, f"Each scenario's objective against the toll (demand {N_sel:.1f}×)"), "sweep")

    ht = mk.hourly_table(N_sel, tau_sel)
    wd = ht[ht.day_type == "weekday"]
    fb = go.Figure()
    fb.add_bar(x=wd.hour, y=wd.bridge_with_toll, name=f"{BR}, with toll", marker_color=COLOR["blue"])
    fb.add_bar(x=wd.hour, y=wd.diverted_to_garcon, name=f"Moved to {ALT}", marker_color=COLOR["naive"])
    fb.add_scatter(x=wd.hour, y=wd.bridge_no_toll, name=f"{BR}, no toll", mode="lines",
                   line=dict(color="#FFFFFF", dash="dot", width=2))
    fb.update_layout(barmode="stack"); fb.update_xaxes(title="Hour (weekday)"); fb.update_yaxes(title="Vehicles per hour")
    chart(right, styled(fb, "Weekday traffic by hour"), "hourly")
    st.download_button("⬇ Hourly traffic at this demand and toll (CSV)", csv_bytes(ht),
                       f"hourly_{N_sel:.1f}x_toll{tau_sel:.2f}.csv", "text/csv")

# ------------------------------------------------------------------------- tab 5: compare runs
with tab5:
    st.write("Save the results of the current inputs, change any input in the sidebar, and save again. "
             "Saved runs are listed side by side below.")
    c1, c2 = st.columns([3, 1])
    run_name = c1.text_input("Name of this run", f"Run {len(ss.get('runs', [])) + 1}")
    if c2.button("Save this run", width="stretch"):
        rows = []
        for sc_ in (1, 2, 3):
            t_ = R[sc_]["table"].set_index("authority")
            row = {"Run": run_name, "Scenario": tm.SCENARIOS[sc_].split(": ")[1], "Bridge": BR,
                   "Horizon": f"{params.H} yr" if finite else "Infinite", "Interest rate": f"{100 * r:.1f}%",
                   "Term (yr)": term, "ε": eps, "Value of time ($/h)": round(xi, 2), "Cₚ ($M)": Cp,
                   "Cₘ ($M/yr)": Cm, "Cₐ ($M/yr)": Ca, "Growth": eta, "Volatility": sigma,
                   f"Best toll at base demand": f"${R[sc_]['toll_2020']:.2f}"}
            for _, n in tm.AUTHORITIES:
                v = t_.loc[n, "median_start"] if n in t_.index else np.nan
                row[f"Median start, {n.lower()}"] = ("now" if v == 0 else (f"year {v:.1f}" if np.isfinite(v) else "not within horizon"))
                row[f"Value, {n.lower()}"] = money(t_.loc[n, "value"]) if n in t_.index else "–"
            rows.append(row)
        ss.setdefault("runs", []).extend(rows)
    runs = pd.DataFrame(ss.get("runs", []))
    if runs.empty:
        st.info("No saved runs yet.")
    else:
        pick = st.multiselect("Scenarios", list(runs.Scenario.unique()), default=list(runs.Scenario.unique()))
        st.dataframe(runs[runs.Scenario.isin(pick)], hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("⬇ Saved runs (CSV)", csv_bytes(runs), "saved_runs.csv", "text/csv")
        if c2.button("Clear saved runs"):
            ss.runs = []
            st.rerun()
    st.markdown("""
**Inputs worth comparing**
- **Interest rate** (2–11%) and **planning horizon** (infinite or finite, and its length): how strongly the future counts.
- **Administration term** and **present bias ε**: how far naïve and sophisticated decision-makers drift from the time-consistent one.
- **Value of time**: what travelers lose to delay and detours, so how much a toll can gain.
- **Cₚ, Cₘ, Cₐ** and **cost per transaction**: what tolling costs; higher costs push the start later.
- **Demand growth, volatility and shocks**: how soon demand reaches the start threshold.
- **Demand sensitivity ω** and **bridge delay in the busiest hour**: how travelers respond to a toll and how congested the bridge is.
- **Bridge and route data**: another bridge's hourly traffic, trip lengths and times, and the toll on the alternative route.
""")

# ------------------------------------------------------------------------- tab 3: data
with tab3:
  if CUSTOM:
    st.write(f"Hourly traffic entered for {BR} and {ALT} ({BASE}). Weekdays count 261 days and weekend days 104 "
             "days in a year.")
    fig = go.Figure()
    for dt, dash in (("weekday", "solid"), ("weekend", "dash")):
        s_ = DATA[DATA.day_type == dt]
        fig.add_scatter(x=s_.hour, y=s_.pensacola_bay_veh, name=f"{BR}, {dt}", mode="lines",
                        line=dict(color=COLOR["blue"], width=3, dash=dash))
        fig.add_scatter(x=s_.hour, y=s_.garcon_point_veh, name=f"{ALT}, {dt}", mode="lines",
                        line=dict(color=COLOR["naive"], width=3, dash=dash))
    fig.update_xaxes(title="Hour"); fig.update_yaxes(title="Vehicles per hour")
    chart(st, styled(fig, "Traffic by hour and route"), "data_c")
    st.dataframe(pd.DataFrame([(BR, L2, T2), (ALT, L1, T1)], columns=["Route", "Length (km)", "Time (min)"]),
                 hide_index=True)
  else:
        st.write("INRIX connected-vehicle trips crossing the Pensacola Bay or Garcon Point Bridge, 3–16 August 2020 "
                 "(10 weekdays, 4 weekend days), prepared by the project team. Only trips between the west side "
                 "(Escambia) and the east side (Gulf Breeze and the Santa Rosa peninsula) are used.")
        fig = go.Figure()
        for dt, dash in (("weekday", "solid"), ("weekend", "dash")):
            s = DATA[DATA.day_type == dt]
            fig.add_scatter(x=s.hour, y=s.pensacola_bay_veh, name=f"Pensacola Bay Bridge, {dt}", mode="lines",
                            line=dict(color=COLOR["blue"], width=3, dash=dash))
            fig.add_scatter(x=s.hour, y=s.garcon_point_veh, name=f"Garcon Point, {dt}", mode="lines",
                            line=dict(color=COLOR["naive"], width=3, dash=dash))
        fig.update_xaxes(title="Trip start hour (local time)"); fig.update_yaxes(title="Expanded trips per hour")
        chart(st, styled(fig, "Demand by hour and route (expanded)"), "data")
        c1, c2 = st.columns(2)
        c1.markdown("**Sample**")
        c1.dataframe(pd.DataFrame([
            ("Trips in file", "10,945"),
            ("Pensacola Bay only / Garcon only / both", "8,918 / 1,997 / 30"),
            ("West–east trips (one bridge)", "8,687"),
            ("of which Garcon Point / Pensacola Bay", "809 (9.3%) / 7,878"),
            ("Expanded weekday: Garcon / Pensacola Bay", "2,171 / 57,004 per day"),
            ("Expanded weekend: Garcon / Pensacola Bay", "1,713 / 30,053 per day"),
        ], columns=["Item", "Value"]), hide_index=True, width="stretch")
        c2.markdown("**Median route length and time**")
        c2.dataframe(pd.DataFrame([("Garcon Point", 809, 63.04, 57.35), ("Pensacola Bay", 7878, 27.22, 34.04)],
                                  columns=["Route", "Trips", "Distance (km)", "Duration (min)"]), hide_index=True, width="stretch")
        c2.markdown("**Expansion factors**")
        c2.dataframe(pd.DataFrame([
            ("Pensacola Bay", "all days", "56,000 (FDOT 2020 AADT, site 580261)", 87.62),
            ("Garcon Point", "weekday", "5,460 (digitized profile, 17–23 Aug 2020)", 30.49),
            ("Garcon Point", "weekend", "4,170 (digitized profile, 17–23 Aug 2020)", 70.68),
        ], columns=["Bridge", "Days", "Reference volume (veh/day)", "Factor"]), hide_index=True, width="stretch")
        st.markdown("""
    **Known limitations of the data**
    - Expanded weekday demand on the Pensacola Bay Bridge (57,004) exceeds the bridge's 2020 AADT (56,000), because one all-days factor is used. The two bridges are expanded differently, so the 9.3% Garcon share is a sample share; the expanded share is about 3.7%.
    - August 2020 falls in the COVID-19 period and in beach season, a month before Hurricane Sally closed the Pensacola Bay Bridge (Sept 2020 – May 2021).
    - INRIX gives the trip start hour, not the hour the bridge is crossed, and whole-trip times rather than bridge-segment speeds.
    - Growth, volatility and shocks need the multi-year FDOT counts; the demand sensitivity needs toll variation (e.g. the Garcon toll suspension in 2020–21 or the September 2025 toll change).

    **Sources**
    - FDOT, Pensacola Bay Bridge updates and FAQ: <https://fdot.gov/info/PensacolaBay>
    - FDOT Traffic Information (Florida Traffic Online): <https://www.fdot.gov/statistics/trafficdata>
    - FDOT Enterprise Toll Operations, FY 2021 Toll Operations Annual Report, Department-operated facilities: <https://floridasturnpike.com/wp-content/uploads/2022/01/04_Department-operated-Facilities.pdf>
    - FDOT toll rates, effective September 28, 2025: <https://floridasturnpike.com/wp-content/uploads/2025/09/Panhandle-9-2025.pdf>
    """)

# ------------------------------------------------------------------------- tab 4: model
with tab4:
    st.markdown(r"""
### 1. Cost of a trip

$$\Lambda_p = \xi\,[T^0_p + \ell^B_p\,t_{m,p}\,V_p] + C_v\,\ell_p + \tau_p$$

A trip on route $p$ (1 = Garcon Point, 2 = Pensacola Bay Bridge) costs its travel time, valued at $\xi$ dollars per hour,
plus vehicle operating cost per km, plus the toll. Travel time has a free-flow part $T^0_p$ and a delay on the bridge that
grows in a straight line with the hourly traffic $V_p$.

*Reference:* Li and Guo (2017).

### 2. How many trips are made

$$q = \bar q\,e^{-\omega\mu}, \qquad \bar q(N) = N\,\bar q^{\,0}$$

Trips fall smoothly as the cost $\mu$ of the cheapest route rises; $\omega$ sets how fast. $\bar q^{\,0}$ is the hourly demand
of August 2020, recovered from the INRIX flows, and $N$ scales it up or down as demand grows.

*References:* Li and Guo (2017); Guo et al. (2018).

### 3. Route choice
Every route that is used costs the same, $\mu$; an unused route costs at least $\mu$. A toll on the bridge moves travelers to
Garcon Point only when the bridge becomes as costly as the Garcon route.

*Reference:* Wardrop (1952).

### 4. The three scenarios (each chooses its own toll every year)
**Scenario 1, profit maximization** (one toll operator collects the tolls on both bridges):

$$\Pi = \sum \tau_1 V_1 + \sum \tau\,V_2 \;-\; \big(C_A + C_M + c_4 \sum V_2\big) \;-\; c_{4,1} \sum V_1$$

Toll revenue on both bridges minus administration cost $C_A$, maintenance cost $C_M$ and the cost of each toll transaction. Travelers who switch to the tolled bridge still pay the operator.

*References:* Li and Guo (2017); Guo et al. (2018), producer surplus.

**Scenario 2, social welfare maximization:**

$$SW = \frac{\sum q}{\omega} + \Pi$$

Travelers' consumer surplus plus the operator's profit. With this demand curve, consumer surplus equals the number of trips divided by $\omega$.

*References:* Li and Guo (2017); Guo et al. (2018).

**Scenario 3, total cost minimization** (the Mayor of Pensacola's view):

$$TC = \sum f_p\,\Lambda_p \;+\; \big(C_A + C_M + c_4 \sum V_2\big)$$

What travelers spend (time, operating cost and tolls) plus the cost of running the toll, with the number of trips held fixed.
Total cost can only be minimized with fixed demand; with elastic demand it would push trips toward zero. Because a toll only
adds to what travelers pay here, it can never lower total cost in this corridor.

*References:* Guo et al. (2018); Guo et al. (2023).

The capital cost $C_P$ is paid once, when tolling starts. Whatever the scenario, the toll is reset every year to the best
toll for that year's demand.

### 5. Annual benefit of tolling

$$B(N) = \max_\tau G(\tau;N) - G(0;N) \approx \beta_0 + \beta_1\sqrt N + \beta_2 N$$

$G$ is the scenario's objective (profit, welfare, or minus total cost). $B$ is how much better a year is with the best toll
than without one. A smooth curve is fitted to the computed values, with $\beta_0$ fixed at $-(C_A + C_M)$.

*References:* Li and Guo (2017); Guo et al. (2023).

### 6. How demand moves over time

$$\frac{dN_t}{N_t} = \eta\,dt + \sigma\,dw_t + d\Big(\sum U_i\Big)$$

Demand grows on average at rate $\eta$, moves randomly with volatility $\sigma$, and drops suddenly by $U$ when a shock
occurs (on average $\lambda_J$ shocks a year), such as the 2020–21 bridge closure.

*Reference:* Guo et al. (2023).

### 7. Value of starting the toll (infinite horizon)

$$F(N) = \mathrm{E}\Big[\int_\Delta^\infty B(N_s)\,e^{-\rho s}\,ds\Big] - C_P = l_0 + l_1\sqrt N + l_2 N$$

The expected discounted benefit from the time the toll is set up ($\Delta$ years later) onward, minus the capital cost.
$\rho = \ln(1+r)$ is the interest rate in continuous form.

*Reference:* Guo et al. (2023).

### 8. Present-biased authorities
An administration values benefits fully while it is in office and multiplies those that come after its term by $\varepsilon \le 1$.
- **Time-consistent** ($\varepsilon = 1$): no bias.
- **Naïve:** believes later administrations will follow its plan.
- **Sophisticated:** expects later administrations to follow their own preferences.


*References:* Guo et al. (2018), building on Laibson (1997) and Harris and Laibson (2013).

### 9. When to start (infinite horizon)

$$\sqrt{N^*} = \frac{l_1(1-2b_1) + \sqrt{l_1^2(2b_1-1)^2 - 16\,l_0 l_2\, b_1(b_1-1)}}{4\,l_2(b_1-1)}$$

Tolling starts the first time demand reaches the threshold $N^*$. Below it, waiting is worth more than starting.
$b_1$ solves $\tfrac12\sigma^2 b(b-1) + \eta b + \lambda_J \mathrm{E}[(1+U)^b] - (\lambda_J + \rho) = 0$.
- **Sophisticated authority:** uses the same formula with $b_1$ replaced by $(1-\varepsilon)b_2 + \varepsilon b_1$, where $b_2$
  solves the same equation with $\rho + 1/\text{term}$.
- **Naïve authority:** its threshold solves a single equation between 0 and $N^*$.


*References:* Guo et al. (2023) for $N^*$; Guo et al. (2018) for the naïve and sophisticated thresholds.

### 10. When to start (finite horizon)
Decisions are made once a year up to the horizon. Benefits are discounted by $1/(1+r)$ per year, and administrations last
exactly one term. Starting in year $t$ is worth the discounted benefits from year $t+\Delta$ to the horizon, minus $C_P$.
Working backward from the last year, each year compares starting now with waiting:
- **Time-consistent:** uses unbiased weights.
- **Naïve:** each administration plans with its own weights.
- **Sophisticated:** each administration anticipates what the next ones will do.


*References:* Li and Guo (2017) for yearly discounting; Laibson (1997) for the yearly present-bias weights; Dixit and
Pindyck (1994) for backward induction.

### Simplifications in this dashboard
- All west–east trips are treated as one origin–destination pair, and the trips observed on Garcon Point are held fixed.
- One toll applies to all hours of the day.
- All inputs except the INRIX data are illustrative.

### References
- Dixit, A., Pindyck, R., 1994. *Investment Under Uncertainty.* Princeton University Press.
- Guo, Q.-W., Chen, S., Schonfeld, P., Li, Z., 2018. How time-inconsistent preferences affect investment timing for rail transit. *Transportation Research Part B* 118, 172–192.
- Guo, Q., Chen, S., Sun, Y., Schonfeld, P., 2023. Investment timing and length choice for a rail transit line under demand uncertainty. *Transportation Research Part B* 175, 102800.
- Harris, C., Laibson, D., 2013. Instantaneous gratification. *Quarterly Journal of Economics* 128, 205–248.
- Laibson, D., 1997. Golden eggs and hyperbolic discounting. *Quarterly Journal of Economics* 112(2), 443–478.
- Li, Z.-C., Guo, Q.-W., 2017. Optimal time for implementing cordon toll pricing scheme in a monocentric city. *Papers in Regional Science* 96(1), 163–190.
- Nakamura, K., Kockelman, K.M., 2002. Congestion pricing and roadspace rationing: an application to the San Francisco Bay Bridge corridor. *Transportation Research Part A* 36(5), 403–417.
- Wardrop, J.G., 1952. Some theoretical aspects of road traffic research. *Proceedings of the Institution of Civil Engineers, Part II* 1(3), 325–378.
""")
