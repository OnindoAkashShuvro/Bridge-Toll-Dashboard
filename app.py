"""Streamlit dashboard for the bridge toll timing model.  Run:  streamlit run app.py"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import toll_model as tm

st.set_page_config(page_title="Bridge Toll Timing", page_icon="🌉", layout="wide")

# ------------------------------------------------------------------------- black / white styling
st.markdown("""
<style>
html { font-size: 19px; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, label, [data-testid="stWidgetLabel"] p { font-size: 1.05rem !important; }
[data-testid="stCaptionContainer"] { font-size: 0.95rem !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p, [data-testid="stMetricValue"] div { font-size: 2.1rem !important; }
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
            font=dict(color="#FFFFFF", size=16), title_font=dict(size=20),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=15), orientation="h", yanchor="top", y=-0.25, x=0),
            margin=dict(l=10, r=10, t=60, b=70))
C = dict(tc="#FFFFFF", naive="#FFB347", soph="#FF6B8B", myopic="#9AA5AD", blue="#4FA3FF", green="#7CE38B", purple="#C49BFF")
RULE_COLOR = {"time_consistent": C["tc"], "naive": C["naive"], "sophisticated": C["soph"], "myopic": C["myopic"]}
M = 1e6


def styled(fig, title=None, h=430):
    fig.update_layout(**PLOT, height=h, title=title)
    fig.update_xaxes(gridcolor="#222222", zerolinecolor="#444444", tickfont=dict(size=15), title_font=dict(size=17))
    fig.update_yaxes(gridcolor="#222222", zerolinecolor="#444444", tickfont=dict(size=15), title_font=dict(size=17))
    return fig


# chart view controls: zoom/pan is off by default so touching a chart cannot move it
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
    return "none" if v is None or not np.isfinite(v) else f"{v:.2f}×"


# ------------------------------------------------------------------------- data
DATA = tm.load_data()
if DATA is None:
    st.error("Hourly demand data not found: data/market_hourly.csv is missing from the app folder.")
    st.stop()

# ------------------------------------------------------------------------- sidebar: inputs
d = tm.Params()
sb = st.sidebar
sb.title("Inputs")
sb.caption("Illustrative values, not calibrated. Defaults for ρ, ε and λ are the example values of Guo et al. (2018).")

sb.toggle("Allow zoom and pan on charts", value=False, key="allow_zoom",
          help="Off: charts stay fixed when touched. On: drag to zoom; double-click a chart to go back.")
if sb.button("↺ Reset all charts to original view"):
    st.session_state.chart_reset += 1

with sb.expander("Travel market (Eqs. 1–9)", expanded=True):
    xi = st.number_input("Value of time ξ ($/hour)", 1.0, 200.0, d.xi, 1.0)
    cv = st.number_input("Vehicle operating cost Cᵥ ($/km)", 0.0, 2.0, d.cv, 0.01)
    omega = st.number_input("Demand sensitivity ω (per $)", 0.005, 0.5, d.omega, 0.005, format="%.3f",
                            help="Exponential demand, Li and Guo (2017), Eq. 8.")
    delay = st.number_input("Bridge delay in the busiest hour (min)", 0.5, 60.0, d.delay_min, 0.5,
                            help="Sets the slope of the linear delay (Eq. 2) at the busiest observed hour of the bridge.")
    g_label = st.selectbox("Existing Garcon Point toll τ₁", list(tm.GARCON_TOLLS))
    objective = st.selectbox("Authority objective", ["welfare", "revenue"],
                             format_func=lambda o: {"welfare": "Social welfare (Eq. 9)",
                                                    "revenue": "Net toll revenue (Remark, Section 3.6)"}[o])
with sb.expander("Toll costs (Eqs. 8, 17)", expanded=False):
    K_M = st.number_input("One-time capital cost K ($M)", 0.0, 500.0, d.K_M, 0.5)
    fixed_M = st.number_input("Fixed + O&M cost c₀ + c₃ ($M/year)", 0.0, 50.0, d.fixed_M, 0.1)
    c4 = st.number_input("Collection cost per transaction c₄ ($)", 0.0, 5.0, d.c4, 0.01)
    Delta = st.number_input("Implementation lag Δ (years)", 0.0, 10.0, d.Delta, 0.5)
with sb.expander("Demand process (Eq. 14)", expanded=False):
    eta = st.number_input("Drift η", -0.05, 0.10, d.eta, 0.001, format="%.3f")
    sigma = st.number_input("Volatility σ", 0.005, 0.5, d.sigma, 0.005, format="%.3f")
    lamJ = st.number_input("Jump intensity λJ (per year)", 0.0, 2.0, d.lamJ, 0.01)
    U = st.number_input("Jump size U (downward)", -0.9, 0.0, d.U, 0.01,
                        help="Only downward jumps, so the threshold formulas are exact (no overshoot).")
with sb.expander("Authority time preferences (Eq. 20)", expanded=False):
    rho = st.number_input("Discount rate ρ", 0.01, 0.3, d.rho, 0.005, format="%.3f")
    eps = st.number_input("Present bias ε (1 = none)", 0.0, 1.0, d.eps, 0.05)
    lam = st.number_input("Arrival rate of new decision-makers λ (per year)", 0.01, 2.0, d.lam, 0.05,
                          help="Mean tenure is 1/λ years; λ = 0.25 is about a four-year term.")
with sb.expander("Computation", expanded=False):
    n_paths = st.number_input("Simulated demand paths", 200, 20000, d.n_paths, 200)
    N_max = st.number_input("Largest demand level for B(N) (× 2020)", 2.0, 10.0, d.N_max, 0.5)

params = tm.Params(xi=xi, cv=cv, omega=omega, delay_min=delay, tau1=tm.GARCON_TOLLS[g_label], c4=c4,
                   fixed_M=fixed_M, objective=objective, K_M=K_M, Delta=Delta, eta=eta, sigma=sigma,
                   lamJ=lamJ, U=U, rho=rho, eps=eps, lam=lam, n_paths=int(n_paths), N_max=N_max)


@st.cache_data(show_spinner=False, max_entries=32)
def solve(p: tm.Params, data: pd.DataFrame):
    r = tm.run(p, data)
    T = dict(r["timing"])
    for k in ("F", "value_fn"):                                          # functions cannot be cached
        T.pop(k, None)
    r["timing"] = T
    return r


st.title("🌉 Bridge Toll Timing")

with st.status("Running the model on the server …", expanded=False) as status:
    status.write("Hourly equilibria (exact, Lambert W) and toll optimization (SciPy bounded search) "
                 f"at {params.n_grid} demand levels")
    status.write("Triggers by Brent's method (SciPy) and simulation of "
                 f"{params.n_paths:,} demand paths")
    R = solve(params, DATA)
    status.update(label="Model solved", state="complete")
T, fit, curve = R["timing"], R["fit"], R["curve"]

tab1, tab2, tab3, tab4 = st.tabs(["When to toll", "Within-year market", "Data", "Model"])

# ------------------------------------------------------------------------- tab 1: timing results
with tab1:
    st.caption("Pensacola Bay Bridge, with the tolled Garcon Point Bridge as the alternative route. Demand N is "
               "measured as a multiple of August 2020 demand. All results depend on illustrative inputs.")
    c = st.columns(4)
    c[0].metric("Best toll, 2020 (Eq. 10)", f"${R['toll_2020']:.2f}")
    c[1].metric("Gain B, 2020 (Eq. 11)", money(R["B_2020"]) + "/yr")
    c[2].metric("Trigger N* (Eq. 26)", times(T.get("Nstar")) if T["ok"] else "none")
    c[3].metric("Eq. 13 fit, R²", f"{fit['r2']:.3f}")

    if not T["ok"]:
        st.error(T["msg"])
    if fit["r2"] < 0.98:
        st.warning(f"Eq. 13 fits the computed benefits only approximately (R² = {fit['r2']:.3f}, largest error "
                   f"{100 * fit['max_err']:.0f}% of the largest |B|). The triggers inherit this error.")
    if T["ok"] and not (T["NS"] < T["NN"] < T["Nstar"]):
        st.warning("The ordering N^S < N^N < N*, proved by Guo et al. (2018) for their case, does not hold here.")
    if params.objective == "revenue":
        st.info("Net-revenue objective: with exponential demand the revenue-maximizing toll is close to 1/ω, so "
                "tolls are high and tolling is profitable at almost any demand level.")

    left, right = st.columns(2)
    fig = go.Figure()
    xmax = max(params.N_max, 1.15 * T["Nstar"]) if T["ok"] and np.isfinite(T.get("Nstar", np.nan)) else params.N_max
    xs = np.linspace(0.01, xmax, 200)
    fig.add_scatter(x=xs, y=tm.B_fit(fit["beta"], xs) / M, name="Fitted B(N) (Eq. 13)", mode="lines",
                    line=dict(color=C["blue"], width=3))
    fig.add_scatter(x=curve.N, y=curve.B / M, name="Computed (Algorithms 2–3)", mode="markers",
                    marker=dict(size=9, color="#000000", line=dict(color=C["blue"], width=2)),
                    customdata=curve.toll, hovertemplate="N=%{x:.2f}: B=$%{y:.2f}M, toll $%{customdata:.2f}<extra></extra>")
    fig.add_hline(y=0, line_color="#666666")
    fig.add_vline(x=1, line_dash="dash", line_color=C["myopic"], annotation_text="2020", annotation_position="top")
    if T["ok"]:
        for key, val in (("time_consistent", T["Nstar"]), ("naive", T["NN"]), ("sophisticated", T["NS"])):
            if np.isfinite(val):
                fig.add_vline(x=val, line_color=RULE_COLOR[key], line_width=2)
    fig.update_xaxes(title="Demand N (× August 2020)")
    fig.update_yaxes(title="$M per year")
    chart(left, styled(fig, "Annual benefit of tolling, with triggers"), "B")
    left.caption("Vertical lines: N* time-consistent (white), N^N naïve (orange), N^S sophisticated (pink).")

    fig = go.Figure()
    if R["starts"] is not None:
        yrs = np.arange(0, params.horizon + 0.5, 0.5)
        for key, name, _ in tm.RULES:
            s = R["starts"][key].to_numpy()
            fig.add_scatter(x=yrs, y=[100 * np.mean(s <= y) for y in yrs], name=name, mode="lines",
                            line=dict(color=RULE_COLOR[key], width=3, dash="dash" if key == "myopic" else "solid"))
    fig.update_xaxes(title="Years after 2020")
    fig.update_yaxes(title="% of demand paths tolled", range=[0, 100])
    chart(right, styled(fig, "When does tolling start?"), "T")

    if R["table"] is not None:
        t = R["table"].copy()
        show = pd.DataFrame({
            "Rule": t.rule, "Equation used": t.equation, "Trigger (× 2020)": t.trigger.map(times),
            "Median start (years)": [("now" if tr <= 1 else (f"{v:.1f}" if np.isfinite(v) else f"> {params.horizon}"))
                                     if np.isfinite(tr) else "–" for v, tr in zip(t.median_start, t.trigger)],
            "Started by year 20": t.started_by_20.map(lambda v: "–" if not np.isfinite(v) else f"{100 * v:.0f}%"),
            "Value at 2020 demand": t.value.map(money),
            "Cost of present bias (Eq. 35)": [money(v) if r != "Time-consistent" else "–" for v, r in zip(t.cost_of_bias, t.rule)],
        })
        st.subheader("Results by decision rule")
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(f"Value: expected present value of the policy under the time-consistent discount rate. Deterministic "
                   f"benchmark (Eq. 34, no volatility or jumps): start in year "
                   f"{R['det_start']:.1f}." if np.isfinite(R["det_start"]) else "Deterministic benchmark: never within 80 years.")
        c1, c2 = st.columns(2)
        c1.download_button("⬇ Results by rule (CSV)", csv_bytes(t), "toll_timing_results.csv", "text/csv")
        c2.download_button("⬇ Benefit curve B(N) and best tolls (CSV)", csv_bytes(curve), "benefit_curve.csv", "text/csv")

# ------------------------------------------------------------------------- tab 2: one demand level
with tab2:
    st.write("The travel market at one demand level: hourly equilibria (Eqs. 1–4) and the toll that maximizes the "
             "objective over the year (Eq. 10).")
    mk = tm.Market(params, DATA)
    c1, c2 = st.columns(2)
    N_sel = c1.slider("Demand N (× August 2020)", 0.5, float(params.N_max), 1.0, 0.1)
    tau_best, B_best = mk.best_toll(N_sel)
    tau_sel = c2.number_input("Toll on the Pensacola Bay Bridge ($)", 0.0, 40.0, round(tau_best, 2), 0.25)
    a0, a1 = mk.annual(N_sel, 0.0), mk.annual(N_sel, tau_sel)
    c = st.columns(4)
    c[0].metric("Best toll here", f"${tau_best:.2f}")
    c[1].metric("Crossings per year", f"{a1['crossings'] / M:,.2f}M", f"{(a1['crossings'] - a0['crossings']) / M:+,.2f}M vs no toll")
    c[2].metric("Net toll revenue", money(a1["net_rev"]) + "/yr")
    c[3].metric("Welfare gain", money(a1["sw"] - a0["sw"]) + "/yr")

    grid = np.linspace(0.0, max(10.0, 2 * tau_best), 61)
    sw0 = a0["sw"]
    sweep = pd.DataFrame([dict(toll=t, welfare_gain=(mk.annual(N_sel, t)["sw"] - sw0) / M,
                               net_revenue=mk.annual(N_sel, t)["net_rev"] / M) for t in grid])
    left, right = st.columns(2)
    fa = go.Figure()
    fa.add_scatter(x=sweep.toll, y=sweep.welfare_gain, name="Welfare gain (Eq. 9)", line=dict(color=C["blue"], width=3))
    fa.add_scatter(x=sweep.toll, y=sweep.net_revenue, name="Net toll revenue", line=dict(color=C["naive"], width=3, dash="dash"))
    fa.add_vline(x=tau_sel, line_dash="dot", line_color="#888888")
    fa.add_hline(y=0, line_color="#555555")
    fa.update_xaxes(title="Toll ($)"); fa.update_yaxes(title="$M per year vs no toll")
    chart(left, styled(fa, f"Objective against toll at N = {N_sel:.1f}"), "sweep")

    ht = mk.hourly_table(N_sel, tau_sel)
    wd = ht[ht.day_type == "weekday"]
    fb = go.Figure()
    fb.add_bar(x=wd.hour, y=wd.bridge_with_toll, name="Bridge, with toll", marker_color=C["blue"])
    fb.add_bar(x=wd.hour, y=wd.diverted_to_garcon, name="Diverted to Garcon Point", marker_color=C["naive"])
    fb.add_scatter(x=wd.hour, y=wd.bridge_no_toll, name="Bridge, no toll", mode="lines",
                   line=dict(color="#FFFFFF", dash="dot", width=2))
    fb.update_layout(barmode="stack"); fb.update_xaxes(title="Hour (weekday)"); fb.update_yaxes(title="Vehicles per hour")
    chart(right, styled(fb, "Weekday hourly equilibrium"), "hourly")
    st.download_button("⬇ Hourly equilibrium at this demand and toll (CSV)", csv_bytes(ht),
                       f"hourly_N{N_sel:.1f}_toll{tau_sel:.2f}.csv", "text/csv")

# ------------------------------------------------------------------------- tab 3: data
with tab3:
    st.write("INRIX connected-vehicle trips crossing the Pensacola Bay or Garcon Point Bridge, 3–16 August 2020 "
             "(10 weekdays, 4 weekend days), prepared by the project team. Only trips between the west side "
             "(Escambia) and the east side (Gulf Breeze and the Santa Rosa peninsula) form the model's market.")
    fig = go.Figure()
    for dt, dash in (("weekday", "solid"), ("weekend", "dash")):
        s = DATA[DATA.day_type == dt]
        fig.add_scatter(x=s.hour, y=s.pensacola_bay_veh, name=f"Pensacola Bay Bridge, {dt}", mode="lines",
                        line=dict(color=C["blue"], width=3, dash=dash))
        fig.add_scatter(x=s.hour, y=s.garcon_point_veh, name=f"Garcon Point, {dt}", mode="lines",
                        line=dict(color=C["naive"], width=3, dash=dash))
    fig.update_xaxes(title="Trip start hour (local time)"); fig.update_yaxes(title="Expanded trips per hour")
    chart(st, styled(fig, "Market demand by hour and route (expanded)"), "data")

    c1, c2 = st.columns(2)
    c1.markdown("**Sample (Algorithm 1)**")
    c1.dataframe(pd.DataFrame([
        ("Trips in file", "10,945"),
        ("Pensacola Bay only / Garcon only / both", "8,918 / 1,997 / 30"),
        ("West–east market trips (single bridge)", "8,687"),
        ("of which Garcon Point / Pensacola Bay", "809 (9.3%) / 7,878"),
        ("Expanded weekday market: Garcon / Pensacola Bay", "2,171 / 57,004 per day"),
        ("Expanded weekend market: Garcon / Pensacola Bay", "1,713 / 30,053 per day"),
    ], columns=["Item", "Value"]), hide_index=True, width="stretch")
    c2.markdown("**Median route attributes (market trips)**")
    c2.dataframe(pd.DataFrame([
        ("Garcon Point (Route 1)", 809, 63.04, 57.35),
        ("Pensacola Bay (Route 2)", 7878, 27.22, 34.04),
    ], columns=["Route", "Trips", "Distance (km)", "Duration (min)"]), hide_index=True, width="stretch")
    c2.markdown("**Expansion factors (project data set)**")
    c2.dataframe(pd.DataFrame([
        ("Pensacola Bay", "all days", "56,000 (FDOT 2020 AADT, site 580261)", 87.62),
        ("Garcon Point", "weekday", "5,460 (digitized profile, 17–23 Aug 2020)", 30.49),
        ("Garcon Point", "weekend", "4,170 (digitized profile, 17–23 Aug 2020)", 70.68),
    ], columns=["Bridge", "Days", "Reference volume (veh/day)", "Factor"]), hide_index=True, width="stretch")
    st.markdown("""
**Known limitations of the data**
- Expanded weekday market demand on the Pensacola Bay Bridge (57,004) exceeds the bridge's 2020 AADT (56,000), because a single all-days factor is applied. The two bridges are expanded with different factors, so the 9.3% Garcon share is a sample share; the expanded share is about 3.7%.
- August 2020 falls in the COVID-19 period and in beach season, a month before Hurricane Sally closed the Pensacola Bay Bridge (Sept 2020 – May 2021).
- INRIX gives the trip start hour, not the hour the bridge is crossed, and whole-trip times rather than bridge-segment speeds.
- Demand growth, volatility and jumps need the multi-year FDOT counts, and the demand sensitivity ω needs toll variation (e.g. the Garcon toll suspension in 2020–21 or the September 2025 toll change).

**Sources**
- FDOT, Pensacola Bay Bridge updates and FAQ: <https://fdot.gov/info/PensacolaBay>
- FDOT Traffic Information (Florida Traffic Online): <https://www.fdot.gov/statistics/trafficdata>
- Florida's Turnpike Enterprise, FY2020 Traffic Engineers' Annual Report, Appendix A: <https://floridasturnpike.com/wp-content/uploads/2021/02/05_Appendix-A.pdf>
- Florida's Turnpike Enterprise, Panhandle toll rates (Sept 2025): <https://floridasturnpike.com/wp-content/uploads/2025/09/Panhandle-9-2025.pdf>
""")

# ------------------------------------------------------------------------- tab 4: model
with tab4:
    st.markdown(r"""
Equation numbers follow the manuscript; the source paper and equation are given for each.

**Travel market in each hour $h$ and day type $d$**
- Generalized cost (Eq. 1; Li and Guo 2017, Eq. 1): $\Lambda_p = \xi\,[T^0_p + T_p(V_p)] + C_v\,\ell_p + \tau_p$
- Bridge delay (Eq. 2; Li and Guo 2017, Eq. 3): $T_p(V_p) = \ell^B_p\, t_{m,p}\, V_p$
- Demand (Eq. 3; Li and Guo 2017, Eq. 8; Guo et al. 2018, assumption 2): $q = \bar q(N)\,e^{-\omega\mu}$, $\ \bar q(N) = (N/N_0)\,\bar q^{\,0}$
- User equilibrium (Eq. 4; Wardrop 1952, not in the three papers): a used route costs $\mu$, an unused one at least $\mu$.
- Consumer surplus (Eq. 6; Guo et al. 2018, Eq. F.3): $CS = q/\omega$; revenue (Eq. 7; Li and Guo 2017, Eq. 30): $\tau V$
- Collection cost (Eq. 8; Li and Guo 2017, Eqs. 31–35): $\Phi^C = c_0 + c_3 + c_4 \sum D_d V_{2,h,d}$, plus capital $K$ once.
- Annual welfare (Eq. 9; Li and Guo 2017, Eq. 36): $SW = \sum_d D_d \sum_h [CS + \text{revenue}] - \Phi^C$
- Best toll (Eq. 10; Li and Guo 2017, Eqs. 37, 39) and annual benefit (Eq. 11): $B(N) = SW(\tau^*(N);N) - SW_0(N)$
- Benefit form (Eq. 13; Guo et al. 2023, Eqs. 9, 13): $B(N) \approx \beta_0 + \beta_1\sqrt N + \beta_2 N$, with $\beta_0 = -(c_0 + c_3)$ fixed here.

**Demand and payoff**
- Jump-diffusion (Eq. 14; Guo et al. 2023, Eq. 18): $dN/N = \eta\,dt + \sigma\,dw + d\big(\sum U_i\big)$, jumps at rate $\lambda_J$
- Payoff of starting the toll (Eqs. 17–19; Guo et al. 2023, Eqs. 21–29): $F(N) = l_0 + l_1\sqrt N + l_2 N$, with
  $l_0 = \beta_0 e^{-\rho\Delta}/\rho - K$, $\ l_j = \beta_j e^{(\kappa_j-\rho)\Delta}/(\rho-\kappa_j)$,
  $\ \kappa_j = \tfrac{j}{2}\eta + \tfrac{\sigma^2}{2}\tfrac{j}{2}(\tfrac{j}{2}-1) + \lambda_J(\mathrm{E}[(1+U)^{j/2}]-1)$

**Authority and triggers**
- Discounting (Eq. 20; Guo et al. 2018, Eq. 15): weight $e^{-\rho(s-t)}$ while the current decision-maker is in office, $\varepsilon e^{-\rho(s-t)}$ after the next one arrives (rate $\lambda$).
- Characteristic equation (Eq. 23; Guo et al. 2023, Eq. 33): $\tfrac12\sigma^2 b(b-1) + \eta b + \lambda_J \mathrm{E}[(1+U)^b] - (\lambda_J + r) = 0$; $b_1$ with $r=\rho$, $b_2$ with $r = \rho+\lambda$.
- Time-consistent (Eq. 26; Guo et al. 2023, Eq. 40): $\sqrt{N^*} = \dfrac{l_1(1-2b_1) + \sqrt{l_1^2(2b_1-1)^2 - 16\,l_0 l_2\, b_1(b_1-1)}}{4\,l_2(b_1-1)}$
- Naïve (Eq. 29; Guo et al. 2018, Eq. 29 with a constant term): $b_2 l_0 + (b_2-\tfrac12)l_1\sqrt{N} + (b_2-1)l_2 N = \varepsilon a_1(b_2-b_1)N^{b_1}$
- Sophisticated (Eq. 32; Guo et al. 2018, Eq. 38 with a constant term): Eq. 26 with $b_1$ replaced by $\tilde b = (1-\varepsilon)b_2 + \varepsilon b_1$
- Myopic (Eq. 33; Li and Guo 2017, Eqs. 38, 40): first year in which $B(N_t) - K \ge 0$.
- Cost of present bias (Eq. 35): $V(N_0) - F(N^i)(N_0/N^i)^{b_1}$.

**Simplifications in this dashboard**
- The market is one west–east origin–destination pair. Observed Garcon Point trips are held fixed; Pensacola Bay Bridge travelers divert to Garcon Point only when the bridge's cost reaches the Garcon route cost, and the Garcon route is treated as uncongested.
- One toll applies to all hours of the day.
- `verify_model.py` checks the calibration, the equilibrium conditions, the reduction to Guo et al. (2018) when $l_0 = 0$ and there are no jumps, value matching and smooth pasting at every trigger, and the simulated demand mean against Eq. 16.
""")
