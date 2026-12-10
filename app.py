"""Streamlit dashboard for the bridge toll timing model.  Run:  streamlit run app.py"""
import importlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import corridor_model as cm
import geo_services as geo
import security

# Streamlit Cloud can keep an older copy of the model module in memory after a redeploy.
if getattr(cm, "MODEL_VERSION", None) != "2026-12-10-web2":
    cm = importlib.reload(cm)
bm = cm.bm

st.set_page_config(page_title="Bridge Toll Timing", layout="wide")

# ------------------------------------------------------------------------- page styling (unchanged dark page)
st.markdown("""
<style>
html { font-size: 18px; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, label, [data-testid="stWidgetLabel"] p { font-size: 1rem !important; }
[data-testid="stCaptionContainer"] { font-size: 0.9rem !important; color: #555B65 !important; }
h1 { font-weight: 600 !important; letter-spacing: -0.01em; border-bottom: 2px solid #1F2328; padding-bottom: 0.25rem; }
h4 { font-weight: 600 !important; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
[data-testid="stSidebar"] { border-right: 1px solid #D9DCE1; }
[data-testid="stMetric"] { background: #FAFBFC; border: 1px solid #D9DCE1; border-radius: 4px; padding: 8px 12px; }
[data-testid="stMetricLabel"] p { font-size: 0.85rem !important; color: #555B65 !important; white-space: normal !important; }
[data-testid="stMetricLabel"] > div { overflow: visible !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div { font-size: 1.55rem !important; white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; line-height: 1.25 !important; }
.stTabs [data-baseweb="tab"] p { font-size: 1rem !important; }
.stTabs [data-baseweb="tab-list"] { flex-wrap: wrap; }
[data-testid="stPlotlyChart"] { border: 1px solid #E3E5E8; border-radius: 4px; }
@media (max-width: 760px) {
  html { font-size: 16px; }
  h1 { font-size: 1.6rem !important; }
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] div { font-size: 1.2rem !important; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.5rem !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important; }
  .stTabs [data-baseweb="tab"] { padding: 0 0.4rem !important; }
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------- access control
security.require_password()
try:
    geo.CENSUS_KEY = st.secrets.get("CENSUS_API_KEY")
except Exception:
    geo.CENSUS_KEY = None

# ------------------------------------------------------------------------- journal-style figures
# White background, black full frame with inward ticks, Arial, no grid, legend under the plot.
# Line styles follow the manuscript: black solid, dark blue dashed, vermilion dotted.
K, BLUE, VERM, GREY = "#242424", "#0072B2", "#D55E00", "#8C8C8C"
AUTH_STYLE = {"time_consistent": dict(color=K, dash="solid", symbol="circle-open"),
              "naive": dict(color=BLUE, dash="dash", symbol="square-open"),
              "sophisticated": dict(color=VERM, dash="dot", symbol="triangle-up-open")}
SC_STYLE = {1: dict(color=BLUE, dash="dash"), 2: dict(color=K, dash="solid"), 3: dict(color=VERM, dash="dot")}
FONT = dict(family="Arial, Helvetica, sans-serif", size=14, color="#000000")
M = 1e6


def styled(fig, xtitle, ytitle, h=380, legend=True):
    fig.update_layout(template="simple_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=FONT, height=h,
                      margin=dict(l=70, r=20, t=15, b=100 if legend else 60), showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5,
                                  font=dict(size=13, color="#000000"), bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(font=dict(family="Arial", size=13)))
    ax = dict(showline=True, mirror="ticks", linecolor="#000000", linewidth=1, ticks="inside", ticklen=5,
              tickcolor="#000000", showgrid=False, zeroline=False, title_font=dict(size=14, color="#000000"),
              tickfont=dict(size=13, color="#000000"))
    fig.update_xaxes(title=xtitle, **ax)
    fig.update_yaxes(title=ytitle, **ax)
    return fig


def chart(where, fig, key):
    cfg = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3},
           "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    where.plotly_chart(fig, width="stretch", config=cfg, key=key)


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def money(v, unit="M"):
    if v is None or not np.isfinite(v):
        return "–"
    s = "−" if v < 0 else ""
    return f"{s}${abs(v) / M:,.2f}M" if unit == "M" else f"{s}${abs(v):,.0f}"


def thr(v):
    if v is None or not np.isfinite(v):
        return "never"
    return "≤ 0.25" if v <= 0.2500001 else f"{v:.3f}"


def yrs_txt(v):
    if v is None or not np.isfinite(v):
        return "not within the simulation"
    return "now" if v == 0 else (f"{12 * v:.0f} months" if v < 2 else f"{v:.1f} years")


def tract_map(geo, ids, z, names, scale, unit, centered=False):
    """Choropleth drawn as filled polygons in longitude-latitude coordinates (no tiles or WebGL needed)."""
    from plotly.colors import sample_colorscale
    vals = pd.Series(np.asarray(z, float), index=list(ids))
    v = vals.dropna()
    lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 1.0)
    if centered:
        m_ = max(abs(lo), abs(hi), 1e-9); lo, hi = -m_, m_
    span = (hi - lo) or 1.0
    nm = dict(zip(ids, names))
    fig = go.Figure()
    for f in geo["features"]:
        gid = f["properties"]["GEOID"]
        val = vals.get(gid, np.nan)
        col = "#F2F2F2" if not np.isfinite(val) else sample_colorscale(scale, [(val - lo) / span])[0]
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0])
            txt = f"{nm.get(gid, gid)}<br>{val:,.2f} {unit}" if np.isfinite(val) else f"{nm.get(gid, gid)}<br>no market trips"
            fig.add_scatter(x=ring[:, 0], y=ring[:, 1], mode="lines", fill="toself", fillcolor=col,
                            line=dict(color="#5a5a5a", width=0.5), hoverinfo="text", text=txt, hoveron="fills",
                            showlegend=False)
    fig.add_scatter(x=[-87.185644, -87.09083], y=[30.395983, 30.42139], mode="markers+text",
                    text=["Pensacola Bay Bridge", "Garcon Point Bridge"], textposition=["bottom left", "bottom right"],
                    marker=dict(symbol="diamond", size=11, color=VERM, line=dict(color="#000000", width=1)),
                    textfont=dict(family="Arial", size=13, color="#000000"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(colorscale=scale, cmin=lo, cmax=hi, color=[lo], showscale=True,
                                colorbar=dict(title=dict(text=unit, font=FONT), tickfont=FONT, thickness=14, len=0.75,
                                              outlinecolor="#000000", outlinewidth=1)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1 / np.cos(np.radians(30.6)))
    fig.update_layout(height=700, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=FONT, hoverlabel=dict(font=dict(family="Arial", size=13)))
    return fig


BRIDGE_PTS = dict(lon=[-87.185644, -87.09083], lat=[30.395983, 30.42139],
                  name=["Pensacola Bay Bridge", "Garcon Point Bridge"])


def street_map(geo_, ids, z, names, scale, unit, centered=False, pts=None, lines=None, center=None, zoom=8.4):
    """Census-tract choropleth on an OpenStreetMap street basemap (CARTO tiles)."""
    v = pd.Series(np.asarray(z, float)).dropna()
    lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 1.0)
    if centered:
        m_ = max(abs(lo), abs(hi), 1e-9); lo, hi = -m_, m_
    fig = go.Figure(go.Choroplethmap(
        geojson=geo_, locations=list(ids), z=np.asarray(z, float), featureidkey="properties.GEOID",
        colorscale=scale, zmin=lo, zmax=hi, marker_line_color="#4d4d4d", marker_line_width=0.6, marker_opacity=0.72,
        colorbar=dict(title=dict(text=unit, font=FONT), tickfont=FONT, thickness=14, len=0.8,
                      outlinecolor="#000000", outlinewidth=1),
        customdata=np.asarray(names, object)[:, None],
        hovertemplate="%{customdata[0]}<br>%{z:,.2f} " + unit + "<extra></extra>"))
    for crd, col, nm in (lines or []):
        crd = np.asarray(crd, float)
        fig.add_trace(go.Scattermap(lon=crd[:, 0], lat=crd[:, 1], mode="lines", line=dict(width=3, color=col),
                                    name=nm, hoverinfo="name", showlegend=False))
    if pts is None:
        pts = [(lo, la, nm, VERM) for lo, la, nm in zip(BRIDGE_PTS["lon"], BRIDGE_PTS["lat"], BRIDGE_PTS["name"])]
    for lo, la, nm, col in pts:
        fig.add_trace(go.Scattermap(lon=[lo], lat=[la], mode="markers+text", text=[nm], textposition="bottom right",
                                    marker=dict(size=13, color=col), textfont=dict(size=13, color="#000000"),
                                    hoverinfo="text", showlegend=False))
    c_ = center or dict(lat=30.60, lon=-87.10)
    fig.update_layout(map=dict(style="carto-positron", center=c_, zoom=zoom),
                      height=680, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF", font=FONT)
    return fig


def corridor_map(garcon_toll):
    """The two bridges on a street basemap; the bridge decks are drawn by the basemap itself."""
    fig = go.Figure()
    for k, (lab, col, pos) in enumerate([("Pensacola Bay Bridge<br>(US 98), no toll", BLUE, "top center"),
                                          (f"Garcon Point Bridge<br>(SR 281), toll ${garcon_toll:.2f}", VERM, "top center")]):
        fig.add_trace(go.Scattermap(lon=[BRIDGE_PTS["lon"][k]], lat=[BRIDGE_PTS["lat"][k]], mode="markers+text",
                                    text=[lab], textposition=pos, marker=dict(size=15, color=col),
                                    textfont=dict(size=14, color="#000000"), hoverinfo="text", showlegend=False))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=30.41, lon=-87.138), zoom=10.2),
                      height=460, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF", font=FONT)
    return fig


POP_COLS = ["P1_001N", "B01003_001E", "DP05_0001E", "population", "Population", "POP", "pop", "value"]


def read_census_pop(upl):
    """Tract population from a Census API JSON/CSV download, a data.census.gov CSV, or a GEOID,population CSV.
    Returns a Series indexed by the 11-digit tract GEOID."""
    raw = security.check_upload(upl).getvalue().decode("utf-8-sig")
    if raw.lstrip().startswith("["):
        import json as _json
        rows = _json.loads(raw)
        df = security.cap_rows(pd.DataFrame(rows[1:], columns=rows[0]))
    else:
        df = security.cap_rows(pd.read_csv(io.StringIO(raw), dtype=str))
        df.columns = [c.strip().strip('"').lstrip("[") .rstrip("]").strip('"') for c in df.columns]
    if {"state", "county", "tract"} <= set(df.columns):
        gid = df.state.str.zfill(2) + df.county.str.zfill(3) + df.tract.str.zfill(6)
    elif "GEO_ID" in df.columns:          # data.census.gov, e.g. 1400000US12033000100
        gid = df.GEO_ID.str.extract(r"US(\d{11})$")[0]
    elif "GEOID" in df.columns:
        gid = df.GEOID.str.extract(r"(\d{11})$")[0]
    else:
        raise ValueError("no tract id column (GEOID, GEO_ID, or state/county/tract)")
    col = next((c for c in POP_COLS if c in df.columns), None)
    if col is None:
        raise ValueError("no population column (" + ", ".join(POP_COLS[:3]) + " or population)")
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").values, index=gid.values)
    s = s[s.index.notna() & s.notna() & (s >= 0)]
    if s.empty:
        raise ValueError("no tract rows with a population value")
    return s.groupby(level=0).sum()


CENSUS_YEARS = ["ACS 5-year 2020", "2020 Census", "ACS 5-year 2021", "ACS 5-year 2022", "ACS 5-year 2023",
                "ACS 5-year 2024"]


@st.cache_data(ttl=7 * 86400, show_spinner="Getting tract population from the Census Bureau …", max_entries=50)
def _census_pop(label, pairs):
    if label == "2020 Census":
        return geo.population(2020, "dec", pairs)
    return geo.population(int(label[-4:]), "acs5", pairs)


def census_pop(label, pairs):
    """Cached on success only, so a temporary failure is retried on the next run."""
    try:
        return _census_pop(label, pairs), None
    except geo.ServiceError as err:
        return None, str(err)


@st.cache_data(ttl=7 * 86400, show_spinner="Getting census tract boundaries …", max_entries=50)
def _census_tracts(box):
    return geo.tracts_in_box(*box)


def census_tracts(box):
    try:
        return _census_tracts(box), None
    except geo.ServiceError as err:
        return None, str(err)


def label_year(label):
    return 2020 if label == "2020 Census" else int(label[-4:])


def census_growth_inputs(key, default_b="ACS 5-year 2023"):
    """Year choices for the automatic Census download. Returns the two labels, the target year and outside growth."""
    y1, y2, y3 = st.columns(3)
    a = y1.selectbox("Earlier population", CENSUS_YEARS, 0, key=f"ya_{key}")
    b = y2.selectbox("Later population", CENSUS_YEARS, CENSUS_YEARS.index(default_b), key=f"yb_{key}")
    t = y3.number_input("Project demand to year", 2000, 2100, 2030, 1, key=f"yt_{key}")
    st.caption("ACS 5-year estimates are labelled by their last year; both tables use 2020 tract boundaries. "
               "Each tract keeps its own annual growth rate between the two tables up to the target year "
               "(constant-rate assumption).")
    return a, b, t


def tract_growth(Pa, Pb, ya, yb, yt, geoids):
    """Growth factor minus 1 for each tract, from two population tables."""
    out = {}
    if Pa is None or Pb is None or yb <= ya:
        return out
    k = (yt - ya) / (yb - ya)
    for g in geoids:
        a_, b_ = Pa.get(g, np.nan), Pb.get(g, np.nan)
        if np.isfinite(a_) and np.isfinite(b_) and a_ > 0 and b_ > 0:
            out[g] = float((b_ / a_) ** k - 1)
    return out


# ------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def builtin():
    g, c, t = cm.load_groups()
    return g, c, t, cm.load_tracts()


G_BASE, C_BASE, TRACT_SHARE, TRACTS = builtin()
HOURLY = pd.read_csv(cm.DATA / "market_hourly.csv")
d = cm.base_params()
ss = st.session_state

# ------------------------------------------------------------------------- top of the page: choose the bridges
st.title("Bridge Toll Timing")
HEAD_CAP = st.empty()
st.markdown("A decision tool for tolling an untolled bridge when a nearby bridge is already tolled. It finds the "
            "toll that maximizes the chosen objective and the demand level at which tolling should start, under "
            "uncertain traffic growth. **Step 1:** choose the bridges below. **Step 2:** adjust the inputs in the "
            "sidebar if needed. **Step 3:** read the results in the tabs.")
TOP = st.container(border=True)

# ------------------------------------------------------------------------- sidebar: inputs
sb = st.sidebar
security.sign_out_button(sb)
sb.title("Inputs")
sb.caption("The bridges are chosen at the top of the page. Defaults are the calibrated values of the Pensacola "
           "Bay case study. Change any value; the model is re-run.")

@st.cache_data(ttl=86400, show_spinner="Searching OpenStreetMap …", max_entries=200)
def _find_places(q):
    return geo.search(q)


def find_places(q):
    try:
        return _find_places(q), None
    except geo.ServiceError as err:
        return [], str(err)


@st.cache_data(ttl=86400, show_spinner="Finding the driving routes …", max_entries=200)
def _find_route(points):
    return geo.route(list(points))


def find_route(points):
    try:
        return _find_route(points), None
    except geo.ServiceError as err:
        return None, str(err)


def bridge_point(hit):
    """A point on the bridge's own line (the middle vertex), so the router passes over the bridge."""
    geom = (hit or {}).get("geometry") or {}
    runs = geo.line_coords(geom) if geom.get("type") in ("LineString", "MultiLineString") else []
    if runs:
        run = max(runs, key=len)
        return tuple(run[len(run) // 2])
    return (hit["lon"], hit["lat"])


def place_picker(label, default, key, bridges=True):
    q = st.text_input(label, default, key=f"q_{key}")
    hits, err = find_places(q) if q.strip() else ([], None)
    if err:
        st.warning(f"Search unavailable: {err}.")
    if bridges:
        hits = [h for h in hits if h["bridge"]] or hits
    if not hits:
        if q.strip() and not err:
            st.caption("No match. Try adding the city or state.")
        return None
    k = st.selectbox("Match", range(len(hits)), format_func=lambda n: hits[n]["label"][:110], key=f"m_{key}",
                     label_visibility="collapsed")
    h = hits[k]
    kind_ = "mapped as a line" if (h.get("geometry") or {}).get("type") in ("LineString", "MultiLineString") else "mapped as a point"
    st.caption(f"Match: {h['label']} — {h['lat']:.4f}, {h['lon']:.4f}" + (f" ({kind_})" if bridges else "")
               + (f" · {len(hits)} matches: open the list to choose another" if len(hits) > 1 else ""))
    return h


# Pensacola Bay Bridge market flow by hour (calibration data): the hourly profile assumed for a searched corridor
_pb = HOURLY.pivot(index="hour", columns="day_type", values="pensacola_bay_veh")
PROFILE_AVG_DAY = (261 * _pb["weekday"].sum() + 104 * _pb["weekend"].sum()) / 365
SEARCH_GEO = None

with TOP:
    st.markdown("#### Step 1. Choose the bridges")
    source = st.radio("Which bridges?", ["Pensacola Bay corridor (calibrated, INRIX 2020)",
                                        "Compare another bridge pair", "Enter another corridor"],
                      horizontal=True,
                      help="Search: find a tolled bridge and an untolled bridge by name; routes come from "
                           "OpenStreetMap and daily traffic is entered. Enter: upload hourly counts and type the routes.")
    CUSTOM = not source.startswith("Pensacola")
    SEARCH = source.startswith("Compare")
    if not CUSTOM:
        BR, ALT, BASE = "Pensacola Bay Bridge", "Garcon Point Bridge", "August 2020"
        g_label = st.selectbox("Toll on the Garcon Point Bridge", list(cm.GARCON_TOLLS))
        tau1, tau1_obs = cm.GARCON_TOLLS[g_label], 4.50
        GROUPS, CELLS = G_BASE, C_BASE
    elif SEARCH:
        st.caption("Type the names of two bridges anywhere in the U.S. and pick the right match. The model compares "
                   "the untolled bridge with the tolled one and finds when, and at what toll, it should be tolled.")
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Tolled bridge**")
            hit1 = place_picker("Search a tolled bridge", "Garcon Point Bridge, Florida", "toll")
        with cb:
            st.markdown("**Untolled bridge (candidate for a toll)**")
            hit2 = place_picker("Search an untolled bridge", "Pensacola Bay Bridge, Florida", "free")
        ALT = (hit1 or {}).get("name") or "Tolled bridge"
        BR = (hit2 or {}).get("name") or "Untolled bridge"
        if BR == ALT:
            BR = BR + " (2)"
        cc = st.columns(4)
        tau1 = cc[0].number_input(f"Toll on {ALT} ($ per crossing)", 0.0, 50.0, 2.30, 0.05)
        tau1_obs = tau1
        aadt1 = cc[1].number_input(f"Daily traffic (AADT), {ALT}", 0, 500_000, 6_000, 500,
                                   help="Both directions, from the state DOT traffic count map. The hourly pattern "
                                        "is assumed to be that of the Pensacola Bay Bridge.")
        aadt2 = cc[2].number_input(f"Daily traffic (AADT), {BR}", 0, 500_000, 56_000, 500)
        BASE = str(cc[3].number_input("Year of the traffic counts", 1990, 2100, 2024, 1))
        DEFAULT_PAIR = ("Garcon Point Bridge, Florida", "Pensacola Bay Bridge, Florida")
        is_default = (ss.get("q_toll", DEFAULT_PAIR[0]), ss.get("q_free", DEFAULT_PAIR[1])) == DEFAULT_PAIR
        if not is_default and tau1 == 2.30 and aadt1 == 6_000 and aadt2 == 56_000:
            st.warning("The toll and daily traffic above are still the Pensacola example values. Enter the toll and "
                       "the AADT of the bridges you searched (state DOT traffic count map); otherwise the results "
                       "describe the example traffic, not these bridges.")
        st.markdown("**Typical trip between the two sides**")
        st.caption("Leave both boxes empty to use a trip from one end of the untolled bridge to the other, or "
                   "search an origin on one side and a destination on the other. The fastest route through each "
                   "bridge gives the trip lengths and uncongested times (you can change them).")
        co, cd = st.columns(2)
        with co:
            o_hit = place_picker("Trip origin (optional)", "Pensacola, Florida" if is_default else "", "orig" + ("" if is_default else "_x"), bridges=False)
        with cd:
            d_hit = place_picker("Trip destination (optional)", "Gulf Breeze, Florida" if is_default else "", "dest" + ("" if is_default else "_x"), bridges=False)
        if (o_hit is None or d_hit is None) and hit2:
            runs_ = geo.line_coords(hit2.get("geometry")) if (hit2.get("geometry") or {}).get("type") in ("LineString", "MultiLineString") else []
            if runs_:
                pts_ = [c for r_ in runs_ for c in r_]
                a_, b_ = max(((p1, p2) for p1 in (pts_[0], pts_[-1]) for p2 in pts_), key=lambda z: geo.haversine_km(z[0], z[1]))
                # extend about 2 km beyond each end along the bridge, so the trip includes the approaches
                span_ = max(geo.haversine_km(a_, b_), 0.05)
                ext_ = 2.0 / span_
                dx_, dy_ = b_[0] - a_[0], b_[1] - a_[1]
                a_ = (a_[0] - ext_ * dx_, a_[1] - ext_ * dy_)
                b_ = (b_[0] + ext_ * dx_, b_[1] + ext_ * dy_)
                o_hit = o_hit or dict(name="End of " + hit2["name"], lon=a_[0], lat=a_[1])
                d_hit = d_hit or dict(name="Other end of " + hit2["name"], lon=b_[0], lat=b_[1])
                st.caption(f"Trip used: across {hit2['name']}, from about 2 km before one end to about 2 km past the other.")
            else:
                st.info("This bridge is mapped as a point; search a trip origin and destination.")
        dL2, dT2, dL1, dT1 = 27.2, 34.0, 63.0, 57.4
        routes = {}
        if hit1 and hit2 and o_hit and d_hit:
            o, d_ = (o_hit["lon"], o_hit["lat"]), (d_hit["lon"], d_hit["lat"])
            for k_, hit in (("toll", hit1), ("free", hit2)):
                rt, err = find_route((o, bridge_point(hit), d_))
                if rt:
                    routes[k_] = rt
                else:
                    st.warning(f"Route via {hit['name']}: {err}.")
            if "free" in routes:
                dL2, dT2 = round(routes["free"]["km"], 1), round(routes["free"]["minutes"], 1)
            if "toll" in routes:
                dL1, dT1 = round(routes["toll"]["km"], 1), round(routes["toll"]["minutes"], 1)
        if not ("free" in routes and "toll" in routes):
            st.warning("No route has been found yet, so the trip lengths and times below are placeholders (the "
                       "Pensacola example). Search a trip origin and destination, or type the values for your trip.")
        dL2, dL1 = float(np.clip(dL2, 0.01, 1000.0)), float(np.clip(dL1, 0.01, 1000.0))
        dT2, dT1 = float(np.clip(dT2, 0.05, 1200.0)), float(np.clip(dT1, 0.05, 1200.0))
        rk = f"{dL2}-{dT2}-{dL1}-{dT1}"
        cl = st.columns(4)
        L2 = cl[0].number_input(f"Length via {BR} (km)", 0.01, 1000.0, float(dL2), 0.5, key=f"L2_{rk}")
        T2 = cl[1].number_input(f"Uncongested time via {BR} (min)", 0.05, 1200.0, float(dT2), 0.5, key=f"T2_{rk}")
        L1 = cl[2].number_input(f"Length via {ALT} (km)", 0.01, 1000.0, float(dL1), 0.5, key=f"L1_{rk}")
        T1 = cl[3].number_input(f"Uncongested time via {ALT} (min)", 0.05, 1200.0, float(dT1), 0.5, key=f"T1_{rk}")
        with st.expander("Assumptions for unknown inputs"):
            bg_share = st.slider("Share of bridge traffic outside the competing market", 0.0, 0.9, 0.12, 0.01,
                                 help="Traffic on the bridges that does not choose between them (Pensacola Bay: 12%).")
            spread = st.number_input("Spread of route preferences ($)", 0.0, 50.0, 3.0, 0.5,
                                     help="Travelers on each route prefer it by amounts spread evenly from $0 to this value.")
        st.caption("Results for this pair are in the tabs below; the map of both bridges and routes is in the "
                   "Census tract map tab.")
        if aadt1 + aadt2 <= 0:
            st.error("Enter the daily traffic (AADT) of at least one of the two bridges; with no traffic there is "
                     "nothing to model.")
            st.stop()
        hourly = pd.DataFrame([dict(day_type=dt_, hour=h_,
                                    bridge_veh=aadt2 * (1 - bg_share) * _pb.loc[h_, dt_] / PROFILE_AVG_DAY,
                                    alternative_route_veh=aadt1 * (1 - bg_share) * _pb.loc[h_, dt_] / PROFILE_AVG_DAY)
                               for dt_ in ("weekday", "weekend") for h_ in range(24)])
        GROUPS, CELLS = cm.custom_groups(hourly, L1, T1, L2, T2, bg_share, spread)
        SEARCH_GEO = dict(toll=hit1, free=hit2, orig=o_hit, dest=d_hit, routes=routes)
    else:
        BR = st.text_input("Bridge to be tolled", "Bridge 2") or "Bridge 2"
        ALT = st.text_input("Alternative (already tolled) bridge", "Bridge 1") or "Bridge 1"
        BASE = str(st.number_input("Year of the traffic data", 1990, 2100, 2024, 1))
        st.markdown("**Hourly traffic between the two sides** (veh/h, 24 weekday and 24 weekend rows)")
        tmpl = HOURLY.rename(columns={"garcon_point_veh": "alternative_route_veh", "pensacola_bay_veh": "bridge_veh"})
        st.download_button("⬇ Template (CSV)", csv_bytes(tmpl[["day_type", "hour", "bridge_veh", "alternative_route_veh"]]),
                           "hourly_traffic_template.csv", "text/csv")
        up = st.file_uploader("Upload hourly traffic (CSV)", type="csv")
        hourly = tmpl
        if up is not None:
            try:
                hourly = security.cap_rows(pd.read_csv(io.StringIO(security.check_upload(up).getvalue().decode("utf-8-sig"))))
                assert {"day_type", "hour", "bridge_veh", "alternative_route_veh"} <= set(hourly.columns)
            except Exception:
                st.error("The file needs the columns day_type, hour, bridge_veh, alternative_route_veh.")
                hourly = tmpl
        else:
            st.caption("Until a file is uploaded, the Pensacola Bay hourly counts are used.")
        st.markdown("**Typical trip between the two sides**")
        L2 = st.number_input(f"Length via {BR} (km)", 0.1, 500.0, 27.2, 0.5)
        T2 = st.number_input(f"Uncongested time via {BR} (min)", 0.5, 600.0, 34.0, 0.5)
        L1 = st.number_input(f"Length via {ALT} (km)", 0.1, 500.0, 63.0, 0.5)
        T1 = st.number_input(f"Uncongested time via {ALT} (min)", 0.5, 600.0, 57.4, 0.5)
        tau1 = st.number_input(f"Toll on {ALT} ($)", 0.0, 50.0, 4.50, 0.25)
        tau1_obs = tau1
        st.markdown("**Assumptions for unknown inputs**")
        bg_share = st.slider("Share of bridge traffic outside the competing market", 0.0, 0.9, 0.12, 0.01,
                             help="Traffic on the bridges that does not choose between them (Pensacola Bay: 12%).")
        spread = st.number_input("Spread of route preferences ($)", 0.0, 50.0, 3.0, 0.5,
                                 help="Travelers on each route prefer it by amounts spread evenly from $0 to this value.")
        GROUPS, CELLS = cm.custom_groups(hourly, L1, T1, L2, T2, bg_share, spread)

with sb.expander("2. Planning horizon and time preferences", expanded=True):
    horizon = st.radio("Planning horizon", ["Infinite", "Finite"], horizontal=True)
    finite = horizon == "Finite"
    H = st.slider("Horizon (years)", 5, 60, 30) if finite else 30
    r = st.slider("Interest rate r (%)", 2.0, 11.0, d.r * 100, 0.5) / 100
    Ta = st.number_input("Administration term Tₐ (years)", 1, 20, int(d.Ta), 1)
    eps = st.slider("Present bias ε (1 = none)", 0.0, 1.0, d.eps, 0.05)

with sb.expander("3. Travel market", expanded=False):
    vot_mode = st.radio("Value of time", ["Enter value", "From hourly wage"], horizontal=True)
    if vot_mode == "Enter value":
        xi = st.number_input("Value of time ξ ($ per vehicle-hour)", 1.0, 200.0, float(d.xi), 0.5, format="%.2f")
    else:
        wage = st.number_input("Mean hourly wage ($)", 1.0, 400.0, 21.72, 0.5)
        xi = cm.VOT_WAGE_SHARE * wage * 1.52
        st.caption(f"ξ = 48% of the wage × 1.52 persons per vehicle = ${xi:.2f}/veh-h.")
    cv = st.number_input("Vehicle operating cost Cᵥ ($/km)", 0.0, 2.0, float(d.cv), 0.01, format="%.3f")
    elas = st.number_input("Toll elasticity at the existing toll (absolute value)", 0.01, 2.0, 0.10, 0.01,
                           help="Sets the demand sensitivity ω = elasticity / existing toll (Hirschman et al., 1995: 0.10).")
    omega = elas / max(tau1_obs, 0.5)
    slope2 = st.number_input(f"Delay slope on {BR} (min per 1,000 veh/h)", 0.0, 50.0,
                             1000 * cm.CAL["delay_slope_route2_min_per_vph"], 0.1, format="%.2f")
    slope1 = st.number_input(f"Delay slope on {ALT} (min per 1,000 veh/h)", 0.0, 50.0, 1000 * d.slope1, 0.05, format="%.3f")
    tie = st.selectbox("Travelers whose route is modelled as the dearer one",
                       ["Keep their route preference (base)", "Leave them indifferent"])

with sb.expander("4. Toll-system costs", expanded=False):
    Cp = st.number_input("Capital cost Cₚ ($M, once)", 0.0, 500.0, d.Cp / M, 0.5)
    Ca = st.number_input("Administration cost Cₐ ($M per year)", 0.0, 50.0, d.Ca / M, 0.05, format="%.3f")
    Cm = st.number_input("Maintenance cost Cₘ ($M per year)", 0.0, 50.0, d.Cm / M, 0.05, format="%.3f")
    c4 = st.number_input("Cost per toll transaction c₄ ($)", 0.0, 5.0, d.c4, 0.01)
    Delta = st.number_input("Implementation lag Δ (years)", 0.0, 10.0, d.Delta, 1.0)

with sb.expander("5. Demand growth and shocks", expanded=False):
    eta = st.number_input("Drift η (per year)", -0.05, 0.10, float(d.eta), 0.001, format="%.4f")
    sigma = st.number_input("Volatility σ", 0.0001, 0.5, float(d.sigma), 0.005, format="%.4f")
    lamJ = st.number_input("Shocks per year λ_J", 0.0, 2.0, float(d.lamJ), 0.01, format="%.4f")
    U = st.number_input("Shock size U (share of demand lost)", -0.9, 0.0, float(d.U[0][0]), 0.01, format="%.3f")

with sb.expander("6. Computation", expanded=False):
    n_paths = st.number_input("Simulated demand paths", 500, 20000, 5000, 500)

params = cm.base_params(xi=xi, cv=cv, omega=omega, tau1=tau1, tau1_obs=tau1_obs, slope2=slope2 / 1000, slope1=slope1 / 1000,
                        Cp=Cp * M, Ca=Ca * M, Cm=Cm * M, c4=c4, c41=c4, Delta=Delta, eta=eta, sigma=sigma, lamJ=lamJ,
                        U=((U, 1.0),), r=r, eps=eps, Ta=float(Ta), finite=finite, H=int(H), n_paths=int(n_paths),
                        tie_rule="mirror" if tie.startswith("Keep") else "zero")
DATA_KEY = "pensacola" if not CUSTOM else f"custom-{pd.util.hash_pandas_object(GROUPS).sum()}"


# ------------------------------------------------------------------------- model runs (cached)
@st.cache_data(show_spinner=False, max_entries=16)
def get_curves(mkey, data_key, _p, _groups, _cells):
    pre = cm.find_precomputed(data_key, mkey)
    if pre is not None:
        return pre
    bar = st.progress(0.0, "Computing the optimal toll and the annual gain of tolling …")
    out = cm.curves(_p, _groups, _cells, progress=lambda f, m: bar.progress(min(f, 1.0), m))
    bar.empty()
    return out


@st.cache_data(show_spinner=False, max_entries=32)
def get_timing(p, data_key, mkey, _cv, _groups, _cells):
    return cm.timing(p, _cv, _groups, _cells)


@st.cache_resource(show_spinner=False, max_entries=4)
def get_market(mkey, data_key, _p, _groups, _cells):
    return cm.WebMarket(_p, _groups, _cells)


@st.cache_data(show_spinner="Optimizing the toll …", max_entries=64)
def best_at(mkey_, data_key, sc_, N_, _mk):
    return _mk.best_toll(sc_, N_, None, step=0.5)[0]


HEAD_CAP.caption(f"When, and at what level, should {BR} be tolled when {ALT} is already tolled?")
mkey = cm.market_key(params)
CV = get_curves(mkey, DATA_KEY, params, GROUPS, CELLS)
R = get_timing(params, DATA_KEY, mkey, CV, GROUPS, CELLS)
MK = get_market(mkey, DATA_KEY, params, GROUPS, CELLS)
MK.p = params
YEARS = R[1]["years"]

if SEARCH:   # comparison summary inside the box at the top of the page
    with TOP:
        st.markdown(f"**Result: {BR} compared with {ALT}** (social welfare maximization)")
        r2 = R[2]
        thv = r2["thresholds"]["time_consistent"]
        dec_ = ("never" if not np.isfinite(thv) else "toll now" if thv <= 1 else f"wait to N = {thv:.2f}")
        m = st.columns(5)
        m[0].metric("Trip, tolled bridge", f"{L1:.1f} km · {T1:.0f} min", help=f"Fastest route via {ALT}")
        m[1].metric("Trip, untolled bridge", f"{L2:.1f} km · {T2:.0f} min", help=f"Fastest route via {BR}")
        m[2].metric("Optimal toll", f"${r2['base']['toll']:.2f}", help=f"Welfare-maximizing toll on {BR} at today's demand")
        m[3].metric("Annual gain", money(r2["base"]["gain"]))
        m[4].metric("Decision", dec_, help="N is demand relative to today's (N = 1)")
        try:
            rr_ = cm.route_ratios(MK, r2["base"]["toll"])[2]
            st.caption(f"At this toll, {100 * rr_['moved']:.1f}% of the competing trips on {BR} move to {ALT} and "
                       f"{100 * (1 - rr_['kept']):.1f}% are not made. When the detour via {ALT} costs much more than "
                       "the toll, few travelers switch bridges, and the toll is set mainly by congestion and by the "
                       "trips given up; the profit-maximizing toll still depends on the detour (Toll over time tab).")
        except Exception:
            pass
DEM = "Demand level, N"

st.markdown("**Show decision-makers**")
_cb = st.columns([1, 1, 1, 3])
SHOW = [k for k, col in zip(cm.AUTH, _cb) if col.checkbox(cm.AUTH_NAME[k], value=True, key=f"show_{k}")]

tabs = st.tabs(["User guide", "Toll over time", "When to toll", "Within-year market", "Census tract map",
                "Compare runs", "Data", "Model"])

# ========================================================================= tab: user guide
with tabs[0]:
    st.markdown(f"""
### What this dashboard does
It answers two questions for a bridge that could be tolled while a nearby bridge is already tolled:
**when** should the toll start, and **at what level**? Traffic grows with random ups and downs and sudden losses
(for example, a bridge closure after a hurricane), and the agency deciding may be **time-consistent**, **naïve** or
**sophisticated** about its own present bias. The model and the defaults are those of the case study of the
Pensacola Bay Bridge (US 98, untolled) and the Garcon Point Bridge (SR 281, tolled), calibrated to INRIX trips of
3–16 August 2020.

### How to use it
1. **Choose the bridges** in the box at the top of the page. The calibrated Pensacola Bay corridor is the default.
   Choose *Compare another bridge pair* to compare any tolled bridge with an untolled one by name, or *Enter another
   corridor* to upload hourly counts for another pair of bridges (see below).
2. **Adjust the inputs** in sections 2–6 of the sidebar. Every input has a default from the case study.
   Changes to the travel market or toll costs re-compute the optimal tolls (about one minute); changes to
   time preferences, growth and shocks only re-compute the timing (a few seconds).
3. **Read the results** in the tabs:
   - **Toll over time**: the median toll each year under each objective and decision-maker.
   - **When to toll**: the annual gain from tolling, the demand thresholds and when the decision is made.
   - **Within-year market**: hourly traffic on both bridges for any demand level and toll.
   - **Census tract map**: where the travelers affected by the toll live or travel to, and the optimal toll
     on a street map, with tract population downloaded from the Census Bureau (or uploaded, or county growth).
   - **Compare runs**: save results of several input sets and compare them.
   - **Data** and **Model**: the data, the calibration, the equations and the references.
4. **Download** any table as CSV and any chart as PNG (camera icon above each chart).

### The three objectives
- **Scenario 1, profit maximization**: one operator collects the tolls on both bridges.
- **Scenario 2, social welfare maximization**: travelers' benefit plus toll revenue minus costs.
- **Scenario 3, total cost minimization**: travelers' and agency costs with the number of trips held fixed.

### How to read the thresholds
Demand is measured relative to the data period (**N = 1** in {BASE}). A threshold of 1.10 means that tolling
should be decided when corridor demand is 10% above the data period. A threshold of 1 or below means *decide now*;
*never* means that tolling never pays under this objective.

### Search for a bridge pair (any U.S. corridor)
In the box at the top of the page choose **Compare another bridge pair**. Type the name of a tolled bridge and of an untolled bridge (add
the city or state if needed) and pick the right match. Enter the toll and each bridge's daily traffic (AADT, from the
state DOT count map). Search an origin on one side of the water and a destination on the other: the fastest route
through each bridge sets the trip lengths and uncongested times, which can be changed. The model then finds when
and at what level the untolled bridge should be tolled. In the **Census tract map** tab, the tracts around the two
bridges and their population are downloaded from the Census Bureau, demand is grown with that population to the
chosen year, and the toll is optimized again. Assumptions: the hourly pattern of traffic is that of the Pensacola Bay
Bridge; corridor demand grows with the population of nearby tracts.

### Another corridor (your own counts)
Upload hourly traffic between the two sides on each bridge (template in the sidebar), and enter the typical trip
length and uncongested time via each bridge and the toll on the tolled bridge. Two inputs that are usually unknown
are set by assumption and can be changed: the share of bridge traffic outside the competing market (12% in
Pensacola) and the spread of route preferences ($3 by default). Traffic is assumed to be split equally between the
two directions. For the census tract map of another corridor, upload a zone map (GeoJSON) and daily trips by zone.
""")

# ========================================================================= tab: toll over time
with tabs[1]:
    cols = st.columns(3)
    for col, sc in zip(cols, (1, 2, 3)):
        res = R[sc]
        fig = go.Figure()
        x = np.arange(YEARS)
        for k in SHOW:
            stl = AUTH_STYLE[k]
            fig.add_scatter(x=x, y=res["toll_q"][k][0.5], name=cm.AUTH_NAME[k], mode="lines",
                            line=dict(color=stl["color"], dash=stl["dash"], width=2.2, shape="hv"))
        fig.update_yaxes(rangemode="tozero")
        col.markdown(f"**{cm.SC_NAME[sc]}**")
        chart(col, styled(fig, "Year", "Median toll ($)", 360), f"path{sc}")
        col.caption(f"Optimal toll at {BASE} demand: ${res['base']['toll']:.2f}." if sc != 3 else
                    "With trips held fixed, a toll only adds costs, so it is never introduced.")
    st.caption(f"Median toll across {params.n_paths:,} simulated demand paths, including the {Delta:g}-year "
               f"implementation lag. Once introduced, the toll is reset every year to the optimal toll for that year's demand.")

# ========================================================================= tab: when to toll
with tabs[2]:
    sc = st.radio("Objective", [1, 2, 3], format_func=lambda s: cm.SC_NAME[s], horizontal=True, index=1)
    res = R[sc]
    curve = CV[sc]
    th = res["thresholds"]
    c = st.columns(4)
    c[0].metric("Optimal toll (N = 1)", f"${res['base']['toll']:.2f}")
    c[1].metric("Annual gain (N = 1)", money(res["base"]["gain"]))
    c[2].metric("Threshold N*", thr(th["time_consistent"]))
    c[3].metric("Median decision", yrs_txt(res["times"]["time_consistent"]["median"]))
    left, right = st.columns(2)
    fig = go.Figure()
    beta = res["fit"]["beta"]
    xs = np.linspace(curve.N.min(), curve.N.max(), 200)
    fig.add_scatter(x=xs, y=bm.B_fit(beta, xs) / M, name="Fitted curve", mode="lines", line=dict(color=BLUE, dash="dash", width=2))
    fig.add_scatter(x=curve.N, y=curve.B / M, name="Computed", mode="markers",
                    marker=dict(symbol="circle-open", size=9, color=K, line=dict(width=1.5)),
                    customdata=curve.toll, hovertemplate="N = %{x:.2f}: $%{y:.2f}M per year, toll $%{customdata:.2f}<extra></extra>")
    fig.add_hline(y=0, line_color="#000000", line_width=0.8)
    for k in SHOW:
        if np.isfinite(th[k]) and th[k] > 0.26:
            fig.add_vline(x=th[k], line=dict(color=AUTH_STYLE[k]["color"], dash="dashdot", width=1.5))
    left.markdown("**Annual gain from tolling**")
    chart(left, styled(fig, DEM, "Annual gain (M$)"), "B")
    left.caption("Circles: computed from the hourly equilibrium at the optimal toll. Vertical lines: thresholds of the "
                 "decision-makers shown (black: time-consistent, blue: naïve, vermilion: sophisticated).")
    fig = go.Figure()
    xs = np.linspace(0, YEARS, 241)
    for k in SHOW:
        s = np.asarray(res["starts"][k])
        stl = AUTH_STYLE[k]
        fig.add_scatter(x=xs, y=[np.mean(s <= x) for x in xs], name=cm.AUTH_NAME[k], mode="lines",
                        line=dict(color=stl["color"], dash=stl["dash"], width=2.2, shape="hv"))
    fig.update_yaxes(range=[0, 1.05])
    right.markdown("**When is the toll decided?**")
    chart(right, styled(fig, "Years", "Cumulative probability"), "T")
    right.caption(f"Share of {params.n_paths:,} simulated demand paths on which the decision to toll has been taken.")
    rows = []
    for k in cm.AUTH:
        t_ = res["times"][k]
        rows.append({"Decision-maker": cm.AUTH_NAME[k], "Threshold": thr(th[k]),
                     "Closed-form threshold": thr(res["closed_form"].get("thresholds", {}).get(k, np.nan)) if not finite else "–",
                     "Median decision": yrs_txt(t_["median"]), "Decided within 10 years": f"{100 * t_['P(<= 10 yr)']:.0f}%",
                     "Cost of present bias": "–" if k == "time_consistent" else money(res["L"].get(k, np.nan))})
    st.markdown("**Results by decision-maker**")
    tab_df = pd.DataFrame(rows)
    st.dataframe(tab_df[tab_df["Decision-maker"].isin([cm.AUTH_NAME[k] for k in SHOW])], hide_index=True, width="stretch")
    st.caption(f"Myopic rule (first year whose gain covers the capital cost): median {yrs_txt(res['tM']['median'])}. "
               + ("Finite horizon: thresholds are those of the first year." if finite else
                  "Thresholds are computed numerically from the computed gains; closed-form values use the fitted curve."))
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Results (CSV)", csv_bytes(tab_df), f"results_scenario{sc}.csv", "text/csv")
    c2.download_button("⬇ Gain and optimal toll by demand level (CSV)", csv_bytes(curve), f"benefit_curve_scenario{sc}.csv", "text/csv")

# ========================================================================= tab: within-year market
with tabs[3]:
    c1, c2, c3 = st.columns(3)
    sc2 = c1.selectbox("Objective", [1, 2, 3], format_func=lambda s: cm.SC_NAME[s], index=1, key="sc2")
    N_sel = c2.slider(DEM, 0.5, 4.0, 1.0, 0.1)
    t_best = best_at(mkey, DATA_KEY, sc2, round(N_sel, 2), MK) if sc2 != 3 else 0.0
    tau_sel = c3.number_input(f"Toll on {BR} ($)", 0.0, 40.0, round(t_best, 2), 0.25)
    a0, a1 = MK.annual(N_sel, 0.0), MK.annual(N_sel, tau_sel)
    c = st.columns(4)
    c[0].metric("Optimal toll", f"${t_best:.2f}")
    c[1].metric("Δ operator profit", money(a1["G1"] - a0["G1"]))
    c[2].metric("Δ social welfare", money(a1["G2"] - a0["G2"]))
    c[3].metric("Δ total cost", money(a1["TC"] - a0["TC"]))
    e0, e1 = MK.solve(N_sel, 0.0), MK.solve(N_sel, tau_sel)
    ht = MK.cells.assign(bridge_no_toll=e0["v2"].sum(1), bridge_toll=e1["v2"].sum(1), alt_no_toll=e0["v1"].sum(1),
                         alt_toll=e1["v1"].sum(1))
    wd = ht[ht.day_type == "weekday"].groupby("hour")[["bridge_no_toll", "bridge_toll", "alt_no_toll", "alt_toll"]].sum().reset_index()
    left, right = st.columns(2)
    for where, a, b, name in ((left, "bridge_no_toll", "bridge_toll", BR), (right, "alt_no_toll", "alt_toll", ALT)):
        fig = go.Figure()
        fig.add_scatter(x=wd.hour, y=wd[a], name="No toll", mode="lines", line=dict(color=K, width=2.2))
        fig.add_scatter(x=wd.hour, y=wd[b], name=f"Toll of ${tau_sel:.2f}", mode="lines", line=dict(color=VERM, dash="dot", width=2.6))
        fig.update_xaxes(range=[0, 23], dtick=3)
        fig.update_yaxes(rangemode="tozero")
        where.markdown(f"**{name}**")
        chart(where, styled(fig, "Hour", "Flow (veh/h)"), f"h_{a}")
    st.caption("Weekday market flow by hour, both directions combined.")
    st.download_button("⬇ Hourly flows (CSV)", csv_bytes(ht), f"hourly_N{N_sel:.1f}_toll{tau_sel:.2f}.csv", "text/csv")

# ========================================================================= tab: census tract map
with tabs[4]:
    if not CUSTOM:
        st.markdown(
            "**How this works.** Each market trip is assigned half to the census tract at each of its two ends "
            "(2020 tracts of Escambia and Santa Rosa counties). Tract population growth scales the trips of the "
            "tracts that grow, the model re-solves the route-choice equilibrium, and the toll that maximizes the "
            "chosen objective is found again for that demand. The map shows where the effects of that toll fall.")
        st.markdown("**The corridor.** Pensacola Bay Bridge (US 98) links downtown Pensacola and Gulf Breeze; Garcon "
                    "Point Bridge (SR 281) crosses East Bay to the east and is the tolled alternative.")
        chart(st, corridor_map(tau1), "corridormap")
        st.caption("Markers at the bridges' published coordinates; roads and bridge decks from the basemap. "
                   "Basemap © OpenStreetMap contributors, © CARTO.")
        geoids = [f["properties"]["GEOID"] for f in TRACTS["features"]]
        c1, c2 = st.columns([1, 1])
        sc_m = c1.selectbox("Objective", [2, 1], format_func=lambda s: cm.SC_NAME[s], key="sc_map")
        src = c2.radio("Population growth from", ["Census Bureau (automatic)", "Census tract population files",
                                                   "County growth rates"], horizontal=True, key="pop_src")
        growth, POP, gX = {gid: 0.0 for gid in geoids}, None, 0.0
        if src.startswith("Census Bureau"):
            la, lb, yt = census_growth_inputs("pc")
            gX = st.number_input("Growth, trip ends outside the two counties (%)", -50.0, 200.0, 0.0, 1.0, key="gx_auto") / 100
            pairs = tuple(sorted({(g[:2], g[2:5]) for g in geoids}))
            Pa, ea = census_pop(la, pairs)
            Pb, eb = census_pop(lb, pairs)
            if ea or eb:
                st.error(f"Census download failed: {ea or eb}. Until then, use the file upload; growth is 0% for now.")
            elif label_year(lb) <= label_year(la):
                st.error("Choose a later population table that is after the earlier one.")
            else:
                POP = Pa
                growth.update(tract_growth(Pa, Pb, label_year(la), label_year(lb), yt, geoids))
                st.caption(f"{sum(g in Pa.index for g in geoids)} of {len(geoids)} tracts found in the Census tables. "
                           f"Population {Pa.reindex(geoids).sum():,.0f} ({la}) and {Pb.reindex(geoids).sum():,.0f} ({lb}).")
        elif src.startswith("Census tract"):
            st.markdown(
                "Upload two tract population tables for the two counties (state 12, counties 033 and 113): an "
                "earlier and a later year. Files from the Census API (JSON or CSV), CSV downloads from "
                "data.census.gov, or a CSV with `GEOID,population` all work. Examples of API queries: "
                "`https://api.census.gov/data/2020/dec/pl?get=P1_001N&for=tract:*&in=state:12&in=county:033,113` "
                "(2020 Census) and "
                "`https://api.census.gov/data/2023/acs/acs5?get=B01003_001E&for=tract:*&in=state:12&in=county:033,113` "
                "(ACS 5-year). Both must use 2020 tract boundaries.")
            u1, u2 = st.columns(2)
            f_a = u1.file_uploader("Earlier year (base population)", type=["csv", "json"], key="pop_a")
            f_b = u2.file_uploader("Later year", type=["csv", "json"], key="pop_b")
            y1, y2, y3, y4 = st.columns(4)
            yr_a = y1.number_input("Earlier year", 2000, 2100, 2020, 1)
            yr_b = y2.number_input("Later year", 2000, 2100, 2023, 1)
            yr_t = y3.number_input("Project demand to year", 2000, 2100, 2030, 1)
            gX = y4.number_input("Growth, trip ends outside the two counties (%)", -50.0, 200.0, 0.0, 1.0) / 100
            if f_a is not None:
                try:
                    POP = read_census_pop(f_a)
                    if f_b is not None:
                        Pb = read_census_pop(f_b)
                        if yr_b <= yr_a:
                            st.error("The later year must be after the earlier year.")
                        else:
                            # constant annual rate per tract between the two files, carried from the earlier year to the target year
                            k = (yr_t - yr_a) / (yr_b - yr_a)
                            both = POP.index.intersection(Pb.index)
                            ok = [g for g in both if POP[g] > 0 and Pb[g] > 0]
                            for g in ok:
                                if g in growth:
                                    growth[g] = float((Pb[g] / POP[g]) ** k - 1)
                            miss = [g for g in geoids if g not in ok]
                            st.caption(f"{len(geoids) - len(miss)} of {len(geoids)} tracts matched. Each tract grows at "
                                       f"its own {yr_a}–{yr_b} annual rate, carried to {yr_t}. Tracts not matched "
                                       f"(or with zero population) keep 0% growth: {len(miss)}.")
                    else:
                        st.caption("Population loaded. Add the later year to derive growth; growth is 0% until then.")
                except Exception as err:
                    st.error(f"Could not read the file: {err}")
                    POP = None
            else:
                st.info("No population files uploaded yet, so demand is at its calibrated level (0% growth).")
        else:
            cc = st.columns(3)
            gE = cc[0].number_input("Growth, Escambia tracts (%)", -50.0, 200.0, 0.0, 1.0) / 100
            gS = cc[1].number_input("Growth, Santa Rosa tracts (%)", -50.0, 200.0, 0.0, 1.0) / 100
            gX = cc[2].number_input("Growth, trip ends outside the two counties (%)", -50.0, 200.0, 0.0, 1.0) / 100
            growth = {gid: (gE if gid.startswith("12033") else gS) for gid in geoids}
        fac = cm.tract_factors(TRACT_SHARE, growth, gX)
        mks = MK.scaled(fac)
        w = MK.qhat
        f_arr = np.vectorize(lambda i: fac.get(int(i), 1.0) if i >= 0 else 1.0)(MK.gid)
        N_eq = float((w * f_arr * MK.days[:, None]).sum() / (w * MK.days[:, None]).sum())

        @st.cache_data(show_spinner="Solving the optimal toll for this growth scenario …", max_entries=24)
        def scen_toll(key, sc_, _mks):
            t_, B_, _ = _mks.best_toll(sc_, 1.0, None, step=0.5)
            return t_, B_

        fkey = (mkey, sc_m, round(gX, 4), tuple(sorted((k, round(v, 4)) for k, v in growth.items())))
        tau_opt, B_opt = scen_toll(fkey, sc_m, mks)
        thm = R[sc_m]["thresholds"]
        c = st.columns(4)
        c[0].metric("Demand level N", f"{N_eq:.3f}")
        c[1].metric("Optimal toll", f"${tau_opt:.2f}", f"{(tau_opt - R[sc_m]['base']['toll']) + 0.0:+.2f} vs today".replace("-0.00", "+0.00"),
                    delta_color="off")
        c[2].metric("Annual gain", money(B_opt))
        dec = []
        for k in cm.AUTH:
            tk = thm[k]
            if not np.isfinite(tk):
                dec.append(f"{cm.AUTH_NAME[k]}: never")
            elif N_eq >= tk:
                dec.append(f"{cm.AUTH_NAME[k]}: toll now")
            else:
                yrs_ = np.log(tk / N_eq) / params.eta if params.eta > 0 else np.inf
                dec.append(f"{cm.AUTH_NAME[k]}: wait until N = {tk:.3f}" + (f" (about {yrs_txt(yrs_)} at the mean growth)" if np.isfinite(yrs_) else ""))
        c[3].metric("Decision", "toll now" if dec[0].endswith("toll now") else ("never" if dec[0].endswith("never") else "wait"))
        st.caption("Decision by decision-maker: " + "; ".join(dec) + ". The thresholds are those of the "
                   "corridor-wide analysis; the scenario is placed on that scale by its demand-weighted growth.")
        tout = cm.tract_outcomes(mks, tau_opt, TRACT_SHARE)
        VARS = {"Market trips per day (no toll)": ("q0", "Blues", "trips/day"),
                f"Share using {BR} (no toll)": ("share_route2", "Blues", "share"),
                f"Trips moved to {ALT} per day": ("moved_to_route1", "Oranges", "trips/day"),
                "Trips not made per day": ("not_made", "Oranges", "trips/day"),
                "Tolls paid per day ($)": ("toll_paid", "Oranges", "$/day"),
                "Change in consumer surplus per day ($)": ("dCS", "Reds_r", "$/day"),
                "Change in consumer surplus per trip ($)": ("dCS_per_trip", "Reds_r", "$/trip"),
                "Assumed growth (%)": ("growth_pct", "RdBu", "%")}
        tout["growth_pct"] = tout.geoid.map(lambda gid: 100 * growth.get(gid, 0.0))
        if POP is not None:
            tout["pop"] = tout.geoid.map(POP)
            VARS["Population (earlier year)"] = ("pop", "Greys", "residents")
            tout["toll_per_1000"] = 1000 * tout.toll_paid / tout["pop"]
            tout["dCS_per_1000"] = 1000 * tout.dCS / tout["pop"]
            VARS["Tolls paid per day per 1,000 residents ($)"] = ("toll_per_1000", "Oranges", "$/day")
            VARS["Change in consumer surplus per day per 1,000 residents ($)"] = ("dCS_per_1000", "Reds_r", "$/day")
        cA, cB = st.columns([3, 1])
        var = cA.selectbox("Show on the map", list(VARS))
        basemap = cB.selectbox("Background", ["Street map", "Outline only"])
        col_, scale, unit = VARS[var]
        allg = pd.DataFrame({"geoid": geoids}).merge(tout, on="geoid", how="left")
        names = {f["properties"]["GEOID"]: f"{f['properties']['NAMELSAD']}, {f['properties']['NAMELSADCO']}" for f in TRACTS["features"]}
        allg["name"] = allg.geoid.map(names)
        z = allg[col_]
        if basemap == "Street map":
            fig = street_map(TRACTS, allg.geoid, z, allg.name.fillna(allg.geoid), scale, unit, centered=(col_ == "growth_pct"))
        else:
            fig = tract_map(TRACTS, allg.geoid, z, allg.name, scale, unit, centered=(col_ == "growth_pct"))
        chart(st, fig, "tractmap")
        st.caption(f"{var} by 2020 census tract, at the optimal toll of ${tau_opt:.2f} ({cm.SC_NAME[sc_m].lower()}). "
                   "Trips with one end outside the two counties are counted at their end inside them. Tracts with few "
                   "sampled trips have uncertain values." + (" Basemap © OpenStreetMap contributors, © CARTO." if basemap == "Street map" else ""))
        show = allg[["geoid", "name", "growth_pct", "q0", "share_route2", "moved_to_route1", "not_made", "toll_paid", "dCS"]].rename(
            columns={"geoid": "GEOID", "name": "Tract", "growth_pct": "Growth (%)", "q0": "Trips/day (no toll)",
                     "share_route2": f"Share via {BR}", "moved_to_route1": f"Moved to {ALT}/day", "not_made": "Not made/day",
                     "toll_paid": "Tolls paid ($/day)", "dCS": "Δ consumer surplus ($/day)"})
        st.dataframe(show.sort_values("Trips/day (no toll)", ascending=False).round(3), hide_index=True, width="stretch", height=320)
        st.download_button("⬇ Tract results (CSV)", csv_bytes(show), "tract_results.csv", "text/csv")
    elif SEARCH:
        G_ = SEARCH_GEO or {}
        h1, h2 = G_.get("toll"), G_.get("free")
        if not (h1 and h2):
            st.info("Search a tolled and an untolled bridge in the box at the top of the page.")
        else:
            st.markdown(f"**The corridor.** {ALT} (tolled, ${tau1:.2f}) and {BR} (untolled). Lines show the bridges "
                        "as mapped in OpenStreetMap and the fastest route of the typical trip through each bridge.")
            lines, pts = [], []
            for k_, hit, col in (("toll", h1, VERM), ("free", h2, BLUE)):
                for run in geo.line_coords(hit.get("geometry") or {}):
                    if len(run) > 1:
                        lines.append((run, col, hit["name"]))
                rt = G_["routes"].get(k_)
                if rt:
                    lines.append((rt["line"], col, f"Route via {hit['name']}: {rt['km']:.1f} km, {rt['minutes']:.0f} min"))
            pts = [(h1["lon"], h1["lat"], f"{ALT} (toll ${tau1:.2f})", VERM), (h2["lon"], h2["lat"], f"{BR} (no toll)", BLUE)]
            for k_, nm in (("orig", "Origin"), ("dest", "Destination")):
                if G_.get(k_):
                    pts.append((G_[k_]["lon"], G_[k_]["lat"], nm, K))
            allc = np.array([p_[:2] for p_ in pts] + [c for ln in lines for c in ln[0]], float)
            west, south = allc.min(0); east, north = allc.max(0)
            span = max(east - west, north - south, 0.02)
            ctr = dict(lon=float((west + east) / 2), lat=float((south + north) / 2))
            zoom_ = float(np.clip(np.log2(360 / span) - 0.8, 4, 13))
            cfig = go.Figure()
            for crd, col, nm in lines:
                crd = np.asarray(crd, float)
                cfig.add_trace(go.Scattermap(lon=crd[:, 0], lat=crd[:, 1], mode="lines", line=dict(width=4, color=col),
                                             name=nm, hoverinfo="name", showlegend=False))
            for lo, la, nm, col in pts:
                cfig.add_trace(go.Scattermap(lon=[lo], lat=[la], mode="markers+text", text=[nm], textposition="top center",
                                             marker=dict(size=14, color=col), textfont=dict(size=13, color="#000000"),
                                             hoverinfo="text", showlegend=False))
            cfig.update_layout(map=dict(style="carto-positron", center=ctr, zoom=zoom_), height=480,
                               margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF", font=FONT)
            chart(st, cfig, "searchmap")
            st.caption("Bridges and places: OpenStreetMap (Nominatim). Routes: OSRM. "
                       "Basemap © OpenStreetMap contributors, © CARTO.")

            st.markdown("**Optimal toll from census tract population.** Tracts within the chosen distance of either "
                        "bridge are taken from the Census Bureau. Corridor demand is assumed to grow with their "
                        "population (population-weighted mean growth); the toll and the decision are then optimized "
                        "for that demand.")
            c1, c2 = st.columns(2)
            sc_m = c1.selectbox("Objective", [2, 1], format_func=lambda s_: cm.SC_NAME[s_], key="sc_maps")
            rad = c2.slider("Tracts within (km of either bridge)", 2, 60, 15, 1)
            la, lb, yt = census_growth_inputs("srch")
            bpts = [bridge_point(h1), bridge_point(h2)]
            dlat = rad / 111.0
            dlon = rad / (111.0 * np.cos(np.radians(np.mean([b_[1] for b_ in bpts]))))
            box = (round(min(b_[0] for b_ in bpts) - dlon, 4), round(min(b_[1] for b_ in bpts) - dlat, 4),
                   round(max(b_[0] for b_ in bpts) + dlon, 4), round(max(b_[1] for b_ in bpts) + dlat, 4))
            sep_km = geo.haversine_km(bpts[0], bpts[1])
            if sep_km > 80:
                TG, err = None, (f"the two bridges are {sep_km:.0f} km apart; the census step is limited to bridges "
                                 "within 80 km of each other, which is also the range in which they can compete")
            else:
                TG, err = census_tracts(box)
            if err:
                st.error(f"Census tract boundaries could not be loaded ({err}).")
            else:
                def _cen(f):
                    rings = geo.line_coords(f["geometry"])
                    ring = np.asarray(max(rings, key=len), float)
                    return ring[:, 0].mean(), ring[:, 1].mean()
                keep = []
                for f in TG["features"]:
                    cx, cy = _cen(f)
                    if min(geo.haversine_km((cx, cy), b_) for b_ in bpts) <= rad:
                        keep.append(f)
                TGk = dict(type="FeatureCollection", features=keep)
                gids = [f["properties"]["GEOID"] for f in keep]
                pairs = tuple(sorted({(g[:2], g[2:5]) for g in gids}))
                Pa, ea = census_pop(la, pairs)
                Pb, eb = census_pop(lb, pairs)
                if ea or eb:
                    st.error(f"Census population could not be loaded ({ea or eb}).")
                elif label_year(lb) <= label_year(la):
                    st.error("Choose a later population table that is after the earlier one.")
                else:
                    gr = tract_growth(Pa, Pb, label_year(la), label_year(lb), yt, gids)
                    w_ = pd.Series({g: Pa.get(g, 0.0) for g in gr})
                    N_s = float((w_ * (1 + pd.Series(gr))).sum() / w_.sum()) if w_.sum() > 0 else 1.0

                    @st.cache_data(show_spinner="Solving the optimal toll …", max_entries=48)
                    def toll_at(key, sc_, N_):
                        t_, B_, _ = MK.best_toll(sc_, N_, None, step=0.5)
                        return t_, B_

                    t_s, B_s = toll_at((mkey, DATA_KEY), sc_m, round(N_s, 4))
                    thm = R[sc_m]["thresholds"]
                    c = st.columns(4)
                    c[0].metric("Tracts", f"{len(gr)}")
                    c[1].metric(f"Demand level N ({yt})", f"{N_s:.3f}")
                    c[2].metric("Optimal toll", f"${t_s:.2f}", help=f"On {BR}")
                    c[3].metric("Annual gain", money(B_s))
                    dec = []
                    for k in cm.AUTH:
                        tk = thm[k]
                        if not np.isfinite(tk):
                            dec.append(f"{cm.AUTH_NAME[k]}: never")
                        elif N_s >= tk:
                            dec.append(f"{cm.AUTH_NAME[k]}: toll now")
                        else:
                            dec.append(f"{cm.AUTH_NAME[k]}: wait until N = {tk:.3f}")
                    st.caption("Decision by decision-maker: " + "; ".join(dec) + f". N = 1 is the traffic entered for {BASE}.")
                    tt = pd.DataFrame({"geoid": gids})
                    tt["name"] = [f["properties"]["NAMELSAD"] for f in keep]
                    tt["pop_a"] = tt.geoid.map(Pa)
                    tt["pop_b"] = tt.geoid.map(Pb)
                    tt["growth_pct"] = tt.geoid.map(lambda g: 100 * gr[g] if g in gr else np.nan)
                    var = st.selectbox("Show on the map", [f"Growth to {yt} (%)", f"Population ({la})", f"Population ({lb})"])
                    col_, scl, unit = {f"Growth to {yt} (%)": ("growth_pct", "RdBu", "%"),
                                       f"Population ({la})": ("pop_a", "Greys", "residents"),
                                       f"Population ({lb})": ("pop_b", "Greys", "residents")}[var]
                    fig = street_map(TGk, tt.geoid, tt[col_], tt.name.fillna(tt.geoid), scl, unit,
                                     centered=(col_ == "growth_pct"),
                                     pts=[(h1["lon"], h1["lat"], ALT, VERM), (h2["lon"], h2["lat"], BR, BLUE)],
                                     lines=[ln for ln in lines], center=ctr, zoom=max(zoom_ - 0.6, 4))
                    chart(st, fig, "searchtracts")
                    st.caption(f"2020 census tracts within {rad} km of either bridge (TIGERweb); population from the "
                               f"Census API. Basemap © OpenStreetMap contributors, © CARTO.")
                    show = tt.rename(columns={"geoid": "GEOID", "name": "Tract", "pop_a": f"Population {la}",
                                              "pop_b": f"Population {lb}", "growth_pct": f"Growth to {yt} (%)"})
                    st.dataframe(show.round(2), hide_index=True, width="stretch", height=300)
                    st.download_button("⬇ Tract table (CSV)", csv_bytes(show), "tracts_corridor.csv", "text/csv")
    else:
        st.write(f"Upload a zone map and daily trips by zone for {BR} and {ALT}. Each zone's travelers respond like "
                 "the corridor's average traveler on the same route (assumption).")
        gj = st.file_uploader("Zone map (GeoJSON, with an id property)", type=["geojson", "json"], key="zgeo")
        zc = st.file_uploader("Daily trips by zone (CSV: zone_id, route1_trips_per_day, route2_trips_per_day)", type="csv", key="zcsv")
        Z = None
        if gj is not None and zc is not None:
            import json as _json
            try:
                Z = _json.loads(security.check_upload(gj).getvalue().decode("utf-8"))
                zt = security.cap_rows(pd.read_csv(security.check_upload(zc), dtype={"zone_id": str}))
            except Exception as err:
                st.error(f"Could not read the files: {err}")
        if Z is not None:
            props = list(Z["features"][0]["properties"])
            idp = st.selectbox("Property holding the zone id", props)
            sc_m = st.selectbox("Objective", [2, 1], format_func=lambda s: cm.SC_NAME[s], key="sc_mapc")
            tau_opt = R[sc_m]["base"]["toll"]
            rr = cm.route_ratios(MK, tau_opt)
            zt["tolls_paid"] = zt.route2_trips_per_day * rr[2]["toll_per_trip"]
            zt["moved"] = zt.route2_trips_per_day * rr[2]["moved"]
            zt["dCS"] = zt.route2_trips_per_day * rr[2]["dCS_per_trip"] + zt.route1_trips_per_day * rr[1]["dCS_per_trip"]
            var = st.selectbox("Show", ["tolls_paid", "moved", "dCS"])
            lat = np.mean([np.mean(np.array(f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"][0][0])[:, 1]) for f in Z["features"]])
            lon = np.mean([np.mean(np.array(f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"][0][0])[:, 0]) for f in Z["features"]])
            fig = go.Figure(go.Choroplethmap(geojson=Z, locations=zt.zone_id, z=zt[var], featureidkey=f"properties.{idp}",
                                             colorscale="Oranges" if var != "dCS" else "Reds_r", marker_line_width=0.5,
                                             marker_opacity=0.8, colorbar=dict(tickfont=FONT)))
            fig.update_layout(map=dict(style="carto-positron", center=dict(lat=lat, lon=lon), zoom=8), height=600,
                              margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF")
            chart(st, fig, "zonemap")
            st.dataframe(zt, hide_index=True, width="stretch")
        else:
            st.info("Waiting for both files.")

# ========================================================================= tab: compare runs
with tabs[5]:
    st.write("Save the results of the current inputs, change any input in the sidebar and save again. Saved runs are "
             "listed side by side.")
    c1, c2 = st.columns([3, 1])
    run_name = c1.text_input("Name of this run", f"Run {len(ss.get('runs', [])) // 3 + 1}")
    if c2.button("Save this run", width="stretch"):
        for sc_ in (1, 2, 3):
            res_ = R[sc_]
            row = {"Run": run_name, "Objective": cm.SC_NAME[sc_], "Corridor": BR,
                   "Horizon": f"{H} yr" if finite else "Infinite", "r": f"{100 * r:.1f}%", "Tₐ": Ta, "ε": eps,
                   "ξ ($/veh-h)": round(xi, 2), f"Toll on {ALT}": tau1, "Delay slope": slope2, "Cₚ ($M)": Cp,
                   "η": eta, "σ": sigma, "Optimal toll": f"${res_['base']['toll']:.2f}", "Annual gain": money(res_["base"]["gain"])}
            for k in cm.AUTH:
                row[f"Threshold, {cm.AUTH_NAME[k].lower()}"] = thr(res_["thresholds"][k])
                row[f"Median decision, {cm.AUTH_NAME[k].lower()}"] = yrs_txt(res_["times"][k]["median"])
            ss.setdefault("runs", []).append(row)
    runs = pd.DataFrame(ss.get("runs", []))
    if runs.empty:
        st.info("No saved runs yet.")
    else:
        st.dataframe(runs, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("⬇ Saved runs (CSV)", csv_bytes(runs), "saved_runs.csv", "text/csv")
        if c2.button("Clear saved runs"):
            ss.runs = []
            st.rerun()

# ========================================================================= tab: data
with tabs[6]:
    if CUSTOM:
        st.write(f"Hourly traffic entered for {BR} and {ALT} ({BASE}); 261 weekdays and 104 weekend days per year.")
        fig = go.Figure()
        for dt, dash in (("weekday", "solid"), ("weekend", "dash")):
            s_ = hourly[hourly.day_type == dt]
            fig.add_scatter(x=s_.hour, y=s_.bridge_veh, name=f"{BR}, {dt}", mode="lines", line=dict(color=K, dash=dash, width=2))
            fig.add_scatter(x=s_.hour, y=s_.alternative_route_veh, name=f"{ALT}, {dt}", mode="lines",
                            line=dict(color=VERM, dash="dot" if dt == "weekday" else "dashdot", width=2))
        chart(st, styled(fig, "Hour", "Flow (veh/h)"), "data_c")
    else:
        cal = cm.CAL
        st.markdown(f"""
**Trips.** INRIX Trips and Trajectories, 3–16 August 2020 (10 weekdays, 4 weekend days): 10,945 trips crossed a bridge,
of which 8,687 single-bridge trips between the west side (Pensacola, Escambia County) and the east side (Gulf Breeze
and the Santa Rosa County peninsula) form the competing market (809 via Garcon Point, 7,878 via Pensacola Bay).
Trips were expanded to the 2020 AADT of the Pensacola Bay Bridge (factor 87.62) and to FDOT's typical weekday and
weekend profiles of the Garcon Point Bridge (30.49 and 70.68).

**What the website receives.** Trip records are licensed and are not published. The model is calibrated from
{cal['groups']:,} groups of trips that share the hour, day type, direction and route and have similar route costs
(at least five trips per group; {cal['pooled_groups']} cells with fewer trips use the averages of their route, day
type and direction). Each group carries the average route lengths and times and the spread of its trips' route
preferences, so the calibration reproduces the observed hourly flows exactly. The census tract shares of each
group come from the tracts of its trips' ends.

**Calibration.** Circuity factors {cal['circuity']['Route 1']:.3f} (Garcon Point) and {cal['circuity']['Route 2']:.3f}
(Pensacola Bay); uncongested time {cal['time_intercept_min']['Route 1']:.2f} + {cal['time_slope_min_per_km']['Route 1']:.3f}·km
and {cal['time_intercept_min']['Route 2']:.2f} + {cal['time_slope_min_per_km']['Route 2']:.3f}·km minutes; delay slope of
the Pensacola Bay Bridge {1000 * cal['delay_slope_route2_min_per_vph']:.2f} min per 1,000 veh/h (standard error
{cal['delay_slope_se_min_per_1000vph']:.2f}), estimated with hour-by-day-type fixed effects.

**Demand process.** Pensacola Bay Bridge AADT, FDOT site 580261: 2013–2018 from the Florida-Alabama TPO (2020),
2020 from FDOT (56,000), 2021–2025 from the FDOT historical AADT service. Drift and volatility from undisturbed years;
jumps from Hurricanes Ivan (2004) and Sally (2020).

**Census tracts.** U.S. Census Bureau 2020 cartographic boundary file (1:500,000), Escambia and Santa Rosa counties.
""")
        fig = go.Figure()
        for dt, dash in (("weekday", "solid"), ("weekend", "dash")):
            s_ = HOURLY[HOURLY.day_type == dt]
            fig.add_scatter(x=s_.hour, y=s_.pensacola_bay_veh, name=f"Pensacola Bay, {dt}", mode="lines", line=dict(color=K, dash=dash, width=2))
            fig.add_scatter(x=s_.hour, y=s_.garcon_point_veh, name=f"Garcon Point, {dt}", mode="lines",
                            line=dict(color=VERM, dash="dot" if dt == "weekday" else "dashdot", width=2))
        fig.update_xaxes(range=[0, 23], dtick=3)
        st.markdown("**Expanded market flow by hour**")
        chart(st, styled(fig, "Hour", "Flow (veh/h)"), "data")
        st.markdown("""
**Sources**
- FDOT, Pensacola Bay Bridge updates and FAQ: <https://fdot.gov/info/PensacolaBay>
- FDOT Enterprise Toll Operations, FY 2021 Toll Operations Annual Report: <https://floridasturnpike.com/wp-content/uploads/2022/01/04_Department-operated-Facilities.pdf>
- FDOT toll rates, effective September 28, 2025: <https://floridasturnpike.com/wp-content/uploads/2025/09/Panhandle-9-2025.pdf>
- USDOT (2024), Benefit-Cost Analysis Guidance for Discretionary Grant Programs (2025 update)
- U.S. Census Bureau, 2020 cartographic boundary files
""")

# ========================================================================= tab: model
with tabs[7]:
    st.markdown(r"""
The dashboard runs `analysis/bridge_model.py`, the code of the manuscript's numerical results.

**Within-year market.** For every hour, day type and direction, trips choose the cheaper bridge. The cost of route $p$ is
$\Lambda_p = \xi\,[T^0_p + \ell^B_p t_{m,p} V_p] + C_v \ell_p + \tau_p$, demand is $q = \bar q(N)\,e^{-\omega\mu}$ and routes
satisfy Wardrop's user equilibrium. The equilibrium is solved exactly: ordered by their route-cost difference, travelers
split at one point, and each bridge's flow follows from the Lambert W function.

**Objectives.** Scenario 1: $R_1 + R_2 - \Phi^C - c_{4,1}\sum V_1$ (one operator of both bridges). Scenario 2: consumer
surplus $\sum q/\omega$ plus toll revenue minus costs. Scenario 3: users' and agency costs with demand fixed. The annual
gain from tolling is $B(N) = \max_\tau G(\tau;N) - G(0;N)$.

**Demand.** $dN_t/N_t = \eta\,dt + \sigma\,dw_t + d(\sum U_i)$, with jumps at rate $\lambda_J$.

**Decision.** The toll is decided the first time demand reaches a threshold. The value of tolling at demand $N$ is
$F(N) = \mathrm{E}[\int_\Delta^\infty B(N_s)e^{-\rho s}ds] - C_P$. Thresholds are computed numerically from the computed
$B(N)$ on a monthly demand lattice for time-consistent, naïve and sophisticated authorities (new administrations arrive at
rate $1/T_a$ and discount later payoffs by $\varepsilon$); closed forms with $B(N) \approx \beta_0 + \beta_1\sqrt N + \beta_2 N$
are also shown. The finite horizon is solved by backward induction with yearly decisions.

**Census tract map (dashboard only).** Each group of trips is divided among the tracts of its trips' ends. A growth
scenario multiplies each group's potential demand by the mean growth of its ends; background traffic in each hour grows
with the hour's mean factor. With census population files, each tract grows at its own annual rate between the
two years, carried to the target year (constant-rate assumption). The equilibrium and the optimal toll are
re-computed for the scaled market; the timing decision compares the scenario's demand-weighted level with the
thresholds of the corridor-wide analysis.

**References.** Beckmann et al. (1956); Wardrop (1952); Corless et al. (1996); Li and Guo (2017), *Papers in Regional
Science* 96(1), 163–190; Guo et al. (2018), *Transportation Research Part B* 118, 172–192; Guo et al. (2023),
*Transportation Research Part B* 175, 102800; Laibson (1997); Harris and Laibson (2013); Hirschman et al. (1995);
Nakamura and Kockelman (2002); USDOT (2024).
""")
