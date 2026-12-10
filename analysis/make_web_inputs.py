"""Builds the dashboard's input files from the licensed INRIX trips (run once by the project team).

Trips are not published. The dashboard receives groups of at least five trips that share the hour, day type,
direction and observed route and are adjacent in their route-cost difference, with the averages of the quantities
the calibration needs (route lengths and times in km and hours). Calibration from these groups follows exactly
the same steps as the analysis (bridge_model.Market), so any value of time, operating cost or demand sensitivity
can be used on the website.

Outputs (written to ../data/ of the dashboard, or to the folder given as the first argument):
  market_groups.csv   one row per group
  cells.csv           total bridge volumes per hour, day type and direction (for background traffic)
  group_tracts.csv    share of each group's trip ends in each census tract (2020 tracts)
  tracts.geojson      boundaries of the 2020 census tracts of Escambia and Santa Rosa counties
  calibration.json    route models, circuity factors and the estimated delay slope
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bridge_model as bm
import cases as cs

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)
GROUP = 5
TRACT_GEO = Path(__file__).parent / "data" / "fl_tract_2020.json"  # U.S. Census Bureau 2020 cartographic boundary file
#                                                                   (census tracts, Florida, 1:500,000) as GeoJSON
COUNTIES = ("033", "113")                                         # Escambia, Santa Rosa

p = cs.base_params()
mk = cs.market(p)
rm = mk.rm
s = mk.sel.copy()
T = lambda r, km: (rm.a[r] + rm.b[r] * km) / 60.0                 # uncongested time, hours
s["d1m"], s["d2m"] = rm.k["Route 1"] * s.via1, rm.k["Route 2"] * s.via2
s["T1m"], s["T2m"] = T("Route 1", s.d1m), T("Route 2", s.d2m)
s["Tobs"] = [T(r, d) for r, d in zip(s.Route, s.dist_km)]
s["dobs"] = s.dist_km
s["route"] = np.where(s.Route == "Route 1", 1, 2)
s["s0"] = s.A1 - s.A2
# sign of the modelled cost difference in the trip's hour and direction (calibration step of bm.Market): groups
# never mix trips of different sign, so averaging keeps the calibrated route preferences of the base case
on1 = (s.Route == "Route 1").to_numpy()
cell = s.cell.to_numpy()
w1, w2 = s.vph.to_numpy() * on1, s.vph.to_numpy() * (~on1)
mD1 = np.sum(mk.D1obs[cell] * w1) / w1.sum(); mD2 = np.sum(mk.D2obs[cell] * w2) / w2.sum()
cong_obs = np.where(on1, mk.D1obs[cell] - mD1, mk.D2obs[cell] - mD2)
cong_alt = np.where(on1, mk.D2obs[cell] - mD2, mk.D1obs[cell] - mD1)
s["sign"] = np.where(s.delta.to_numpy() + cong_alt - cong_obs < 0, -1, 1)


def tract(gid, status):
    g = str(gid).split(".")[0]
    return g if status == "Internal" and g[:5] in tuple("12" + c for c in COUNTIES) else "external"


s["t_o"] = [tract(a, b) for a, b in zip(s.OriginTractID, s.OriginMatchStatus)]
s["t_d"] = [tract(a, b) for a, b in zip(s.DestinationTractID, s.DestinationMatchStatus)]

rows, trows = [], []
gid = 0
for (c, r, sg), g in s.groupby(["cell", "route", "sign"]):
    g = g.sort_values("s0", kind="stable")
    n = len(g)
    k = max(1, n // GROUP)
    bounds = np.linspace(0, n, k + 1).round().astype(int)       # k groups of at least GROUP trips (if n >= GROUP)
    for a, b in zip(bounds[:-1], bounds[1:]):
        h = g.iloc[a:b]
        w = h.vph.to_numpy()
        avg = lambda col: float(np.average(h[col], weights=w))
        rows.append(dict(group=gid, cell=int(c), day_type=h.day_type.iloc[0], hour=int(h.hour.iloc[0]),
                         south=int(h.south.iloc[0]), route=int(r), sign=int(sg), trips=int(len(h)), vph=float(w.sum()),
                         T1m=avg("T1m"), T2m=avg("T2m"), d1m=avg("d1m"), d2m=avg("d2m"), Tobs=avg("Tobs"),
                         dobs=avg("dobs")))
        ends = pd.concat([pd.DataFrame({"geoid": h.t_o, "w": w / 2}), pd.DataFrame({"geoid": h.t_d, "w": w / 2})])
        sh = ends.groupby("geoid").w.sum() / w.sum()
        for t_, v in sh.items():
            trows.append(dict(group=gid, geoid=t_, share=round(float(v), 6)))
        gid += 1
G = pd.DataFrame(rows)
# Cells with fewer than GROUP trips on a route: replace their averages by the route's average over all hours of the
# same day type and direction, so that no published row describes fewer than GROUP trips.
small = G.trips < GROUP
cols = ["T1m", "T2m", "d1m", "d2m", "Tobs", "dobs"]
for (dt, so, r, sg), idx in G[small].groupby(["day_type", "south", "route", "sign"]).groups.items():
    pool = s[(s.day_type == dt) & (s.south == so) & (s.route == r) & (s.sign == sg)]
    for col in cols:
        G.loc[idx, col] = float(np.average(pool[col], weights=pool.vph))
G["pooled"] = small.astype(int)
TR = pd.DataFrame(trows)
TR = TR[~TR.group.isin(G.group[small])]
extra = []
for (dt, so, r, sg), sub in G[small].groupby(["day_type", "south", "route", "sign"]):
    pool = s[(s.day_type == dt) & (s.south == so) & (s.route == r) & (s.sign == sg)]
    ends = pd.concat([pd.DataFrame({"geoid": pool.t_o, "w": pool.vph / 2}), pd.DataFrame({"geoid": pool.t_d, "w": pool.vph / 2})])
    sh = ends.groupby("geoid").w.sum() / pool.vph.sum()
    for g_ in sub.group:
        extra += [dict(group=int(g_), geoid=t_, share=round(float(v), 6)) for t_, v in sh.items()]
trows = pd.concat([TR, pd.DataFrame(extra)]).sort_values(["group", "geoid"]).to_dict("records")
G.to_csv(OUT / "market_groups.csv", index=False, float_format="%.6f")
pd.DataFrame(trows).to_csv(OUT / "group_tracts.csv", index=False)

# cell totals: all bridge traffic by hour, day type and direction (expanded veh/h)
cells = mk.cells.copy()
cells["total_route1"] = mk.mk1 + mk.bg1
cells["total_route2"] = mk.mk2 + mk.bg2
cells.to_csv(OUT / "cells.csv", index=False, float_format="%.6f")

cal = dict(circuity={k: float(v) for k, v in rm.k.items()}, time_intercept_min={k: float(v) for k, v in rm.a.items()},
           time_slope_min_per_km={k: float(v) for k, v in rm.b.items()},
           delay_slope_route2_min_per_vph=float(mk.slope2), delay_slope_route1_min_per_vph=float(p.slope1),
           delay_slope_se_min_per_1000vph=float(mk.delay["se_cluster"]), groups=int(len(G)), trips=int(G.trips.sum()),
           min_group_size=int(G.trips.min()), pooled_groups=int(G.pooled.sum()), source="INRIX Trips, 3-16 August 2020, expanded with the project factors")
(OUT / "calibration.json").write_text(json.dumps(cal, indent=2))

geo = json.loads(TRACT_GEO.read_text())
feats = [f for f in geo["features"] if f["properties"]["COUNTYFP"] in COUNTIES]
for f in feats:
    f["properties"] = {k: f["properties"][k] for k in ("GEOID", "NAMELSAD", "NAMELSADCO", "ALAND")}
    f["id"] = f["properties"]["GEOID"]
(OUT / "tracts.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
print(f"{len(G)} groups from {G.trips.sum()} trips (min size {G.trips.min()}), {len(feats)} tracts -> {OUT}")
