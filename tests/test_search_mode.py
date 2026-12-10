"""Edge-case tests for the bridge-pair search mode (no network: the web services are replaced by stand-ins).

Run:  python tests/test_search_mode.py
Each case sets up what the services return and the user's inputs, runs the whole app headless and fails if the
app raises an exception.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import geo_services as geo  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

TR = json.load(open(os.path.join(ROOT, "data", "tracts.geojson")))
LINE = lambda lon, lat, d=0.02: dict(type="LineString", coordinates=[[lon - d, lat + d], [lon, lat], [lon + d, lat - d]])
BR = lambda name, lon, lat, geom="line": dict(
    name=name, label=f"{name}, Test County, Florida", lat=lat, lon=lon, kind="man_made/bridge", bridge=True,
    geometry=(LINE(lon, lat) if geom == "line" else None if geom == "none" else
              dict(type="Point", coordinates=[lon, lat]) if geom == "point" else
              dict(type="Polygon", coordinates=[[[lon, lat], [lon + .01, lat], [lon + .01, lat + .01], [lon, lat]]]) if geom == "polygon" else
              dict(type="MultiLineString", coordinates=[LINE(lon, lat)["coordinates"], LINE(lon + .001, lat)["coordinates"]])),
    tags={})
PLACE = lambda name, lon, lat: dict(name=name, label=name, lat=lat, lon=lon, kind="place/city", bridge=False, geometry=None, tags={})


def install(search=None, route=None, tracts=None, pop=None):
    def s_(q, limit=8):
        if search == "error":
            raise geo.ServiceError("search service down")
        return search(q) if callable(search) else []
    def r_(pts):
        if route == "error":
            raise geo.ServiceError("no driving route found")
        if callable(route):
            return route(pts)
        km = sum(geo.haversine_km(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) * 1.3
        return dict(km=km, minutes=km / 0.8, line=[list(p) for p in pts])
    def t_(w, s, e, n):
        if tracts == "error":
            raise geo.ServiceError("no census tracts returned for this area")
        return tracts if tracts is not None else TR
    def p_(year, ds, pairs):
        if pop == "error":
            raise geo.ServiceError("the Census API needs a key")
        base = {f["properties"]["GEOID"]: 3000 + (int(f["properties"]["GEOID"][-4:]) % 3000) for f in TR["features"]}
        if pop == "zeros":
            base = {k: 0 for k in base}
        return pd.Series({k: v * (1 + 0.01 * (year - 2020)) for k, v in base.items()})
    geo.search, geo.route, geo.tracts_in_box, geo.population = s_, r_, t_, p_


def run_case(name, setup, inputs=None, numbers=None):
    install(**setup)
    import streamlit as st
    st.cache_data.clear()          # each case starts with empty caches, as a fresh visitor would
    t = time.time()
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=900).run()
    [x for x in at.radio if x.label == "Which bridges?"][0].set_value("🔍 Search any tolled and untolled bridge").run()
    for key, val in (inputs or {}).items():
        [w for w in at.text_input if w.key == key][0].set_value(val)
    if inputs:
        at.run()
    for label, val in (numbers or {}).items():
        for n in at.number_input:
            if n.label.startswith(label):
                n.set_value(val)
    if numbers:
        at.run()
    exc = [e.value for e in at.exception]
    status = "ok" if not exc else "FAIL"
    print(f"[{status}] {name} ({time.time() - t:.0f} s)" + ("" if not exc else f": {exc[0][:300]}"))
    return not exc


GARCON, PBB = BR("Garcon Point Bridge", -87.0908, 30.4214), BR("Pensacola Bay Bridge", -87.1856, 30.3960)
ORIG, DEST = PLACE("Pensacola", -87.215, 30.41), PLACE("Gulf Breeze", -87.164, 30.357)
def pick(mapping):
    def f(q):
        for k, v in mapping.items():
            if k in q:
                return v if isinstance(v, list) else [v]
        return []
    return f

STD = {"Garcon": GARCON, "Pensacola Bay": PBB, "Pensacola, ": ORIG, "Gulf Breeze": DEST}
CASES = [
    ("default pair", dict(search=pick(STD)), None, None),
    ("search service down", dict(search="error"), None, None),
    ("no matches for either bridge", dict(search=pick({})), {"q_toll": "Nowhere Bridge", "q_free": "Nothing Bridge"}, None),
    ("both bridges mapped as points, no trip", dict(search=pick({"A": BR("A Bridge", -82.0, 27.9, "none"), "B": BR("B Bridge", -82.1, 27.9, "none")})),
     {"q_toll": "A", "q_free": "B"}, None),
    ("bridges mapped as polygons", dict(search=pick({"A": BR("A Bridge", -82.0, 27.9, "polygon"), "B": BR("B Bridge", -82.1, 27.9, "polygon")})),
     {"q_toll": "A", "q_free": "B"}, None),
    ("bridges as multi-lines", dict(search=pick({"A": BR("A Bridge", -82.0, 27.9, "multi"), "B": BR("B Bridge", -82.1, 27.9, "multi")})),
     {"q_toll": "A", "q_free": "B"}, None),
    ("same bridge for both", dict(search=pick({"Same": GARCON})), {"q_toll": "Same", "q_free": "Same"}, None),
    ("routing down", dict(search=pick(STD), route="error"), None, None),
    ("very short routes", dict(search=pick(STD), route=lambda p: dict(km=0.001, minutes=0.001, line=[list(x) for x in p])), None, None),
    ("very long routes", dict(search=pick(STD), route=lambda p: dict(km=5000, minutes=4000, line=[list(x) for x in p])), None, None),
    ("zero traffic on the tolled bridge", dict(search=pick(STD)), None, {"Daily traffic (AADT), Garcon": 0}),
    ("zero traffic on the untolled bridge", dict(search=pick(STD)), None, {"Daily traffic (AADT), Pensacola Bay": 0}),
    ("zero traffic on both", dict(search=pick(STD)), None, {"Daily traffic (AADT), Garcon": 0, "Daily traffic (AADT), Pensacola Bay": 0}),
    ("zero toll", dict(search=pick(STD)), None, {"Toll on Garcon": 0.0}),
    ("high toll and traffic", dict(search=pick(STD)), None, {"Toll on Garcon": 45.0, "Daily traffic (AADT), Pensacola Bay": 400000}),
    ("bridges 900 km apart", dict(search=pick({"A": BR("A Bridge", -80.2, 25.8), "B": BR("B Bridge", -87.2, 30.4)})), {"q_toll": "A", "q_free": "B"}, None),
    ("census tracts unavailable", dict(search=pick(STD), tracts="error"), None, None),
    ("census population unavailable", dict(search=pick(STD), pop="error"), None, None),
    ("census population all zero", dict(search=pick(STD), pop="zeros"), None, None),
    ("no tracts near the bridges", dict(search=pick(STD), tracts=dict(type="FeatureCollection", features=[])), None, None),
]

if __name__ == "__main__":
    only = sys.argv[1:]
    results = [run_case(*c) for c in CASES if not only or any(o in c[0] for o in only)]
    print(f"\n{sum(results)} of {len(results)} cases passed")
    sys.exit(0 if all(results) else 1)
