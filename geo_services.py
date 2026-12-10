"""Public web services used by the dashboard (called from the website's server).

- Place and bridge search: OpenStreetMap Nominatim (https://nominatim.openstreetmap.org), at most one request a
  second, identified by a User-Agent as the usage policy asks; results are cached by the app.
- Driving routes: OSRM demo server (https://router.project-osrm.org), car profile.
- Census tract boundaries: U.S. Census Bureau TIGERweb, Census2020/Tracts_Blocks layer 0 (2020 tracts).
- Tract population: U.S. Census Bureau API (2020 Census P.L. 94-171, P1_001N; ACS 5-year, B01003_001E).

Every function raises ServiceError with a short message when a service cannot be reached or returns nothing,
so the app can fall back to typed inputs.
"""
import json
import math
import threading
import time
import urllib.parse
import urllib.request

import pandas as pd

UA = "bridge-toll-dashboard/1.0 (+https://github.com/OnindoAkashShuvro/Bridge-Toll-Dashboard)"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
OSRM = "https://router.project-osrm.org/route/v1/driving/"
TIGER_TRACTS = "https://tigerweb.geo.census.gov/arcgis/rest/services/Census2020/Tracts_Blocks/MapServer/0/query"
CENSUS = "https://api.census.gov/data"

_lock = threading.Lock()
_last = [0.0]


class ServiceError(RuntimeError):
    pass


def _get(url, params, timeout=25, polite=False):
    q = url + ("?" + urllib.parse.urlencode(params, safe=",:*") if params else "")
    if polite:                                   # Nominatim: no more than one request per second
        with _lock:
            wait = 1.05 - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
    req = urllib.request.Request(q, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(30_000_000)
    except Exception as err:
        raise ServiceError(f"{urllib.parse.urlparse(url).netloc} could not be reached ({type(err).__name__})")
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        text = raw[:2000].decode("utf-8", "replace")
        if "Missing Key" in text or "Invalid Key" in text:
            raise ServiceError("the Census API needs a key: add CENSUS_API_KEY to the app's secrets "
                               "(free from api.census.gov/data/key_signup.html)")
        snippet = " ".join(raw[:300].decode("utf-8", "replace").split())
        snippet = snippet.replace("<", "‹").replace(">", "›")
        raise ServiceError(f"{urllib.parse.urlparse(url).netloc} returned an unreadable answer: {snippet[:200]}")


# ----------------------------------------------------------------------------------------- search
def search(query, limit=8):
    """Places matching a free-text query (bridges first). Each item: name, label, lat, lon, kind, geometry, tags."""
    if not query or not query.strip():
        return []
    res = _get(NOMINATIM, dict(q=query.strip()[:200], format="jsonv2", polygon_geojson=1, extratags=1,
                               addressdetails=0, limit=limit, countrycodes="us"), polite=True)
    out = []
    for it in res:
        tags = it.get("extratags") or {}
        is_bridge = it.get("type") == "bridge" or it.get("category") == "bridge" or tags.get("bridge") not in (None, "no") \
            or "bridge" in (it.get("name") or "").lower()
        out.append(dict(name=it.get("name") or it.get("display_name", "").split(",")[0],
                        label=it.get("display_name", ""), lat=float(it["lat"]), lon=float(it["lon"]),
                        kind=f"{it.get('category', '')}/{it.get('type', '')}", bridge=bool(is_bridge),
                        geometry=it.get("geojson"), tags=tags))
    out.sort(key=lambda d: not d["bridge"])
    return out


def line_coords(geom):
    """List of (lon, lat) runs from a GeoJSON geometry (lines, or polygon outlines)."""
    if not geom:
        return []
    t, c = geom.get("type"), geom.get("coordinates")
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return c
    if t == "Polygon":
        return [c[0]]
    if t == "MultiPolygon":
        return [p[0] for p in c]
    return []


def haversine_km(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def length_km(geom):
    runs = line_coords(geom) if geom and geom.get("type") in ("LineString", "MultiLineString") else []
    return sum(haversine_km(r[i], r[i + 1]) for r in runs for i in range(len(r) - 1))


# ----------------------------------------------------------------------------------------- routing
def route(points):
    """Fastest car route through [(lon, lat), ...]. Returns km, min, and the line [(lon, lat), ...]."""
    path = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in points)
    res = _get(OSRM + path, dict(overview="simplified", geometries="geojson"))
    if res.get("code") != "Ok" or not res.get("routes"):
        raise ServiceError("no driving route found")
    r = res["routes"][0]
    return dict(km=r["distance"] / 1000, minutes=r["duration"] / 60, line=r["geometry"]["coordinates"])


# ----------------------------------------------------------------------------------------- census
def tracts_in_box(west, south, east, north):
    """2020 census tracts intersecting a longitude-latitude box, as GeoJSON with a GEOID property."""
    res = _get(TIGER_TRACTS, dict(geometry=f"{west},{south},{east},{north}", geometryType="esriGeometryEnvelope",
                                  inSR=4326, spatialRel="esriSpatialRelIntersects", outFields="*", outSR=4326,
                                  returnGeometry="true", f="geojson"), timeout=60)
    feats = res.get("features") or []
    if not feats:
        raise ServiceError("no census tracts returned for this area")
    for f in feats:
        p = {k.upper(): v for k, v in (f.get("properties") or {}).items()}
        gid = str(p.get("GEOID") or (str(p.get("STATE", "")) + str(p.get("COUNTY", "")) + str(p.get("TRACT", ""))))
        f["properties"] = dict(GEOID=gid, NAMELSAD=p.get("NAME") or p.get("BASENAME") or gid,
                               NAMELSADCO=f"county {gid[2:5]}", ALAND=p.get("AREALAND"))
    return dict(type="FeatureCollection", features=feats)


CENSUS_KEY = None   # set by the app from the secret CENSUS_API_KEY (free key: api.census.gov/data/key_signup.html)


def population(year, dataset, state_county_pairs):
    """Tract population for the given (state, county) FIPS pairs. dataset: 'dec' (2020 Census) or 'acs5'."""
    if dataset == "dec":
        url, var = f"{CENSUS}/2020/dec/pl", "P1_001N"
    else:
        url, var = f"{CENSUS}/{int(year)}/acs/acs5", "B01003_001E"
    by_state = {}
    for st_, co in state_county_pairs:
        by_state.setdefault(st_, set()).add(co)
    parts = []
    for st_, cos in by_state.items():
        prm = [("get", var), ("for", "tract:*"), ("in", f"state:{st_}"), ("in", f"county:{','.join(sorted(cos))}")]
        if CENSUS_KEY:
            prm.append(("key", CENSUS_KEY))
        res = _get(url, prm, timeout=60)
        df = pd.DataFrame(res[1:], columns=res[0])
        parts.append(pd.Series(pd.to_numeric(df[var], errors="coerce").values,
                               index=(df.state + df.county + df.tract).values))
    s = pd.concat(parts)
    s = s[s.notna() & (s >= 0)]
    if s.empty:
        raise ServiceError("the Census API returned no tract population")
    return s
