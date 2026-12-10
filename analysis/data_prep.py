"""Data preparation for the bridge toll model (Algorithm 1 of the manuscript).

Input : data/bridge_trips_OD_Aug03_16.csv  (INRIX trips linked to the two bridges, 3-16 Aug 2020)
        data/OD_Demand_Scaled_Aug03_16.xlsx (expansion factors prepared by the project data team)
Output: a trip table with side of the bay, segment, day type, hour, bridge direction and expansion weight,
        and hourly directional bridge volumes (all trips) used for background traffic.

Side of the bay for a trip end (same rule as the manuscript, Section 5.5):
  P    = Gulf Breeze peninsula, Santa Rosa Island and US 98 corridor south of East Bay (east side)
  W    = Escambia County mainland (west side)
  N    = Santa Rosa County north of East Bay (Milton, Pace, Garcon Point peninsula)
  EX_E / EX_W / EX_N = ends outside the two counties, by direction
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TRIPS = HERE / "data" / "bridge_trips_OD_Aug03_16.csv"
SCALED = HERE / "data" / "OD_Demand_Scaled_Aug03_16.xlsx"
N_DAYS = {"weekday": 10, "weekend": 4}           # 3-16 Aug 2020
WEST, EAST = {"W", "EX_W"}, {"P", "EX_E"}


def side(lat: float, lon: float, taz: str) -> str:
    in_p = ((-87.185 < lon <= -87.10) and lat < 30.405) or ((-87.10 < lon < -86.79) and lat < 30.45)
    if taz == "External":
        if lon > -86.79 and lat < 30.55:
            return "EX_E"
        if lon < -87.19:
            return "EX_W"
        return "EX_N"
    if in_p:
        return "P"
    if str(taz).startswith("12033"):
        return "W"
    return "N"


def expansion_factors(path: Path = SCALED) -> dict:
    ef = pd.read_excel(path, sheet_name="Expansion_Factors")
    get = lambda b, t: float(ef.loc[(ef.Bridge == b) & (ef.DayType == t), "Expansion_Factor"].iloc[0])
    pbb = get("Pensacola Bay Bridge", "Overall")
    return {("Route 2", "weekday"): pbb, ("Route 2", "weekend"): pbb,
            ("Route 1", "weekday"): get("Garcon Point Bridge", "Weekday"),
            ("Route 1", "weekend"): get("Garcon Point Bridge", "Weekend")}


def load_trips(factors: dict | None = None) -> pd.DataFrame:
    d = pd.read_csv(TRIPS, dtype={"OriginTAZ": str, "DestinationTAZ": str}, low_memory=False)
    d = d.drop_duplicates("TripID").copy()
    start, end = pd.to_datetime(d.StartDate_Local), pd.to_datetime(d.EndDate_Local)
    d["dur_min"] = (end - start).dt.total_seconds() / 60.0
    d["dist_km"] = d.TripDistanceM / 1000.0
    d["hour"] = start.dt.hour
    d["day_type"] = np.where(start.dt.dayofweek < 5, "weekday", "weekend")
    d["date"] = start.dt.date
    d["o_side"] = [side(a, b, t) for a, b, t in zip(d.StartLocLat, d.StartLocLon, d.OriginTAZ)]
    d["d_side"] = [side(a, b, t) for a, b, t in zip(d.EndLocLat, d.EndLocLon, d.DestinationTAZ)]
    o, e = d.o_side, d.d_side
    d["segment"] = np.select(
        [(o.isin(WEST) & e.isin(EAST)) | (o.isin(EAST) & e.isin(WEST)),
         ((o == "N") & e.isin(EAST)) | (o.isin(EAST) & (e == "N")),
         ((o == "EX_N") & e.isin(EAST)) | (o.isin(EAST) & (e == "EX_N"))],
        ["market", "east_north", "extnorth_east"], default="other")
    # direction on the bridges: southbound = towards the east side (both bridges run roughly north-south)
    d["south"] = np.where(d.segment.isin(["market", "east_north", "extnorth_east"]),
                          e.isin(EAST).astype(int), (d.EndLocLat < d.StartLocLat).astype(int))
    f = factors or expansion_factors()
    key = d.Route.where(d.Route != "Both", "Route 2")
    d["factor"] = [f[(r, t)] for r, t in zip(key, d.day_type)]
    d["vph"] = d.factor / d.day_type.map(N_DAYS)          # contribution to an average-day hourly volume
    return d.reset_index(drop=True)


def bridge_volumes(d: pd.DataFrame, factors: dict) -> pd.DataFrame:
    """Expanded average hourly volume by bridge, day type, hour and direction (all trips)."""
    rows = []
    for route, flag in (("Route 1", "Garcon_Point_Bridge"), ("Route 2", "Pensacola_Bay_Bridge")):
        s = d[d[flag].astype(str).str.lower() == "true"]
        fac = np.array([factors[(route, t)] for t in s.day_type]) / s.day_type.map(N_DAYS).to_numpy()
        g = s.assign(v=fac).groupby(["day_type", "hour", "south"]).v.sum()
        idx = pd.MultiIndex.from_product([["weekday", "weekend"], range(24), [0, 1]],
                                         names=["day_type", "hour", "south"])
        rows.append(g.reindex(idx, fill_value=0.0).rename(route))
    return pd.concat(rows, axis=1).reset_index()


if __name__ == "__main__":
    f = expansion_factors()
    d = load_trips(f)
    print(d.segment.value_counts())
    m = d[(d.segment == "market") & d.Route.isin(["Route 1", "Route 2"])]
    print(m.groupby(["day_type", "Route"]).vph.sum().unstack() * 24 / 24)
    print(m.groupby(["day_type", "Route"]).size().unstack())
    vol = bridge_volumes(d, f)
    print(vol.groupby("day_type")[["Route 1", "Route 2"]].sum())
