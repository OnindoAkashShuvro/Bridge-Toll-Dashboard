# Dashboard inputs

INRIX trip records are licensed and are **not** in this repository. The files below are aggregates produced from
them by `analysis/make_web_inputs.py`.

| File | Content |
|---|---|
| `market_groups.csv` | Groups of competing-market trips (3–16 August 2020) that share the day type, start hour, direction (`south`), observed route (1 = Garcon Point, 2 = Pensacola Bay) and sign of the modelled route-cost difference, and are adjacent in route-cost difference. Each group has at least five trips; where a cell has fewer than five trips on a route (`pooled` = 1), the averages are those of all trips on that route, day type and direction. Columns: expanded flow `vph` (veh/h), average modelled lengths `d1m`, `d2m` (km) and uncongested times `T1m`, `T2m` (h) of both routes, and the observed length `dobs` and time `Tobs`. |
| `group_spread.csv` | For each group, the spread of its trips' calibrated route preferences around the group's value ($, base parameters), so the groups keep the heterogeneity of single trips. Zero for pooled groups. |
| `group_tracts.csv` | Share of each group's trip ends in each 2020 census tract of Escambia and Santa Rosa counties (`external`: ends outside the two counties). Pooled groups carry the shares of their route, day type and direction. |
| `cells.csv` | All traffic on each bridge (veh/h) by day type, hour and direction; background traffic = total minus the market. |
| `calibration.json` | Circuity factors, route time models and the estimated delay slope of the Pensacola Bay Bridge. |
| `tracts.geojson` | 2020 census tract boundaries of Escambia (12033) and Santa Rosa (12113) counties, U.S. Census Bureau cartographic boundary file (1:500,000). |
| `precomputed_curves.json` | Optimal toll and annual gain on the demand grid for the default inputs (both Garcon Point tolls); made by `precompute.py`. |
| `market_hourly.csv` | Hourly expanded market flow by route (also the template for entering another corridor). |

Expansion factors: Pensacola Bay Bridge 87.62 (all days, FDOT 2020 AADT 56,000, site 580261); Garcon Point Bridge
30.49 (weekdays) and 70.68 (weekend days) from FDOT's typical profiles of 17–23 August 2020. Calibrated from these
files, the model reproduces the observed hourly flows of both routes in every hour, day type and direction.
