# market_hourly.csv (sample data)

Average expanded trips per hour between the west side of Pensacola Bay (Escambia County outside Gulf Breeze)
and the east side (Gulf Breeze and the Santa Rosa County peninsula), by route. Trips from outside the two counties
are included when they enter from the west and end on the east side, or the reverse (and likewise for external
east to west).

| Column | Meaning |
|---|---|
| `day_type` | `weekday` (10 days) or `weekend` (4 days), 3–16 August 2020 |
| `hour` | Trip start hour, local time (0–23) |
| `garcon_point_veh` | Trips using only the Garcon Point Bridge (SR 281) |
| `pensacola_bay_veh` | Trips using only the Pensacola Bay Bridge (US 98) |

Source: INRIX connected-vehicle trip records prepared by the project team, aggregated here to hourly
totals and expanded with the project's factors (Pensacola Bay Bridge 87.62 for all days; Garcon Point 30.49 on
weekdays and 70.68 on weekend days). Trips crossing both bridges are excluded. Trip-level records are not included
in this repository.
