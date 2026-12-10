# Bridge Toll Timing: dashboard and numerical analysis

A web dashboard and the analysis code for the model in *When to toll a bridge: optimal timing of a toll under
demand uncertainty and present-biased decision-making, with an application to Pensacola Bay, Florida*
(Shuvro, Guo and Ozguven; IBT/ABC-UTC project). The model asks **when**, and **at what level**, a toll should be
introduced on a bridge (Pensacola Bay Bridge, US 98) when a nearby bridge (Garcon Point Bridge, SR 281) is already
tolled, demand grows with random shocks, and the deciding authority may be present-biased.

The defaults are the calibrated values of the case study. Any input can be changed, and another pair of bridges can
be entered from hourly counts.

![Annual gain from tolling](docs/screenshot_results.png)

![Census tract map](docs/screenshot_map.png)

## Repository

| Path | Content |
|---|---|
| `app.py` | Streamlit dashboard (user guide, results, census tract map) |
| `corridor_model.py` | Web layer: builds the calibrated market from `data/`, runs the model, census tract outputs |
| `precompute.py` | Pre-computes the benefit curves of the default inputs (`data/precomputed_curves.json`) |
| `geo_services.py` | Bridge and place search (OpenStreetMap), routes (OSRM), census tracts and population (Census Bureau) |
| `security.py` | Password gate and upload limits |
| `scripts/keep_awake.py` | Visits the deployed app so it does not go to sleep |
| `verify_model.py` | Checks: base-year flows, exact solver against MSA, Scenario 3, thresholds, tract totals |
| `analysis/` | Code of the numerical results in the manuscript and the UTC report (see `analysis/README.md`) |
| `data/` | Published inputs of the dashboard (see `data/README.md`); no trip records |

## The dashboard

1. **User guide**: how to use the dashboard and read the results.
2. **Toll over time**: median toll each year under each objective and decision-maker.
3. **When to toll**: annual gain from tolling, demand thresholds, decision times and the cost of present bias.
4. **Within-year market**: hourly traffic on both bridges for any demand level and toll.
5. **Census tract map**: a street map of the corridor with both bridges, and a tract map of where the effects of the
   toll fall. Tract population tables (Census API or data.census.gov, two years) set each tract's growth to a target
   year; the equilibrium and the optimal toll are re-solved for that demand. County growth rates are an alternative. This module is
   part of the dashboard only; it is not used in the manuscript or the report.
6. **Search for a bridge pair**: find any tolled and untolled bridge in the U.S. by name, enter the toll and daily
   traffic, and compare them with the same model; tract population around the pair comes from the Census Bureau.
7. **Compare runs**, **Data**, **Model**.

Figures follow journal style (white background, full frame, inward ticks, black solid / blue dashed / vermilion
dotted lines) and can be saved as PNG from each chart.

## Run it

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python verify_model.py
streamlit run app.py
```

The dashboard opens at http://localhost:8501. With the default inputs the results appear at once (pre-computed
curves); changing the travel market or toll costs re-computes the optimal tolls in about a minute.

## Tests

`python verify_model.py` checks the model against the analysis. `python tests/test_whole_site.py` runs every corridor mode, tab option and main control (72 checks, including the
search cases below). `python tests/test_search_mode.py` runs the
bridge-pair search through 20 awkward cases (services down, bridges stored as points or polygons, no trip found,
zero traffic, very short or long routes, bridges far apart, census data missing) with stand-ins for the web
services, and fails if the page raises an error.

## Access and availability

**Password.** The dashboard asks for a password when one is stored in the app's secrets (Streamlit Community Cloud:
app menu > Settings > Secrets; locally `.streamlit/secrets.toml`, which is not committed):

```toml
APP_PASSWORD = "a-long-passphrase"
```

Without that secret the dashboard is open. The password is compared in constant time, and the form locks for
5 minutes after 5 failed attempts in a session. Sessions sign in again after 12 hours. Uploads are limited to 25 MB and
200,000 rows, tracebacks are hidden from visitors (`client.showErrorDetails = false`), and XSRF protection is on. For
access by named people only, Community Cloud can also make the app private (Settings > Sharing) and invite viewers
by email.

**Keeping the app awake.** Community Cloud puts an app to sleep after about 12 hours without visitors. The workflow
`.github/workflows/keep-awake.yml` opens the app in a headless browser every 6 hours and presses the wake-up button
if the app is asleep (`scripts/keep_awake.py`). GitHub pauses scheduled workflows in a repository with no activity
for 60 days; any commit, or re-enabling the workflow under Actions, restarts it.

## Model and solvers

The dashboard runs `analysis/bridge_model.py`, the same code as the numerical results:

| Step | Method |
|---|---|
| Hourly user equilibrium (two routes, elastic demand) | exact: travelers ordered by route-cost difference split at one point; bridge flows with the Lambert W function (`scipy.special.lambertw`); checked against the method of successive averages |
| Optimal toll | toll grid, then bounded scalar minimization (`scipy.optimize.minimize_scalar`) |
| Demand thresholds (infinite horizon) | numerical stopping problem on the computed gains (monthly lattice, banded linear solves); closed forms with the fitted gain function also reported |
| Finite horizon | backward induction on a demand lattice |
| Decision times | Monte Carlo simulation of the jump-diffusion demand |
