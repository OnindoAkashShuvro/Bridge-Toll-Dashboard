# Bridge Toll Timing: Streamlit dashboard

![When to toll](docs/screenshot_results.png)

![Within-year market](docs/screenshot_detail.png)

A web dashboard for the bridge toll timing model in the manuscript *When to toll a bridge: optimal timing of
tolling under demand uncertainty and time-inconsistent authority preferences* (Shuvro, Guo and Ozguven,
IBT/ABC-UTC project). It asks when a toll should start on the Pensacola Bay Bridge (US 98), and at what level,
when the Garcon Point Bridge (SR 281) is already tolled, demand grows with random shocks, and the authority may
be present-biased.

The model follows three papers:

* Li and Guo (2017), *Papers in Regional Science* 96(1): elastic demand, toll revenue, toll collection cost, social welfare, introduction time
* Guo et al. (2018), *Transportation Research Part B* 118: time-consistent, naïve and sophisticated authorities
* Guo et al. (2023), *Transportation Research Part B* 175: jump-diffusion demand and the closed-form investment threshold

**All parameters except the data are illustrative and not calibrated.** No result in the dashboard is a project finding.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit dashboard |
| `toll_model.py` | The model, with manuscript equation numbers and source equations in the comments |
| `verify_model.py` | Checks: calibration, equilibrium, Scenario 3 result, reduction to Guo et al. (2018), value matching and smooth pasting, simulated demand, finite horizon |
| `data/market_hourly.csv` | Hourly west–east market demand on each bridge (sample; see `data/README.md`) |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Black background, white text theme |

## Data

`data/market_hourly.csv` holds a sample of hourly west–east demand on each bridge, aggregated from INRIX trip
records and expanded with the project's factors (format and source in `data/README.md`). Trip-level records are
not in the repository.

## Solvers

All free and in Python, through SciPy:

| Step | Solver |
|---|---|
| Hourly equilibrium | exact solution with the Lambert W function, `scipy.special.lambertw` |
| Toll level | coarse grid, then `scipy.optimize.minimize_scalar` (bounded) |
| Roots b₁, b₂, naïve trigger, myopic trigger | Brent's method, `scipy.optimize.brentq` |
| Benefit curve fit | least squares, `numpy.linalg.lstsq` |
| Finite horizon | backward induction on a demand lattice (NumPy, `scipy.stats`) |

The model runs on the Streamlit server; visitors see a progress box and then the results. Results are cached,
so repeating an input set is instant.

## Run it

Needs Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python verify_model.py
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

## What the dashboard shows

1. **Toll over time**: one chart per scenario (profit maximization, social welfare maximization, total cost minimization) with the median
   toll each year for the time-consistent, naïve and sophisticated authority.
2. **When to toll**: for one scenario, the annual benefit of tolling, the start thresholds, the share of simulated
   demand paths tolled by each year, and a results table with values and the cost of present bias.
3. **Within-year market**: for one demand level, each scenario's objective against the toll and the hourly traffic.
4. **Compare runs**: save the results of several sets of inputs and compare them side by side.
5. **Data**: the INRIX demand, sample counts, route attributes, expansion factors, known limitations and sources.
6. **Model**: each equation explained in words, with its references.

Inputs include the planning horizon (infinite, or finite with a slider or typed number of years), the interest rate
(2%–11%), the administration term, present bias, value of time (entered, or 48% of an hourly wage following
Nakamura and Kockelman 2002), and the toll system costs Cₚ (capital, once), Cₘ (maintenance, yearly), Cₐ
(administration, yearly) and the cost per transaction.

## How it computes

1. For each demand level, every hour of an average weekday and weekend day is solved as an equilibrium with
   elastic demand (Scenarios 1–2) or fixed demand (Scenario 3).
2. Each scenario picks its own best toll for the year; the gain over no toll is the annual benefit B(N).
3. Infinite horizon: B(N) is fitted by β₀ + β₁√N + β₂N and the start thresholds follow Guo et al. (2018, 2023).
   Finite horizon: decisions once a year up to the horizon, solved by backward induction on a demand lattice,
   with administrations of fixed length.
4. Simulated demand paths give the start year and the toll each year (reset annually to the best toll).

## Put it online

The app runs on **Streamlit Community Cloud**: at https://share.streamlit.io, create an app from this
repository, branch `main`, main file `app.py`. Every commit to `main` updates the website.

## Another bridge

In the sidebar, **Bridge and route data → Enter values** runs the same model for another bridge: download the CSV
template (`day_type`, `hour`, `bridge_veh`, `alternative_route_veh`; 24 weekday and 24 weekend rows of vehicles per
hour), upload the filled file, and enter the trip length and time on each route and the toll on the alternative route.
