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
| `verify_model.py` | Checks: calibration, equilibrium conditions, reduction to Guo et al. (2018), value matching and smooth pasting, simulated demand |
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
| Hourly equilibrium (Eqs. 1–4) | exact solution with the Lambert W function, `scipy.special.lambertw` |
| Toll level (Eq. 10) | coarse grid, then `scipy.optimize.minimize_scalar` (bounded) |
| Roots b₁, b₂, naïve trigger, myopic trigger | Brent's method, `scipy.optimize.brentq` |
| Benefit fit (Eq. 13) | least squares, `numpy.linalg.lstsq` |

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

1. **When to toll**: the annual benefit of tolling B(N) at each demand level, with the triggers of the
   time-consistent, naïve and sophisticated authorities, and the share of simulated demand paths in which
   tolling has started by each year. The table lists each rule's trigger, median start year, value and cost of
   present bias, with the myopic rule of Li and Guo (2017) and a deterministic benchmark.
2. **Within-year market**: for one demand level, the objective against the toll and the hourly equilibrium.
3. **Data**: the INRIX market demand, sample counts, route attributes, expansion factors, known limitations and sources.
4. **Model**: the equations, each with its manuscript number and source.

## How it computes

1. For each demand level N, every hour of an average weekday and weekend day is solved as an elastic-demand
   equilibrium (Eqs. 1–4). Potential demand is recovered from the observed flows by inverting Eq. 3.
2. The toll is chosen to maximize annual welfare (or net toll revenue) by a grid search followed by a
   golden-section search (Eq. 10). The gain over no toll is B(N) (Eq. 11).
3. B(N) is fitted by Eq. 13, with the constant fixed at minus the annual fixed toll cost.
4. The expected payoff F(N) and the triggers follow Eqs. 18–32. Start times come from simulated paths of the
   jump-diffusion (Eq. 15).

Simplifications: the market is one west–east origin–destination pair; observed Garcon Point trips are held
fixed, and diversion to Garcon Point happens only when the bridge's cost reaches the Garcon route cost; one toll
applies to all hours.

## Put it online

The app runs on **Streamlit Community Cloud**: at https://share.streamlit.io, create an app from this
repository, branch `main`, main file `app.py`. Every commit to `main` updates the website.
