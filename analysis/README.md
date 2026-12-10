# Numerical analysis

Code of the calibration and numerical results reported in the manuscript and in the IBT/ABC-UTC annual report.

| File | Content |
|---|---|
| `data_prep.py` | Algorithm 1: trip ends, sides, market segments, day types, hours, directions, expansion weights, bridge volumes |
| `bridge_model.py` | Calibration (route models, delay slope, micro-OD market), exact equilibrium and MSA (Algorithm 2), optimal toll (Algorithm 3), benefit function and demand process (Algorithm 4), thresholds, simulation and numerical stopping (Algorithm 5), finite horizon (Algorithm 6), asset measures |
| `cases.py` | Base case and every sensitivity case (volatility, jumps, present bias, Garcon Point toll, costs and lag, myopic rule, market definition, interest rate, finite horizon, value of time, demand expansion) |
| `figs.py` | Figures in Transportation Research style (PDF and 600-dpi PNG) |
| `make_report.py` | Writes the results text and tables (`results.md`) from the saved outputs |
| `make_web_inputs.py` | Builds the dashboard's input files in `../data/` from the trips (groups of at least five trips) |
| `analysis_notebook.py`, `to_nb.py` | Source of the notebook and the converter |
| `bridge_toll_analysis.ipynb` | Notebook that runs everything (Jupyter or Google Colab) |
| `requirements.txt` | Packages |

## Data (not in the repository)

Put the licensed files in `analysis/data/`:

- `bridge_trips_OD_Aug03_16.csv` (INRIX trips crossing either bridge, 3–16 August 2020)
- `OD_Demand_Scaled_Aug03_16.xlsx`, `OD_Demand_Aug03_16.xlsx` (project OD workbooks with the expansion factors)
- `fl_tract_2020.json` (only for `make_web_inputs.py`: 2020 census tracts of Florida, cartographic boundary file, GeoJSON)

## Run

```bash
cd analysis
pip install -r requirements.txt
jupyter notebook bridge_toll_analysis.ipynb      # or open it in Google Colab and run the first cell
python make_report.py                            # results text and tables
python make_web_inputs.py                        # refresh the dashboard inputs, then run ../precompute.py
```

Results and figures are written to `analysis/out/` (not tracked). A full run from scratch takes several minutes;
benefit curves are cached in `analysis/out/cache/`.
