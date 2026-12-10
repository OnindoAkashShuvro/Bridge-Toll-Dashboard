# %% [markdown]
# # Bridge toll timing on the Pensacola Bay corridor: calibration and numerical results
# Pensacola Bay Bridge (candidate toll) and Garcon Point Bridge (existing toll). Data: INRIX trips, 3–16 August 2020,
# with the project team's expansion factors. Modules: `data_prep.py` (Algorithm 1), `bridge_model.py` (model and
# Algorithms 2–6), `cases.py` (base case and sensitivity cases), `figs.py` (figures), `make_report.py` (results text).
#
# The INRIX files are licensed and are not in the repository. Put `bridge_trips_OD_Aug03_16.csv`,
# `OD_Demand_Scaled_Aug03_16.xlsx` and `OD_Demand_Aug03_16.xlsx` in `analysis/data/` before running.
#
# **Google Colab:** run the first cell; it clones the repository, installs the packages and asks you to upload the
# three data files. **Jupyter:** open this notebook in the `analysis` folder of the repository.

# %%
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("bridge_model.py"):
        if not os.path.exists("bridge-toll-dashboard"):
            subprocess.run(["git", "clone", "-q", "https://github.com/OnindoAkashShuvro/bridge-toll-dashboard"], check=True)
        os.chdir("bridge-toll-dashboard/analysis")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    subprocess.run("apt-get -qq install -y fonts-liberation > /dev/null", shell=True)   # Arial-metric font for the figures
    import matplotlib.font_manager as fm; fm._load_fontmanager(try_read_cache=False)
    os.makedirs("data", exist_ok=True)
    need = [f for f in ("bridge_trips_OD_Aug03_16.csv", "OD_Demand_Scaled_Aug03_16.xlsx", "OD_Demand_Aug03_16.xlsx")
            if not os.path.exists(os.path.join("data", f))]
    if need:
        from google.colab import files
        print("Upload:", ", ".join(need))
        for name, content in files.upload().items():
            open(os.path.join("data", name), "wb").write(content)
sys.path.insert(0, os.getcwd())
os.makedirs("out/figures", exist_ok=True)
for f in ("bridge_trips_OD_Aug03_16.csv", "OD_Demand_Scaled_Aug03_16.xlsx"):
    assert os.path.exists(os.path.join("data", f)), f"data/{f} is missing"
print("Ready:", os.getcwd())

# %%
import pickle, warnings
import numpy as np, pandas as pd
import bridge_model as bm, cases as cs, figs
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
p = cs.base_params()
print("Base parameters:")
for k in ("xi", "cv", "omega", "tau1", "slope1", "Cp", "Ca", "Cm", "c4", "c41", "Delta", "eta", "sigma", "lamJ", "U", "r", "eps", "Ta"):
    print(f"  {k:6s} = {getattr(p, k)}")

# %% [markdown]
# ## Calibration and verification

# %%
cal = cs.calibration_tables(p)
print(cal["route_model"].round(3))
print("Bridge delay regression:", cal["delay"])
print("Share of expanded market trips whose observed route is modelled as the dearer one:", round(cal["inconsistent"], 4))
rep = cal["reproduction"]
print("Base-year reproduction, max |model - observed| per cell (veh/h):",
      float(np.max(np.abs(rep.cell_V1_model - rep.cell_V1_obs))), float(np.max(np.abs(rep.cell_V2_model - rep.cell_V2_obs))))
print(cal["msa"].round(3))
print("Demand process:", cal["demand_process"])
pickle.dump(cal, open("out/calibration_tables.pkl", "wb"))

# %% [markdown]
# ## Base case under the three objectives (Figs. 1–4)

# %%
base_case = cs.base_case(p); pickle.dump(base_case, open("out/base_case.pkl", "wb"))
print(base_case["table"].T.round(3)); print(base_case["market"].T.round(3))
figs.fig1_benefit(base_case, p); figs.fig2_toll(base_case); figs.fig3_hourly(base_case); figs.fig4_timing(base_case, p)

# %%
robust = cs.market_robustness(p); pickle.dump(robust, open("out/market_robustness.pkl", "wb")); print(robust.round(3))

# %% [markdown]
# ## Demand volatility and demand shocks (Fig. 5)

# %%
volatility = cs.volatility(p); jumps = cs.jumps(p)
pickle.dump(volatility, open("out/volatility.pkl", "wb")); pickle.dump(jumps, open("out/jumps.pkl", "wb"))
figs.fig5_volatility(volatility, p)
print(volatility.round(3)); print(jumps.round(3))

# %% [markdown]
# ## Present bias of the authority (Fig. 6)

# %%
present_bias = cs.present_bias(p); pickle.dump(present_bias, open("out/present_bias.pkl", "wb")); figs.fig6_present_bias(present_bias); print(present_bias.round(3))

# %% [markdown]
# ## Existing Garcon Point toll

# %%
garcon_toll = cs.garcon_toll(p); pickle.dump(garcon_toll, open("out/garcon_toll.pkl", "wb")); print(garcon_toll["table"].round(3))

# %% [markdown]
# ## Implementation lag, toll-system costs and financial performance

# %%
costs_and_lag = cs.costs_and_lag(p); pickle.dump(costs_and_lag, open("out/costs_and_lag.pkl", "wb"))
print(costs_and_lag["sweeps"].round(3)); print(costs_and_lag["asset"].round(3)); print(costs_and_lag["elasticity"].round(3))

# %% [markdown]
# ## Myopic decision rule

# %%
myopic_rule = cs.myopic_rule(p); pickle.dump(myopic_rule, open("out/myopic_rule.pkl", "wb")); print(myopic_rule.round(3))

# %% [markdown]
# ## Definition of the competing market

# %%
market_definition = cs.market_definition(p); pickle.dump(market_definition, open("out/market_definition.pkl", "wb")); print(market_definition.round(3))

# %% [markdown]
# ## Interest rate (Fig. 7)

# %%
interest_rate = cs.interest_rate(p); pickle.dump(interest_rate, open("out/interest_rate.pkl", "wb")); figs.fig7_interest(interest_rate); print(interest_rate.round(3))

# %% [markdown]
# ## Finite planning horizon

# %%
finite_horizon = cs.finite_horizon(p); pickle.dump(finite_horizon, open("out/finite_horizon.pkl", "wb")); print(finite_horizon["table"].round(3))

# %% [markdown]
# ## Value of travel time

# %%
value_of_time = cs.value_of_time(p); pickle.dump(value_of_time, open("out/value_of_time.pkl", "wb")); print(value_of_time.round(3))

# %% [markdown]
# ## Demand expansion factors

# %%
demand_expansion = cs.demand_expansion(p); pickle.dump(demand_expansion, open("out/demand_expansion.pkl", "wb")); print(demand_expansion.round(3))
