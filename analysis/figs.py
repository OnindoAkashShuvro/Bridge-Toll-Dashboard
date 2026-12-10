"""Figures for the numerical results (Transportation Research style).

Sans-serif type, full axis frame with inward ticks on all four sides, panel captions (a), (b) set
under each panel, Elsevier column widths, vector PDF and 600-dpi PNG output.
Line colours and styles: black #242424 solid, dark blue #0072B2 dashed, vermilion #D55E00 dotted.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import bridge_model as bm

FIG = Path(__file__).parent / "out" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
DOUBLE, SINGLE = 174 * MM, 84 * MM          # Elsevier double- and single-column widths
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
    "legend.frameon": False, "legend.handlelength": 2.6, "savefig.dpi": 600, "pdf.fonttype": 42,
    "figure.dpi": 150})
K, B_, V_, GRY = "#242424", "#0072B2", "#D55E00", "#8c8c8c"
AUTH_STYLE = {"time_consistent": dict(color=K, ls="-", marker="o"),
              "naive": dict(color=B_, ls="--", marker="s"),
              "sophisticated": dict(color=V_, ls=":", marker="^", lw=1.8)}
SYM = {"time_consistent": "$N^{*}$", "naive": "$N^{N}$", "sophisticated": "$N^{S}$"}
DEM = "Demand level, $N$"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def sub(ax, s, y=-0.25):
    ax.text(0.5, y, s, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def fig_legend(fig, axs, ncol, y=0.0):
    """One legend for the whole figure, centred under the panel captions."""
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8, handlelength=2.6,
               columnspacing=1.6, frameon=False)


def ax_legend(ax, ncol, y=-0.21):
    """Legend of one panel, under its x-axis title."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=7.5, handlelength=2.4,
              columnspacing=1.0, frameon=False)


def nostyle_marker(k):
    st = dict(AUTH_STYLE[k]); st.pop("marker"); return st


# ------------------------------------------------------------------ Fig. 1  gain of tolling B(N)
def fig1_benefit(base_case, p):
    cv, res = base_case["curves"], base_case["res"]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.86, 66 * MM))
    for ax, sc, lab in ((axs[0], 1, "(a) Profit maximization"), (axs[1], 2, "(b) Social welfare maximization")):
        c = cv[sc]; beta = res[sc]["fit"]["beta"]
        NN = np.linspace(c.N.min(), c.N.max(), 200)
        ax.plot(NN, bm.B_fit(beta, NN) / 1e6, color=B_, ls="--", lw=1.4, label="Fitted curve")
        ax.plot(c.N, c.B / 1e6, "o", mfc="white", mec=K, mew=1.0, label="Computed")
        ax.axhline(0, color=K, lw=0.6)
        ax.set_xlim(0, 4.2); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xlabel(DEM)
        sub(ax, lab)
    Ns = res[2]["thresholds"]["time_consistent"]
    axs[1].axvline(Ns, color=V_, ls="-.", lw=1.2)
    axs[0].plot([], [], color=V_, ls="-.", lw=1.2, label="Time-consistent threshold")
    axs[1].annotate(f"$N^{{*}}$ = {Ns:.2f}", xy=(Ns, -6), xytext=(1.45, -6), va="center", fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=K))
    axs[0].set_ylabel("Annual gain (M\\$)")
    fig.subplots_adjust(wspace=0.28, bottom=0.27)
    fig_legend(fig, axs, 3)
    save(fig, "Fig1_gain_from_tolling")


# ------------------------------------------------------------------ Fig. 2  optimal toll
def fig2_toll(base_case):
    cv = base_case["curves"]
    fig, ax = plt.subplots(figsize=(SINGLE, 64 * MM))
    ax.plot(cv[1].N, cv[1].toll, color=B_, ls="--", marker="s", mfc="white", label="Profit maximization")
    ax.plot(cv[2].N, cv[2].toll, color=K, ls="-", marker="o", mfc="white", label="Social welfare maximization")
    ax.set_xlim(0, 4.2); ax.set_ylim(0, 15); ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(DEM); ax.set_ylabel("Optimal toll (\\$)")
    ax_legend(ax, 2)
    save(fig, "Fig2_optimal_toll")


# ------------------------------------------------------------------ Fig. 3  hourly flows
def fig3_hourly(base_case):
    h = base_case["hourly"]; h = h[h.day_type == "weekday"].groupby("hour")[["V2_0", "V2_t", "V1_0", "V1_t"]].sum()
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.86, 62 * MM))
    for ax, a, b, lab in ((axs[0], "V2_0", "V2_t", "(a) Pensacola Bay Bridge"),
                          (axs[1], "V1_0", "V1_t", "(b) Garcon Point Bridge")):
        ax.plot(h.index, h[a], color=K, label="No toll")
        ax.plot(h.index, h[b], color=V_, ls=":", lw=1.9, label=f"Toll of \\${base_case['toll_sw']:.2f}")
        ax.set_xlim(0, 23); ax.set_xticks(range(0, 24, 3)); ax.set_ylim(0, None)
        ax.set_xlabel("Hour"); sub(ax, lab)
    axs[0].set_ylabel("Flow (veh/h)")
    pass
    for ax in axs: ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    fig.subplots_adjust(wspace=0.25, bottom=0.27)
    fig_legend(fig, axs, 2)
    save(fig, "Fig3_hourly_flows")


# ------------------------------------------------------------------ Fig. 4  timing
def fig4_timing(base_case, p):
    r = base_case["res"][2]
    paths = bm.simulate_paths(p)
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.86, 64 * MM))
    ax = axs[0]
    xs = np.linspace(0, 3, 361)
    for k in bm.AUTH:
        s = np.asarray(r["starts"][k])
        ax.step(xs * 12, [(s <= x).mean() for x in xs], where="post", label=bm.AUTH_NAME[k], **nostyle_marker(k))
    ax.set_xlim(0, 36); ax.set_ylim(0, 1.08); ax.set_xticks(range(0, 37, 6))
    ax.set_xlabel("Months"); ax.set_ylabel("Cumulative probability")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, fontsize=7, handlelength=1.9, columnspacing=0.7, frameon=False)
    sub(ax, "(a)", y=-0.42)
    ax = axs[1]
    tp = bm.toll_paths(p, paths, r["starts"]["time_consistent"], r["curve"], 31)
    yrs = np.arange(31)
    lo, med, hi = (np.quantile(tp, q, axis=0) for q in (0.1, 0.5, 0.9))
    ax.fill_between(yrs, lo, hi, step="post", color=B_, alpha=0.18, lw=0, label="10th–90th percentile")
    ax.step(yrs, med, where="post", color=K, label="Median")
    ax.set_xlim(0, 30); ax.set_ylim(0, 7); ax.set_xticks(range(0, 31, 5))
    ax.set_xlabel("Years"); ax.set_ylabel("Toll (\\$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=7, handlelength=1.9, columnspacing=0.9, frameon=False)
    sub(ax, "(b)", y=-0.42)
    fig.subplots_adjust(wspace=0.42, bottom=0.32)
    save(fig, "Fig4_introduction_timing")


# ------------------------------------------------------------------ Fig. 5  volatility
def fig5_volatility(volatility, p):
    t = volatility[volatility.scenario == bm.SC_NAME[2]]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.86, 64 * MM))
    for k in bm.AUTH:
        axs[0].plot(t.value, t[f"N_{k}"], mfc="white", label=bm.AUTH_NAME[k], **AUTH_STYLE[k])
        axs[1].plot(t.value, 12 * t[f"t50_{k}"], mfc="white", label=bm.AUTH_NAME[k], **AUTH_STYLE[k])
    axs[0].axvline(p.sigma, color=GRY, lw=0.7)
    for ax in axs:
        ax.set_xlabel(r"Volatility, $\sigma$")
    axs[0].set_ylabel("Threshold"); sub(axs[0], "(a)")
    axs[1].set_ylabel("Median time (months)"); sub(axs[1], "(b)")
    fig.subplots_adjust(wspace=0.3, bottom=0.27)
    fig_legend(fig, axs, 3)
    save(fig, "Fig5_volatility")


# ------------------------------------------------------------------ Fig. 6  present bias
def fig6_present_bias(present_bias):
    t = present_bias[present_bias.scenario == bm.SC_NAME[2]]
    fig, ax = plt.subplots(figsize=(SINGLE, 66 * MM))
    Nst = float(t.N_time_consistent.iloc[0])
    ax.axhline(Nst, color=K, lw=1.3, label="Time-consistent")
    for Ta, mfc in ((4.0, "white"), (8.0, None)):
        s = t[t.Ta == Ta]
        kw = {} if mfc is None else dict(mfc=mfc)
        ax.plot(s.value, s.N_naive, color=B_, ls="--", marker="s", ms=4, label=f"Naïve, {Ta:.0f}-yr term", **kw)
        ax.plot(s.value, s.N_sophisticated, color=V_, ls=":", lw=1.8, marker="^", ms=4,
                label=f"Sophisticated, {Ta:.0f}-yr term", **kw)
    ax.set_ylim(0.78, 1.03); ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(r"Present bias, $\varepsilon$"); ax.set_ylabel("Threshold")
    ax_legend(ax, 2, y=-0.2)
    save(fig, "Fig6_present_bias")


# ------------------------------------------------------------------ Fig. 7  interest rate
def fig7_interest(interest_rate):
    t = interest_rate[interest_rate.scenario == bm.SC_NAME[2]]
    fig, ax = plt.subplots(figsize=(SINGLE, 64 * MM))
    for k in bm.AUTH:
        ax.plot(t.value * 100, t[f"N_{k}"], mfc="white", label=bm.AUTH_NAME[k], **AUTH_STYLE[k])
    ax.axhline(1.0, color=GRY, lw=0.7)
    ax.set_ylim(0.3, 1.1); ax.set_xticks(range(2, 12))
    ax.set_xlabel("Interest rate, $r$ (%)"); ax.set_ylabel("Threshold")
    ax_legend(ax, 3)
    save(fig, "Fig7_interest_rate")


# ------------------------------------------------------------------ Fig. 8  finite horizon
def finite_horizon_figure(finite_horizon):
    thr = finite_horizon["thresholds"]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 60 * MM), sharey=True)
    for ax, H, lab in zip(axs, (10, 20, 30), ("(a) $H$ = 10 years", "(b) $H$ = 20 years", "(c) $H$ = 30 years")):
        for k in bm.AUTH:
            th = thr[(H, 2, k)]
            ax.step(np.arange(H), np.where(np.isfinite(th), th, np.nan), where="post",
                    label=bm.AUTH_NAME[k], **nostyle_marker(k))
        ax.set_xlim(0, H - 1); ax.set_xlabel("Year"); sub(ax, lab, y=-0.27)
    axs[0].set_ylabel("Threshold"); axs[0].legend(loc="upper left")
    fig.subplots_adjust(wspace=0.1, bottom=0.24)
    save(fig, "Fig8_finite_horizon")


# ------------------------------------------------------------------ Fig. 9  demand expansion
def fig8_expansion(demand_expansion):
    t = demand_expansion[demand_expansion.scenario == bm.SC_NAME[2]].reset_index(drop=True)
    short = {"Bridge-specific factors (base)": "Base case",
             "PBB AADT 54,500 instead of 56,000": "Pensacola Bay AADT = 54,500",
             "PBB AADT 58,000 instead of 56,000": "Pensacola Bay AADT = 58,000",
             "One common factor for both bridges": "One factor for both bridges"}
    labels = [short.get(v, v.replace("Garcon weekend factor without 2020-08-", "Garcon weekend, drop Aug ")) for v in t.variant]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.92, 66 * MM), sharey=True)
    y = np.arange(len(t))[::-1]
    axs[0].plot(t.toll_N0, y, "o", color=K, mfc="white", mew=1.0)
    axs[0].axvline(t.toll_N0.iloc[0], color=GRY, lw=0.7)
    axs[1].plot(t.N_time_consistent, y, "o", color=K, mfc="white", mew=1.0, label="Time-consistent")
    axs[1].plot(t.N_sophisticated, y, "^", color=V_, mew=1.0, label="Sophisticated")
    axs[1].axvline(t.N_time_consistent.iloc[0], color=GRY, lw=0.7)
    axs[0].set_yticks(y); axs[0].set_yticklabels(labels)
    axs[0].set_ylim(-0.6, len(t) - 0.4)
    axs[0].set_xlabel("Optimal toll at $N_0$ (\\$)"); axs[1].set_xlabel("Threshold")
    axs[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); sub(axs[0], "(a)", y=-0.27); sub(axs[1], "(b)", y=-0.27)
    fig.subplots_adjust(wspace=0.08, bottom=0.26)
    save(fig, "Fig8_demand_expansion")
