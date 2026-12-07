"""Checks of toll_model.py against the manuscript and the source papers.  Run:  python verify_model.py"""
import math

import numpy as np

import toll_model as tm

p = tm.Params()
DATA = tm.load_data()
if DATA is None:
    raise SystemExit(f"No data: {tm.DATA_FILE} is missing.")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. Calibration: no toll at 2020 demand reproduces the observed bridge flows (Eq. 3 inverted)
m = tm.Market(p, DATA)
e = m.equilibrium(1.0, 0.0)
err = np.max(np.abs(e["V2"] - m.v_obs) / np.maximum(m.v_obs, 1))
check("Model reproduces observed hourly flows at 2020 demand, no toll", err < 1e-6, f"max rel. error {err:.1e}")

# 2. Equilibrium conditions with elastic demand
N, tau = 2.0, 3.0
e = m.equilibrium(N, tau)
cost2 = m.A2 + tau + m.b * e["V2"]
dem = N * m.qbar0 * np.exp(-p.omega * e["mu"])
check("Elastic-demand equilibrium: used route cost = trip cost; demand follows the demand function",
      np.allclose(cost2[e["V1"] == 0], e["mu"][e["V1"] == 0], rtol=1e-6) and np.allclose(dem, e["q"], rtol=1e-6))

# 3. Lambert-W solution equals a plain bisection
qb, A, b = 2.0 * m.qbar0, m.A2 + 1.0, m.b
lo, hi = np.full_like(qb, A), A + 500.0
for _ in range(200):
    mid = 0.5 * (lo + hi); f = qb * np.exp(-p.omega * mid) - (mid - A) / b
    lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
e = m.equilibrium(2.0, 1.0)
check("Lambert-W equilibrium equals bisection", np.allclose(e["mu"][e["V1"] == 0], (0.5 * (lo + hi))[e["V1"] == 0], rtol=1e-9))

# 4. Scenario 3 (Proposition 2): with fixed demand, any positive toll raises total cost at every demand level
worse = all(m.annual(N, t)["tc"] > m.annual(N, 0.0)["tc"] for N in (0.5, 1, 2, 4, 6) for t in (0.01, 0.5, 2, 5, 20, 40))
check("Scenario 3: every positive toll raises total cost (Proposition 2)", worse)

# 5. Root b1 with no jumps equals the closed form of Guo et al. (2018)
q = tm.Params(lamJ=0.0)
T = tm.timing((-2e6, -1e7, 8e6), q)
s2 = q.sigma ** 2
b1_closed = 0.5 - q.eta / s2 + math.sqrt((q.eta / s2 - 0.5) ** 2 + 2 * q.rho / s2)
check("Characteristic root with no jumps equals Guo et al. (2018)", abs(T["b1"] - b1_closed) < 1e-9, f"{T['b1']:.6f}")

# 6. With no constant term and no jumps the triggers reduce to Guo et al. (2018) Eqs. 21 and 38
q = tm.Params(lamJ=0.0, Cp_M=0.0, Delta=0.0)
T = tm.timing((0.0, -1e7, 8e6), q)
pi0, pi1 = T["l2"], T["l1"]
guo21 = (pi1 * (T["b1"] - 0.5) / (pi0 * (1 - T["b1"]))) ** 2
guo38 = (pi1 * (T["bt"] - 0.5) / (pi0 * (1 - T["bt"]))) ** 2
check("Time-consistent trigger reduces to Guo et al. (2018) Eq. 21", abs(T["Nstar"] - guo21) < 1e-9 * guo21)
check("Sophisticated trigger reduces to Guo et al. (2018) Eq. 38", abs(T["NS"] - guo38) < 1e-9 * guo38)

# 7. Value matching and smooth pasting at every trigger (Scenario 2, with jumps)
curve = tm.benefit_curve(p, DATA, 2)
fit = tm.fit_benefit(curve, p)
T = tm.timing(fit["beta"], p)
F, l1, l2, b1, b2, a1, eps = T["F"], T["l1"], T["l2"], T["b1"], T["b2"], T["a1"], p.eps
dF = lambda N: l1 / (2 * math.sqrt(N)) + l2
V, dV = (lambda N: a1 * N ** b1), (lambda N: a1 * b1 * N ** (b1 - 1))
Ns, NN, NS = T["Nstar"], T["NN"], T["NS"]
check("Value matching and smooth pasting at N*", abs(V(Ns) - F(Ns)) < 1e-6 * abs(F(Ns)) and abs(dV(Ns) - dF(Ns)) < 1e-6 * abs(dF(Ns)))
a2 = (F(NN) - eps * V(NN)) / NN ** b2
check("Smooth pasting at the naïve trigger", abs(b2 * a2 * NN ** (b2 - 1) + eps * dV(NN) - dF(NN)) < 1e-6 * abs(dF(NN)))
a3 = (1 - eps) * F(NS) / NS ** b2
check("Smooth pasting at the sophisticated trigger", abs(b2 * a3 * NS ** (b2 - 1) + eps * F(NS) * b1 / NS - dF(NS)) < 1e-6 * abs(dF(NS)))

# 8. Simulated demand matches the expected value of the jump-diffusion
q = tm.Params(n_paths=40000)
x = tm.simulate_paths(q, 10)[:, -1]
mean_sim, mean_eq = np.exp(x).mean(), math.exp((q.eta + q.lamJ * q.U) * 10)
check("Simulated demand mean matches the jump-diffusion at year 10", abs(mean_sim / mean_eq - 1) < 0.01, f"{mean_sim:.4f} vs {mean_eq:.4f}")

# 9. Finite horizon: with no present bias, naive and sophisticated equal time-consistent; a long horizon with the
#    fitted benefit approaches the infinite-horizon trigger (annual instead of continuous decisions, so not exact)
q = tm.Params(finite=True, H=40, eps=1.0)
fh = tm.finite_horizon(q, curve, fit["beta"])
same = all(np.array_equal(fh["thresholds"]["time_consistent"], fh["thresholds"][k]) for k in ("naive", "sophisticated"))
check("Finite horizon, ε = 1: naïve and sophisticated policies equal the time-consistent one", same)
orig = tm.B_interp
tm.B_interp = lambda c, beta, N: tm.B_fit(beta, np.asarray(N, float))
q = tm.Params(finite=True, H=150, eps=1.0)
th = tm.finite_horizon(q, curve, fit["beta"])["thresholds"]["time_consistent"][0]
tm.B_interp = orig
Ninf = tm.timing(fit["beta"], tm.Params(eps=1.0))["Nstar"]
check("Long finite horizon approaches the infinite-horizon trigger (within 5%)", abs(th / Ninf - 1) < 0.05, f"{th:.3f} vs {Ninf:.3f}")

# 10. Finite horizon: a longer horizon never makes tolling less valuable for the time-consistent authority
vals = [tm.finite_horizon(tm.Params(finite=True, H=H), curve, fit["beta"])["value_tc"] for H in (10, 20, 30)]
check("Finite horizon: value is non-decreasing in the horizon", vals[0] <= vals[1] <= vals[2], ", ".join(f"${v / 1e6:.1f}M" for v in vals))

print(f"[INFO] Scenario 2 ordering: N^S = {NS:.3f}, N^N = {NN:.3f}, N* = {Ns:.3f} -> {'holds' if NS < NN < Ns else 'does NOT hold'}")
print(f"[INFO] Scenario 2 fit of the benefit form: R² = {fit['r2']:.3f}")
raise SystemExit(0 if all(results) else 1)
