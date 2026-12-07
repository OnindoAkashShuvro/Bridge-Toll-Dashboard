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
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. Calibration: with no toll at 2020 demand (N = 1) the equilibrium reproduces the observed bridge flows
m = tm.Market(p, DATA)
e = m.equilibrium(1.0, 0.0)
err = np.max(np.abs(e["V2"] - m.v_obs) / np.maximum(m.v_obs, 1))
check("Eq. 3 inverted: model reproduces observed hourly flows at N = 1, no toll", err < 1e-6, f"max rel. error {err:.1e}")

# 2. Equilibrium conditions (Eqs. 1-4) at another demand level and toll
N, tau = 2.0, 3.0
e = m.equilibrium(N, tau)
cost2 = m.A2 + tau + p.xi * m.a * e["V2"]
dem = N * m.qbar0 * np.exp(-p.omega * e["mu"])
ok = np.allclose(cost2[e["V1"] == 0], e["mu"][e["V1"] == 0], rtol=1e-6) and np.allclose(dem, e["q"], rtol=1e-6)
check("Eqs. 1-4: used route cost equals equilibrium cost; demand follows Eq. 3", ok)

# 2b. The exact Lambert-W equilibrium matches a plain bisection on Eq. 3 = Eq. 2 (no Garcon diversion)
qb, A, b = 2.0 * m.qbar0, m.A2 + 1.0, p.xi * m.a
lo, hi = np.full_like(qb, A), A + 500.0
for _ in range(200):
    mid = 0.5 * (lo + hi); f = qb * np.exp(-p.omega * mid) - (mid - A) / b
    lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
e = m.equilibrium(2.0, 1.0)
check("Lambert-W equilibrium equals bisection", np.allclose(e["mu"][e["V1"] == 0], (0.5 * (lo + hi))[e["V1"] == 0], rtol=1e-9))

# 3. Root b1 with no jumps equals the closed form of Guo et al. (2018) below Eq. 20
q = tm.Params(lamJ=0.0)
T = tm.timing((-2e6, -1e7, 8e6), q)
s2 = q.sigma ** 2
b1_closed = 0.5 - q.eta / s2 + math.sqrt((q.eta / s2 - 0.5) ** 2 + 2 * q.rho / s2)
check("Eq. 23 with λJ = 0 gives Guo et al. (2018) b1", abs(T["b1"] - b1_closed) < 1e-9, f"{T['b1']:.6f} vs {b1_closed:.6f}")

# 4. With l0 = 0 and no jumps, Eq. 26 reduces to Guo et al. (2018) Eq. 21 and Eq. 32 to Eq. 38
#    (pi0 = l2 > 0, pi1 = l1 < 0). l0 = 0 is obtained with beta0 = 0, K = 0 and Delta = 0.
q = tm.Params(lamJ=0.0, K_M=0.0, Delta=0.0)
T = tm.timing((0.0, -1e7, 8e6), q)
pi0, pi1 = T["l2"], T["l1"]
guo21 = (pi1 * (T["b1"] - 0.5) / (pi0 * (1 - T["b1"]))) ** 2
guo38 = (pi1 * (T["bt"] - 0.5) / (pi0 * (1 - T["bt"]))) ** 2
check("Eq. 26 reduces to Guo et al. (2018) Eq. 21 when l0 = 0", abs(T["Nstar"] - guo21) < 1e-9 * guo21, f"{T['Nstar']:.6f}")
check("Eq. 32 reduces to Guo et al. (2018) Eq. 38 when l0 = 0", abs(T["NS"] - guo38) < 1e-9 * guo38, f"{T['NS']:.6f}")

# 5. Value matching and smooth pasting hold at every trigger (default inputs, with jumps)
r = tm.run(p, DATA)
T = r["timing"]
F, l1, l2, b1, b2, a1, eps = T["F"], T["l1"], T["l2"], T["b1"], T["b2"], T["a1"], p.eps
dF = lambda N: l1 / (2 * math.sqrt(N)) + l2
V, dV = (lambda N: a1 * N ** b1), (lambda N: a1 * b1 * N ** (b1 - 1))
Ns, NN, NS = T["Nstar"], T["NN"], T["NS"]
check("Eq. 25 at N*: V = F and V' = F'", abs(V(Ns) - F(Ns)) < 1e-6 * abs(F(Ns)) and abs(dV(Ns) - dF(Ns)) < 1e-6 * abs(dF(Ns)))
a2 = (F(NN) - eps * V(NN)) / NN ** b2
check("Eq. 28 at N^N: smooth pasting of a2 N^b2 + εV", abs(b2 * a2 * NN ** (b2 - 1) + eps * dV(NN) - dF(NN)) < 1e-6 * abs(dF(NN)))
a3 = (1 - eps) * F(NS) / NS ** b2
FC = lambda N: eps * F(NS) * (N / NS) ** b1
dFS = b2 * a3 * NS ** (b2 - 1) + eps * F(NS) * b1 / NS
check("Eq. 31 at N^S: smooth pasting of a3 N^b2 + F_C", abs(dFS - dF(NS)) < 1e-6 * abs(dF(NS)))

# 6. Simulated demand matches Eq. 16 for E[N_t]
q = tm.Params(n_paths=40000, horizon=10)
rng = np.random.default_rng(1)
x = np.zeros(q.n_paths)
for _ in range(120):
    x += (q.eta - q.sigma ** 2 / 2) / 12 + q.sigma * math.sqrt(1 / 12) * rng.standard_normal(q.n_paths)
    x[rng.random(q.n_paths) < q.lamJ / 12] += math.log(1 + q.U)
mean_sim = np.exp(x).mean()
mean_eq16 = math.exp((q.eta + q.lamJ * q.U) * 10)
check("Eq. 15 simulation matches Eq. 16 mean at t = 10", abs(mean_sim / mean_eq16 - 1) < 0.01, f"{mean_sim:.4f} vs {mean_eq16:.4f}")

# 7. Ordering N^S < N^N < N* (proved in Guo et al. 2018 only for l0 = 0; reported, not required)
print(f"[INFO] Ordering at default inputs: N^S = {NS:.3f}, N^N = {NN:.3f}, N* = {Ns:.3f} "
      f"-> {'holds' if NS < NN < Ns else 'does NOT hold'}")
print(f"[INFO] Fit of Eq. 13: R² = {r['fit']['r2']:.3f}, largest error {100 * r['fit']['max_err']:.0f}% of the largest |B|")

raise SystemExit(0 if all(results) else 1)
