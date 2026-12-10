"""Checks of the dashboard model.  Run:  python verify_model.py"""
import numpy as np

import corridor_model as cm

bm = cm.bm
p = cm.base_params()
g, c, t = cm.load_groups()
mk = cm.WebMarket(p, g, c)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'pass' if cond else 'FAIL'}] {name} {detail}")


# 1. the calibrated market reproduces the observed hourly flows of both routes in every cell
e = mk.solve(1.0, 0.0)
dev = max(np.abs(e["v1"].sum(1) - mk.mk1).max(), np.abs(e["v2"].sum(1) - mk.mk2).max())
check("base-year flows reproduced", dev < 1e-6, f"(largest difference {dev:.1e} veh/h)")

# 2. exact equilibrium agrees with the method of successive averages (Algorithm 2) in the busiest cells
busy = np.argsort(-(mk.mk1 + mk.mk2))[:3]
gaps = []
for cc in busy:
    ex = mk.solve(1.0, 3.0)
    ms = bm.msa_cell(mk, int(cc), 1.0, 3.0, p.tau1)
    gaps.append(max(abs(ms["V1"] - ex["v1"][cc].sum()), abs(ms["V2"] - ex["v2"][cc].sum())))
check("exact solver = MSA with a $3 toll", max(gaps) < 0.5, f"(largest difference {max(gaps):.3f} veh/h)")

# 3. pre-computed curves match a fresh computation at the base demand
pre = cm.find_precomputed("pensacola", cm.market_key(p))
check("pre-computed curves found for the default inputs", pre is not None)
if pre is not None:
    N = float(pre[2].N.iloc[3])
    t_, B_, _ = mk.best_toll(2, N, None, step=0.5)
    row = pre[2].iloc[3]
    check("pre-computed welfare curve reproduced", abs(t_ - row.toll) < 0.01 and abs(B_ - row.B) < 1e3,
          f"(N = {N:.3f}: toll {t_:.3f} vs {row.toll:.3f})")

# 4. Scenario 3 never tolls (Proposition 2)
check("total cost minimization never tolls", mk.best_toll(3, 1.0, None, step=0.5)[1] < 0)

# 5. results close to the analysis of the manuscript (computed from single trips)
R = cm.timing(p, pre, g, c)
th = R[2]["thresholds"]
check("welfare thresholds close to the analysis (1.003 / 0.920 / 0.906)",
      abs(th["time_consistent"] - 1.003) < 0.02 and abs(th["naive"] - 0.920) < 0.02 and abs(th["sophisticated"] - 0.906) < 0.02,
      f"({th['time_consistent']:.3f} / {th['naive']:.3f} / {th['sophisticated']:.3f})")
check("exact optimal welfare toll at N = 1 (analysis with single trips: $4.53)", abs(R[2]["base"]["toll"] - 4.53) < 0.05,
      f"(${R[2]['base']['toll']:.2f})")

# 6. census tracts: tract totals equal the corridor totals of trips with an end inside the two counties
out = cm.tract_outcomes(mk, 4.53, t)
inside = t[t.geoid != "external"].groupby("group").share.sum()
e0 = mk.solve(1.0, 0.0)
D = mk.days[:, None] / 365.0
gid = mk.gid.ravel(); q = (e0["q"] * D).ravel()
tot = sum(q[gid == k].sum() * s for k, s in inside.items())
check("tract totals add up", abs(out.q0.sum() - tot) < 1e-6 * tot, f"({out.q0.sum():,.1f} trips/day)")
print("\nAll checks passed." if ok else "\nSome checks FAILED.")
