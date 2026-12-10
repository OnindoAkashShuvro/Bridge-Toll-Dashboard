"""Pre-computes the benefit curves of the default inputs so the dashboard opens without waiting.
Run after changing the model or the data:  python precompute.py"""
import pandas as pd
from dataclasses import replace

import corridor_model as cm

g, c, _ = cm.load_groups()
out = {}
for tau1 in cm.GARCON_TOLLS.values():
    p = cm.base_params(tau1=tau1)
    out[("pensacola",) + cm.market_key(p)] = cm.curves(p, g, c, progress=lambda f, m: print(f"{f:.0%} {m}"))
cm.save_precomputed(out)
print("saved", cm.PRECOMPUTED, len(out))
