#!/usr/bin/env python3
"""Step 18 (D672 b): the lr centre of the Z+4g searches by HPO rule 2, read off the measured lr*(t, D) surface
(analysis/hpo_optima/hpo_optima.json, family scaling_p, the records make_fig_2d.py draws): the high-D row (the largest
n_train, D saturates past ~2k) past the peak t* ~ 3000, its median optimum per t, a log-log fit lr = A t^b, evaluated at
the search's horizon (default 2e5 steps; the row stops at ~1.8e4, so this is an extrapolation)."""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = float(sys.argv[1]) if len(sys.argv) > 1 else 2e5
recs = json.load(open(os.path.join(HERE, "..", "hpo_optima", "hpo_optima.json")))
bv = lambda r: (r["hp_best"].get("training.lr") or {}).get("val")
sp = [r for r in recs if r["family"] == "scaling_p" and r["converged"] and bv(r)]
D = max(r["n_train"] for r in sp if r["n_train"])
g = collections.defaultdict(list)
for r in sp:
    if r["n_train"] == D and r["t_steps"] >= 3000:
        g[r["t_steps"]].append(np.log(bv(r)))
ts = sorted(g)
y = [np.median(g[t]) for t in ts]
b, a = np.polyfit(np.log(ts), y, 1)
c = float(np.exp(a + b * np.log(T)))
print(json.dumps({"D_row": D, "points": {int(t): [float(np.exp(m)), len(g[t])] for t, m in zip(ts, y)},
                  "slope": float(b), "T": T, "centre": c, "window": [c / 3, 3 * c],
                  "rule_decay_from_1e5": 9e-4 * (T / 1e5) ** -0.55}, indent=1))
