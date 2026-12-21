"""One ranked figure of seed geometric means with a bar of one seed s.d. in log, one named row per arm (Joaquin, D254:
means with error bars, never one marker per seed; 2026-12-21: arms named on the axis, no colours to decode).
groups: [(heading or None, [(label, per-seed values, number of blown-up seeds)])], drawn in the given order."""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
XLABEL = r"$\mathrm{MSE}_{\rm val,\,best}(\ln|\mathcal{M}|^2)$ on $q\bar q\to Z+4g$"


def ranked_means(out, groups, xlabel=XLABEL, xticks=None):
    arms = {"mean": {"label": "geometric mean over seeds, bar: one seed s.d. in log", "color": "black", "marker": "o",
                     "line": ""}}
    recs, heads = [], []
    for gi, (head, rows) in enumerate(groups):
        for ri, (label, v, nb) in enumerate(rows):
            ly = np.log(np.asarray(v, float))
            assert len(ly) >= 2 and np.all(np.isfinite(ly)), (label, v)
            g, sd = float(np.exp(ly.mean())), float(ly.std(ddof=1))
            row = f"g{gi}|{ri}"
            if head and ri == 0:
                heads.append([row, head])
            recs.append({"arm": "mean", "row": row, "x": g, "xerr": [g - g * np.exp(-sd), g * np.exp(sd) - g],
                         "label": f"{label}, {len(v)} seeds" + (f" ({nb} blew up)" if nb else "")})
    spec = {"kind": "ranked", "out": out, "records": recs, "arms": arms, "order": "given", "headings": heads,
            "xscale": "log", "h_mult": 2.2, "xlabel": xlabel, **({"xticks": xticks} if xticks else {})}
    path = out + ".spec.json"
    json.dump(spec, open(path, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)
