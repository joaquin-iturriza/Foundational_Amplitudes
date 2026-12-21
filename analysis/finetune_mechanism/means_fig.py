"""One ranked figure of seed geometric means with a bar of one seed s.d. in log, one named row per arm (Joaquin, D254:
means with error bars, never one marker per seed; 2026-12-21: arms named on the axis, no colours to decode).
groups: [(heading or None, [(label, per-seed values, number of blown-up seeds)])], drawn in the given order."""
import json
import os
import subprocess
import textwrap
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
XLABEL = r"$\mathrm{MSE}_{\rm val,\,best}(\ln|\mathcal{M}|^2)$ on $q\bar q\to Z+4g$"

COLOURS = {  # longest prefix first: the start a curve's label names
    "from scratch, log-rescaled momenta and pair logs": "#D55E00", "from scratch": "#0072B2",
    "fine-tuned, current setup": "#009E73", "fine-tuned, 28-process parent without": "#CC79A7",
    "fine-tuned, 9-process parent": "#555555"}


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


def curves_fig(out, arms, ylabel=r"$\mathrm{MSE}_{\rm val}(\ln|\mathcal{M}|^2)$ on $q\bar q\to Z+4g$"):
    """Validation curves of each arm as the geometric mean over its seeds, the bar one seed s.d. in log, against the
    fraction of the run (tools/plot.py kind metric, legend in its own box). arms: [(label, [curve per seed])]; the
    seed curves of one arm share their length (asserted)."""
    spec_arms, recs = {}, []
    for i, (label, cs) in enumerate(arms):
        col = COLOURS[next(k for k in COLOURS if label.replace("\n", " ").startswith(k))]   # one colour per start, every figure
        a = np.log(np.array([np.asarray(c, float) for c in cs]))
        assert a.ndim == 2 and len(a) >= 2, (label, [len(c) for c in cs])
        m, sd = a.mean(0), a.std(0, ddof=1)
        spec_arms[f"a{i}"] = {"label": textwrap.fill(f"{label}, {len(a)} seeds".replace("\n", " "), 30), "color": col, "marker": "", "line": "-"}
        for j in range(a.shape[1]):
            g = float(np.exp(m[j]))
            recs.append({"arm": f"a{i}", "x": (j + 1) / a.shape[1], "y": g,
                         "yerr": [g - float(np.exp(m[j] - sd[j])), float(np.exp(m[j] + sd[j])) - g]})
    spec = {"kind": "metric", "out": out, "records": recs, "arms": spec_arms, "yscale": "log", "legend_cell": True, "legend_pt": "min",
            "xlabel": r"fraction of the run, $t/T$", "ylabel": ylabel}
    json.dump(spec, open(out + ".spec.json", "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), out + ".spec.json"], check=True)
