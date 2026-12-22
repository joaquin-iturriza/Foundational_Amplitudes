"""ft_edge: the H8 figure, the first 92 steps of step 17's six arms on all D = 3162 training events (data/h8_read.json).
    python3 analysis/ft_edge/h8_fig.py      -> data/h8_fig_spec.json, figs/ft_edge_h8.{png,pdf}
Per arm the median over its three seeds, the band (bars in the last panel) the lowest and highest seed. Step 0 is left
out: it is the rebuilt run before the linear probe (the warmup's lr is 0 at step 0, so step 1 is each run's start).
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from h8_summary import ARM  # noqa: E402
from s17_read import ARMS  # noqa: E402

Y = {"nll": r"$L(k)-L(1)$",
     "ln_sigma": r"$\langle\ln\sigma\rangle$",
     "mse_ln": r"$\langle(\ln((V/B)_{\rm pred}/(V/B)_{\rm true}))^2\rangle$",
     "r2_over_s2": r"$\langle r^2/\sigma^2\rangle$"}
GR = r"$|g_\sigma|\,/\,|g_\mu|$ at step $k$"


def main():
    runs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"]
    by = {}
    for r in runs:
        assert "error" not in r and "ftedge_s17_" in r["run_dir"], r["run_dir"]
        by.setdefault(ARM[r["run_dir"][-2]], []).append(r)
    assert all(len(v) == 3 for v in by.values()) and set(by) == set(ARMS), {a: len(v) for a, v in by.items()}
    arms = {}
    for a, (lab, c, m) in ARMS.items():
        arms[a] = {"label": lab, "color": c, "marker": m, "ms": 2.5}
        arms[a + "_b"] = {"label": None, "color": c, "band": True}
        arms[a + "_g"] = {"label": None, "color": c, "marker": m, "ms": 3, "line": ""}   # three reads: markers alone
    rec = []
    for p, q in enumerate(Y):
        for a in ARMS:
            for k in sorted({s["step"] for s in by[a][0]["steps"]} - {0}):
                at = lambda r, j: next(s for s in r["steps"] if s["step"] == j)[q]
                v = [at(r, k) - (at(r, 1) if q == "nll" else 0.0) for r in by[a]]   # the loss as its change from the start
                rec += [{"panel": p, "arm": a, "x": k, "y": float(np.median(v))},
                        {"panel": p, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}]
    off = {a: 1.06 ** (i - (len(ARMS) - 1) / 2) for i, a in enumerate(ARMS)}   # dodge in k on the log axis
    for a in ARMS:
        for kb in ("1", "5", "10"):
            v = [r["grad"][kb]["all"]["norm_sigma"] / r["grad"][kb]["all"]["norm_mu"] for r in by[a]]
            m = float(np.median(v))
            rec.append({"panel": 4, "arm": a + "_g", "x": int(kb) * off[a], "y": m, "yerr": [m - min(v), max(v) - m]})
    panels = [{"label": "", "ylabel": Y["nll"], "yscale": "symlog", "ylinthresh": 0.1},
              {"label": "", "ylabel": Y["ln_sigma"], "yscale": "linear"},
              {"label": "", "ylabel": Y["mse_ln"], "yscale": "log"},
              {"label": "", "ylabel": Y["r2_over_s2"], "yscale": "log"},
              {"label": "", "ylabel": GR, "yscale": "log", "xticks": [1, 5, 10], "xticklabels": ["1", "5", "10"]}]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_h8", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "spare_h_mult": 0.5, "xscale": "log",
            "xlabel": "training step $k$", "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": panels}
    p = os.path.join(HERE, "data", "h8_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
