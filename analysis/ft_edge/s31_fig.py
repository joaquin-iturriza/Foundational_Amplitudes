"""ft_edge step 31's figures (step31_design.txt, "Figures"), from s31_read.load's runs.
  sizes    one-loop t t~: the last step's val median and MSE of ln r, and the test median at the lowest validation loss, against D_train; S, SP, LP
  traj     one-loop t t~ at D_train = 1000 and 10^4 along k/T: the val median, and that of a new linear fit on the last block's output
  groups   the same runs: the distance of the embedding and three blocks from the start
    python3 analysis/ft_edge/s31_fig.py [sizes|traj|groups]...   -> figs/ft_edge_s31_<name>.{png,pdf}, data/s31_<name>_spec.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s31_read as R  # noqa: E402
from s22b_traj_fig import add  # noqa: E402

T = 8500
ARM = {"S": ("from scratch, target's own $\\mu$, $\\sigma$", "blue", "o"), "SP": ("from scratch, parent's $\\mu$, $\\sigma$", "green", "D"),
       "LP": ("fine-tuned, parent's $\\mu$, $\\sigma$", "sky", "v")}
SIZE = {"d3": 1000, "d3p5": 3162, "d4": 10000}
KX = {"xlabel": r"$k/T$, $k$ the step", "yscale": "log"}
gm = lambda v: float(np.exp(np.mean(np.log(v))))


def arms(dx=False):
    out = {a: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-", **({"dx": 1 + 0.05 * (i - 1)} if dx else {})} for i, (a, (l, c, m)) in enumerate(ARM.items())}
    return out if dx else out | {a + "b": {"label": None, "color": c, "band": True} for a, (_, c, _) in ARM.items()}


def plot(name, **spec):
    p = os.path.join(R.DATA, f"s31_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s31_{name}", "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "sharey": False, "legend_spare": True, "xscale": "log", "ncols": 2, **spec},
              open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def sizes(tr):
    rec = []
    for p, get in enumerate((lambda s: s["val"]["med_r"], lambda s: s["val"]["mse"], lambda s: s["test_med"])):
        for a in ARM:
            for d, n in SIZE.items():
                v = R.E(tr, f"{a} {d}", get)
                rec.append({"panel": p, "arm": a, "x": n, "y": gm(v), "yerr": [gm(v) - float(v.min()), float(v.max()) - gm(v)]})
    x = {"xlabel": r"training events $D_{\rm train}$", "yscale": "log", "label": ""}
    plot("sizes", arms=arms(True), records=rec, process_loc="upper right",
         panels=[{**x, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$"}, {**x, "ylabel": r"$\mathrm{MSE}_{\rm val}(\ln r)$"}, {**x, "ylabel": r"$\mathrm{med}_{\rm test}|\ln r|$"}])


def along(tr, name, what):
    """what: [(panel dict, D tag, value of a step)]"""
    rec = []
    for p, (_, d, f) in enumerate(what):
        for a in ARM:
            net = tr[f"{a} {d}"]
            for i, s0 in enumerate(net[43]):
                if s0["step"]:
                    add(rec, p, a, s0["step"] / T, [f(st[i]) for st in net.values()])
    plot(name, arms=arms(), records=rec, legend_spare=False, legend="upper left", panels=[{**KX, "vlines": [0.1], **q} for q, *_ in what])


def traj(tr):
    along(tr, "traj", [({"label": y + rf"$D_{{\rm train}}={l}$", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$", "ylim": yl, "loc": "lower left"}, d, f)
                       for y, yl, f in (("", [1e-6, 1e3], lambda s: s["val"]["med_r"]), ("output layer refitted, ", [1e-6, 1e3], lambda s: s["refit_blocks"]["b7"]))
                       for d, l in (("d3", "1000"), ("d4", "10^4"))])


def groups(tr):
    along(tr, "groups", [({"label": rf"{n}, $D_{{\rm train}}={l}$", "ylabel": r"$\|\theta_k-\theta_0\|/\|\theta_0\|$", "loc": "lower right", "ylim": [1e-6, 30]}, d, lambda s, g=g: s["dist_rel"][g])
                         for g, n in (("embedding_frames", "embedding"), ("block0", "block 0"), ("block7", "block 7")) for d, l in (("d3", "1000"), ("d4", "10^4"))])


if __name__ == "__main__":
    tr, _ = R.load()
    for n in sys.argv[1:] or ("sizes", "traj", "groups"):
        {"sizes": sizes, "traj": traj, "groups": groups}[n](tr)
