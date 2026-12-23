"""ft_edge step 26's figures (step26_design.txt, "Figures"), from s26_read.py's reads; written before the full pool, start and momentum reads.
  angle     |ln r| at k = T over the pool events in neither the seed's draw nor the 25 added, against 1 - |cos theta_t|, cos < 0 and cos > 0: the fine-tune and
            scratch, trained on the seed's own draw and on the draw with the 25 events that span the pool's range (binned geometric means)
  sets      g = the geometric mean of |ln r| on the design's sets O_ang, O_end and mid along k/T, every network trained on its own draw
  start     B: t_k, the mean over the blocks of CKA with the parent, fine-tune and scratch at each setting, with d(k), the share of the start the weight decay leaves
  momentum  C: |buf| and s over the 100 optimizer steps, from 23320 and 34000 as scheduled and from 23320 with the weights held still
    python3 analysis/ft_edge/s26_fig.py [angle|sets|start|momentum]...   -> figs/ft_edge_s26_<name>.{png,pdf}, data/s26_<name>_spec.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s26_edge as E  # noqa: E402
import s26_read as R  # noqa: E402
from s22b_traj_fig import add  # noqa: E402

PARENT = r"parent's $\mu$, $\sigma$"
LAB = {"S": (r"scratch, target's own $\mu$, $\sigma$", "blue", "o"), "SPatS": ("scratch, " + PARENT, "green", "D"), "LP": ("fine-tuned, fitted head", "sky", "v"),
       "C": ("fine-tuned, its head", "#4d4d4d", "P")}
MIX = {"SPatS": ("scratch, own events", "green", "D"), "SPatS_fill": ("scratch, 25 added", "orange", "^"), "LP": ("fine-tuned, own events", "sky", "v"), "LP_fill": ("fine-tuned, 25 added", "vermillion", "s")}
BINS = np.r_[0, np.geomspace(1e-4, 1, 13)]   # source: display only, no number is read from it


def arms(lab):
    return {k: v for a, (l, c, m) in lab.items() for k, v in ((a, {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-"}), (a + "b", {"label": None, "color": c, "band": True}))}


def plot(name, **spec):
    p = os.path.join(R.DATA, f"s26_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s26_{name}", "sharey": False, "legend_spare": True, "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left", **spec}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def angle():
    c = np.load(E.NPZ)["c"].astype(float)
    hull = np.array(json.load(open(os.path.join(R.DATA, "s26_hull_rows.json"))))
    y = 1 - np.abs(c); rec, val = [], {}
    for (a, s), rd in R.runs().items():
        if a not in MIX:
            continue
        z = np.load(os.path.join(R.OUT, R.name(rd) + "_pool.npz")); r = np.abs(z["lnr"][list(z["steps"]).index(R.T)].astype(float)) + 1e-12
        new = np.ones(E.N_POOL, bool); new[E.draw(s)] = new[hull] = False
        for p, side in enumerate((c < 0, c > 0)):
            for i, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
                m = new & side & (y >= lo) & (y < hi)
                if m.sum() >= 3:   # an emptier bin is one event's error
                    val.setdefault((p, a, i), []).append((float(np.exp(np.log(y[m]).mean())), float(np.exp(np.log(r[m]).mean()))))
    for (p, a, i), v in val.items():
        add(rec, p, a, R.gm([x for x, _ in v]), [q for _, q in v])
    plot("angle", arms=arms(MIX), records=rec, ncols=3, xscale="log", panels=[{"label": l, "ylabel": r"$|\ln r|$, geometric mean", "yscale": "log", "xlabel": r"$1-|\cos\theta_t|$"} for l in (r"$\cos\theta_t<0$", r"$\cos\theta_t>0$")])


def sets():
    v, _ = R.pool_values(); rec = []
    q = (("O_ang", r"outside, $|\cos\theta_t|>0.99$"), ("O_end", r"outside, ends of $\sqrt{s}$"), ("mid", r"inside, $|\cos\theta_t|<0.5$"))
    for p, (m, _) in enumerate(q):
        for a in LAB:
            for k in sorted({k for d in v[a].values() for k in d if k}):
                add(rec, p, a, k / R.T, [d[k][m] for d in v[a].values() if k in d])
    plot("sets", arms=arms(LAB), records=rec, ncols=4, xscale="log", panels=[{"label": "", "ylabel": "$g$, " + l, "yscale": "log", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for _, l in q])


def start():
    b = R.part_b(); rec = []
    lab = {"ft": ("fine-tuned, fitted head", "sky", "v"), "sc": ("from scratch, " + PARENT, "green", "D")}
    for p, pair in enumerate((("LP", "SPatS"), ("LPs", "SPs"))):
        for z, a in zip(("ft", "sc"), pair):
            for k, x in sorted(b["t"][a].items()):
                if k:
                    add(rec, p, z, k / R.T, list(x.values()))
        for k, x in sorted(b["d"][pair[0]].items()):
            if k:
                rec.append({"panel": p, "arm": "d", "x": k / R.T, "y": float(np.mean(list(x.values())))})
    plot("start", arms={**arms(lab), "d": {"label": "share of the start left by the weight decay", "color": "grey", "line": "--", "marker": ""}}, records=rec, ncols=3, xscale="log", panels=[
        {"label": l, "ylabel": "CKA with the parent, mean over blocks", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for l in (r"batch 385, lr $1.8\times10^{-3}$", r"batch 710, lr $2.9\times10^{-2}$")])


def momentum():
    c = {(23320, "schedule"): ("from $k/T=0.686$, as scheduled", "blue", "o"), (R.T, "schedule"): ("from the last step, as scheduled", "vermillion", "s"), (23320, "still"): ("from $k/T=0.686$, weights held still", "orange", "^")}
    nets, rec = {"LP": LAB["LP"][0], "SPatS": LAB["SPatS"][0], "S": LAB["S"][0]}, []
    for j, a in enumerate(nets):
        got = {}
        for (b, s), rd in R.runs().items():
            f = os.path.join(R.OUT, R.name(rd) + "_momentum.json")
            if b == a and os.path.exists(f):
                for r in json.load(open(f))["reads"]:
                    if not r.get("missing"):
                        for i, key in enumerate(("buffer", "grad_muon")):
                            got.setdefault((i, r["step"], r["mode"]), []).append(r[key])
        for (i, k, m), v in got.items():
            for n in range(4, len(v[0]), 8):   # every eighth of the 100 steps, display only
                add(rec, 3 * i + j, f"{k}{m}", n + 1, [x[n] for x in v])
    plot("momentum", arms=arms({f"{k}{m}": l for (k, m), l in c.items()}), records=rec, ncols=3, panels=[
        {"label": l, "ylabel": y, "yscale": "log", "xlabel": "optimizer steps after the checkpoint"} for y in ("$|m|$, Muon's momentum", "clipped gradient's norm on Muon's matrices") for l in nets.values()])


if __name__ == "__main__":
    for n in sys.argv[1:] or ("angle", "sets", "start", "momentum"):
        globals()[n]()
