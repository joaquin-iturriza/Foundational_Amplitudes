"""ft_edge step 29 (after the data, from step 23's words-check): which change of the fine-tune's weights loses its lead, and which events reverse the squared
error's order at batch 177. The fine-tune with the fitted output layer against scratch at the parent's standardization, 34000 steps, batches 177, 385, 710.
  parts    along k/T, one panel per setting: the val median of the fine-tune; of its blocks at step k under the output layer of step 4; of its output layer at step k on the
           blocks of step 4; of a new linear fit on its last block's output; and of the network from scratch
  groups   along k/T, one panel per group of weights: the distance from the start; the fine-tune's output layer from its fit (step 4, s29_head.py)
  events   batch 177, the 46838 pool events outside each seed's draw (s26_start.py pool, data/step29_pool_args.txt): the share of the squared error carried by the n events
           with the largest errors, and the errors along |cos theta_t|, at k = 23320 and 34000
    python3 analysis/ft_edge/s29_fig.py [--claims]   -> figs/ft_edge_s29_{parts,groups,events}.{png,pdf}, data/s29_{...}_spec.json, data/s29_fig.json
    python3 analysis/ft_edge/s29_fig.py --fetch      the head read's line (the CPU job's stdout) -> data/step29_head.json, the pool files -> runs/ftedge_s26_start
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s22b_traj_fig as TF  # noqa: E402
import s23_fig as F  # noqa: E402
import s23_read as R  # noqa: E402

DATA, T, K1 = R.DATA, TF.T, 4
SETT = {n: (x, y, l) for n, (x, y, l, *_) in F.SETT.items()}
med = lambda s: s["val"]["med_r"]
PARTS = {"scratch": ("from scratch, parent's $\\mu$, $\\sigma$", "grey", "s", lambda s: s["val"]["med_r"]),
         "ft": ("fine-tuned", "sky", "v", med),
         "body": ("its blocks at step $k$,\noutput layer of step 4", "vermillion", "^", lambda s: s["swap"]["head_k1_body_k"]),
         "head": ("its output layer at step $k$,\nblocks of step 4", "purple", "o", lambda s: s["swap"]["head_k_body_k1"]),
         "refit": ("new output layer fitted\non its blocks at step $k$", "green", "D", lambda s: s["refit_blocks"]["b7"])}
GROUP = (("embedding_frames", "embedding"), ("block0", "block 0"), ("block4", "block 4"), ("block7", "block 7"), ("head", "output layer"))


def plot(name, spec):
    p = os.path.join(DATA, f"s29_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s29_{name}", **F.PROC, "sharey": False, "legend_spare": True, "process_loc": "lower left", **spec}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def band_arms(arms, ms=2.5):
    out = {}
    for a, (l, c, m, *z) in arms.items():
        out |= {a: {"label": l, "color": c, "marker": m, "ms": ms, "line": "--" if "dash" in z else "-", **({"open": True} if "dash" in z else {})},
                a + "b": {"label": None, "color": c, "band": True}}
    return out


def put(rec, cl, p, a, k, v, key):
    TF.add(rec, p, a, k / T, v)
    cl.setdefault(key, {}).setdefault(a, {})[f"{k / T:.3g}"] = R.r3(R.gm(v))


def parts(tr):
    rec, cl = [], {}
    for p, (n, (x, y, _)) in enumerate(SETT.items()):
        for a, (_, _, _, f) in PARTS.items():
            net = tr[y if a == "scratch" else x]
            for k in sorted(net[43]):
                if k:
                    put(rec, cl, p, a, k, [f(s[k]) for s in net.values()], n)
    plot("parts", {"arms": band_arms({a: v[:3] for a, v in PARTS.items()}), "records": rec, "ncols": 2, "xscale": "log",
                   "panels": [{"label": l, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$", "yscale": "log", "ylim": [1e-6, 3e2], "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1], "loc": "upper left"}
                              for _, _, l in SETT.values()]})
    return cl


def groups(tr, fit):
    """fit: {run dir: {step: s29_head.moved}}; the fine-tune's output layer is read from step 4, where it is still its fit"""
    rec, cl, arms = [], {}, {}
    for n, (x, y, *_) in F.SETT.items():
        l, c = F.SETT[n][2], F.SETT[n][3]
        arms |= {f"ft{n}": ("fine-tuned, " + l.replace(", ", ",\n", 1), c, "v"), f"scr{n}": ("from scratch, " + l.replace(", ", ",\n", 1), c, "s", "dash")}
        for p, (g, _) in enumerate(GROUP):
            for a, net in ((f"ft{n}", tr[x]), (f"scr{n}", tr[y])):
                for k in sorted(net[43]):
                    if g == "head" and a.startswith("ft"):
                        h = [fit[rd][str(k)] for rd in fit["runs"][x]] if k > K1 else None
                        v = h and [q["d"] / q["n4"] for q in h]
                    else:
                        v = [s[k]["dist_rel"][g] for s in net.values()] if k else None
                    if v:
                        put(rec, cl, p, a, k, v, g)
    plot("groups", {"arms": band_arms(arms), "records": rec, "ncols": 3, "xscale": "log", "panel_loc": "upper left",
                    "panels": [{"label": l, "ylabel": r"$\Delta_g(k)$", "yscale": "log", "ylim": [3e-7, 60], "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for _, l in GROUP]})
    return cl


def heads():
    d = json.load(open(os.path.join(DATA, "step29_head.json")))
    d["runs"] = {}
    for f, names in (("step21_runs.json", {"LP": "LP"}), ("step22_runs.json", {"LPs": "LP*"}), ("step23b_runs.json", {"LPh": "LPh"})):
        for r in json.load(open(os.path.join(DATA, f))):
            if r.get("rid") and r["arm"] in names:
                d["runs"].setdefault(names[r["arm"]], []).append(r["run_dir"])
    return d


def main():
    tr = {**TF.trajs(), **F.trajs()}
    out = {"parts": parts(tr)}
    if os.path.exists(os.path.join(DATA, "step29_head.json")):
        out["groups"] = groups(tr, heads())
    json.dump(out, open(os.path.join(DATA, "s29_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
