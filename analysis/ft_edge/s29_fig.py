"""ft_edge step 29 (after the data, from step 23's words-check): which change of the fine-tune's weights loses its lead, and which events reverse the squared
error's order at batch 177. The fine-tune with the fitted output layer against scratch at the parent's standardization, 34000 steps, batches 177, 385, 710.
  parts    along k/T, one panel per setting: the val median of the fine-tune; of its blocks at step k under the output layer of step 4; of its output layer at step k on the
           blocks of step 4; of a new linear fit on its last block's output; and of the network from scratch
  groups   along k/T, one panel per group of weights: the distance from the start; the fine-tune's output layer from its fit (step 4, s29_head.py)
  events   k = T, on the 46813 to 46815 pool events outside the seed's draw and the 25 extreme ones (s26_start.py pool, fetched by s26_read.py --fetch and with data/step29_pool_args.txt):
           the share of the summed (ln r)^2 that a network's own n largest hold, and the mean over the others; batch 385, 385 with the 25 extreme events trained on (step 26), 177
    python3 analysis/ft_edge/s29_fig.py [--claims]   -> figs/ft_edge_s29_{parts,groups,events}.{png,pdf}, data/s29_{...}_spec.json, data/s29_fig.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s22b_traj_fig as TF  # noqa: E402
import s23_fig as F  # noqa: E402
import s23_read as R  # noqa: E402
import s26_edge as E  # noqa: E402
import s26_read as P  # noqa: E402

DATA, T, K1 = R.DATA, TF.T, 4
SETT = {n: (x, y, l) for n, (x, y, l, *_) in F.SETT.items()}
med = lambda s: s["val"]["med_r"]
PARTS = {"scratch": ("from scratch, parent's $\\mu$, $\\sigma$", "grey", "s", lambda s: s["val"]["med_r"]),
         "ft": ("fine-tuned", "sky", "v", med),
         "body": ("its blocks at step $k$,\noutput layer of step 4", "vermillion", "^", lambda s: s["swap"]["head_k1_body_k"]),
         "head": ("its output layer at step $k$,\nblocks of step 4", "purple", "o", lambda s: s["swap"]["head_k_body_k1"]),
         "refit": ("new output layer fitted\non its blocks at step $k$", "green", "D", lambda s: s["refit_blocks"]["b7"]),
         "scr_refit": ("the same fit,\nfrom scratch", "green", "D", lambda s: s["refit_blocks"]["b7"], "dash")}
GROUP = (("embedding_frames", "embedding"), ("block0", "block 0"), ("block4", "block 4"), ("block7", "block 7"), ("head", "output layer"))


def plot(name, spec):
    p = os.path.join(DATA, f"s29_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s29_{name}", **F.PROC, "sharey": False, "legend_spare": True, "process_loc": "lower left", **spec}, open(p, "w"), indent=1)
    if "--claims" not in sys.argv:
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
        for a, (_, _, _, f, *_) in PARTS.items():
            net = tr[y if a.startswith("scr") else x]
            for k in sorted(net[43]):
                if k:
                    put(rec, cl, p, a, k, [f(s[k]) for s in net.values()], n)
    plot("parts", {"arms": band_arms({a: (*v[:3], *v[4:]) for a, v in PARTS.items()}), "records": rec, "ncols": 2, "xscale": "log",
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


EVENTS = (("385", "LP", "SPatS", "batch 385"), ("385_with25", "LP_fill", "SPatS_fill", "batch 385,\n25 extreme events added"), ("177", "LPh", "SPh", "batch 177"))
N = (0, 1, 2, 5, 10, 20, 47, 100, 200, 468, 1000, 2000, 4681)   # 47, 468, 4681: 0.1%, 1%, 10% of the events


def events():
    """each network leaves out its own n largest; `back` leaves out the same events for all, cos theta_t < -0.99"""
    c = np.load(E.NPZ)["c"].astype(float)
    hull = np.array(json.load(open(os.path.join(DATA, "s26_hull_rows.json"))))
    rd = P.runs() | {(r["arm"], r["seed"]): r["run_dir"] for r in json.load(open(os.path.join(DATA, "step23b_runs.json"))) if r["arm"] in ("LPh", "SPh") and r.get("rid")}
    rec, cl = [], {}
    for p, (n, x, y, _) in enumerate(EVENTS):
        got = {}
        for a, arm in (("ft", x), ("scr", y)):
            for (_, s), d in sorted((k, d) for k, d in rd.items() if k[0] == arm):
                z = np.load(os.path.join(P.OUT, P.name(d) + "_pool.npz"))
                new = np.ones(E.N_POOL, bool); new[E.draw(s)] = new[hull] = False
                e, back = z["lnr"][list(z["steps"]).index(T)].astype(float)[new] ** 2, c[new] < -0.99
                o = np.sort(e)[::-1]
                got.setdefault(a, []).append({**{f"share{k}": o[:k].sum() / o.sum() for k in N[1:]}, **{f"rest{k}": o[k:].mean() for k in N},
                                              "share_back": e[back].sum() / e.sum(), "rest_back": e[~back].mean(), "n_back": int(back.sum())})
        for a, v in got.items():
            for k in N[1:]:
                TF.add(rec, p, a, k, [q[f"share{k}"] for q in v]); TF.add(rec, p + 3, a, k, [q[f"rest{k}"] for q in v])
            cl.setdefault(n, {})[a] = {"seeds": len(v), **{k: {"mean": R.r3(R.gm([q[k] for q in v])), "lo": R.r3(min(q[k] for q in v)), "hi": R.r3(max(q[k] for q in v))} for k in ("share1", "share10", "share47", "share468", "share_back", "n_back", "rest0", "rest468")}}
        for k in (*(f"rest{k}" for k in N), "rest_back"):
            q = [[w[k] for w in got[a]] for a in ("ft", "scr")]
            cl[n].setdefault("ft/scr", {})[k] = {"ratio": R.r3(R.gm(q[0]) / R.gm(q[1])), "band": R.r3(R.band(*q))}
    ax = {"xlabel": "$n$, events with the largest $(\\ln r)^2$"}
    plot("events", {"arms": band_arms({"ft": ("fine-tuned, fitted head", "sky", "v"), "scr": ("from scratch, parent's $\\mu$, $\\sigma$", "green", "D")}), "records": rec, "ncols": 3, "xscale": "log",
                    "legend_spare": False, "legend_panel": 3, "legend": "lower left", "process_loc": "lower right",
                    "panels": [{**ax, "label": l, "ylabel": "share of $\\sum(\\ln r)^2$ in the $n$", "ylim": [0, 1.35], "loc": "upper left"} for *_, l in EVENTS]
                    + [{**ax, "label": l, "ylabel": "mean $(\\ln r)^2$ without the $n$", "yscale": "log", "ylim": [3e-12, 1e-5], "loc": "upper right"} for *_, l in EVENTS]})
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
    out = {"parts": parts(tr), "groups": groups(tr, heads()), "events": events()}
    json.dump(out, open(os.path.join(DATA, "s29_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
