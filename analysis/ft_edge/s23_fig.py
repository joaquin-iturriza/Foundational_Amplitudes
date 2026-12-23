"""ft_edge step 23's figures (step23_design.txt), from s23_read.py's reads:
  settings, settings_mse   every 34000-step setting: test at the lowest-loss checkpoint, validation at the last step, one row per setting
  lr                       seed 42, the selected checkpoint: val median and MSE(ln V/B) against lr for every setting from scratch at the parent's standardization
  edge                     along k/T, after the data (words-check 2026-12-23): fitted-head fine-tune over scratch at the parent's standardization, same batch and lr, at the
                           three settings that have both: val median, val and train MSE(ln V/B), the linear fit on the last block's output; bands 2 se of the log ratio
  weights                  after the data: each group's distance from the start and the linear fit on each block's output at k = T
  groups                   after the data: the distance from the start of the embedding, three blocks and the head along k/T
  traj                     along k/T: val median, val and train MSE(ln V/B), the blocks' distance from the start, the change per step, the momentum, the linear fit on
                           the last block's output
The test events' distributions, true against predicted, and errors per region: s8_dist.py s23.
    python3 analysis/ft_edge/s23_fig.py [--claims]   -> figs/ft_edge_s23_{settings,settings_mse,lr,traj,edge,weights,groups}.{png,pdf}, data/s23_{...}_spec.json, data/s23_fig.json
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s22b_fig as F  # noqa: E402
import s22b_traj_fig as TF  # noqa: E402
import s23_read as R  # noqa: E402
from s21_traj_fig import WTS, series  # noqa: E402

# batch and lr: data/s23_gate.json (H trial 1032, M trial 949)
LAB = {"S": TF.LAB["S"], "SP": TF.LAB["SP"], "H": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 177, lr $9.2\\times10^{-4}$", "purple", "X"),
       "M": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 2148, lr $4.4\\times10^{-3}$", "orange", "^"),
       "LPh": ("fine-tuned, fitted head,\nbatch 177, lr $9.2\\times10^{-4}$", "sky", "v")}
# from scratch at the parent's: by the val median at the last step
GROUPS = [F.GROUPS[0], (F.GROUPS[1][0], [("SPatS", F.hp(385, 1.8, -3)), ("SP", F.hp(290, 2.8, -3)), ("H", F.hp(177, 9.2, -4) + ", lowest loss at one seed"),
                                         ("SPc", F.hp(290, 1.1, -3)), ("M", F.hp(2148, 4.4, -3) + ", lowest median at one seed"), ("SP*", F.hp(710, 2.9, -2))]),
          (F.GROUPS[2][0], [("LP", F.hp(385, 1.8, -3)), ("LPh", F.hp(177, 9.2, -4)), ("LP*", F.hp(710, 2.9, -2))]), F.GROUPS[3]]
PROC = {"process": r"$e^{+}e^{-}\to t\bar t$, one loop"}


def plot(name, spec):
    p = os.path.join(HERE, "data", f"s23_{name}_spec.json")
    json.dump({"out": f"analysis/ft_edge/figs/ft_edge_s23_{name}", **PROC, **spec}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def lr():
    s, g = R.settings(), json.load(open(os.path.join(R.DATA, "s23_gate.json")))
    bins = ((128, 300), (300, 1000), (1000, 3163))
    arms = {f"b{i}": {"label": f"batch {min(q)} to {max(q)}", "color": c, "marker": m, "line": "", "ms": 5}
            for i, ((lo, hi), c, m) in enumerate(zip(bins, ("blue", "vermillion", "grey"), "osD")) for q in [[r["batch"] for r in s if lo <= r["batch"] < hi]]}
    ring = lambda l, c: {"label": l, "color": c, "marker": "o", "line": "", "open": True, "ms": 10}
    arms |= {"H": ring("batch 177, lr $9.2\\times10^{-4}$", "purple"), "M": ring("batch 2148, lr $4.4\\times10^{-3}$", "orange")}
    rec = [{"panel": i, "arm": f"b{n}", "x": r["lr"], "y": r[k]} for i, k in enumerate(("val_med", "val_mse")) for r in s for n, (lo, hi) in enumerate(bins) if lo <= r["batch"] < hi]
    assert len(rec) == 2 * len(s)
    rec += [{"panel": i, "arm": a, "x": r["lr"], "y": r[k]} for i, k in enumerate(("val_med", "val_mse")) for a in ("H", "M") for r in s if r["lr"] == g[a]["hp"]["training.lr"]]
    plot("lr", {"kind": "panels", "records": rec, "ncols": 3, "legend_spare": True, "sharey": False, "xscale": "log", "process_loc": "lower left", "arms": arms,
                "panels": [{"label": "", "ylabel": y, "yscale": "log", "xlabel": "learning rate"} for y in (r"$\mathrm{med}_{\rm val}|\ln r|$", r"MSE$_{\rm val}(\ln V/B)$")]})


def trajs():
    t = {}
    for n in ("step21_traj.json", "step23_traj.json"):
        t |= json.load(open(os.path.join(R.DATA, n)))
    out = {}
    for f in ("step21_runs.json", "step23_runs.json", "step23b_runs.json"):
        for r in json.load(open(os.path.join(R.DATA, f))):
            a = R.NAME.get(r["arm"], r["arm"])
            if r.get("rid") and a in LAB:
                out.setdefault(a, {})[r["seed"]] = {s["step"]: s for s in t[r["run_dir"]]["steps"]}
    assert {a: sorted(v) for a, v in out.items()} == {a: list(R.WANT.get(a, range(42, 48))) for a in LAB}, {a: sorted(v) for a, v in out.items()}
    return out


def traj():
    tr, rec, cl, qty = trajs(), [], {}, (*TF.OUT, *(w for w in WTS if w[0] != "dist_head"), ("fit_last", FIT, lambda s, k, kp: s["refit_blocks"]["b7"]))
    for p, (key, _, f) in enumerate(qty):
        for a in LAB:
            for x, v in series(tr[a], f, TF.T).items():
                if min(v) > 0:
                    TF.add(rec, p, a, x, v)
                    cl.setdefault(key, {}).setdefault(a, {})[f"{x:.3g}"] = R.r3(R.gm(v))
    arms = {}
    for a, (l, c, m) in LAB.items():
        arms |= {a: {"label": l, "color": c, "marker": m, "ms": 2.5, "line": "-"}, a + "b": {"label": None, "color": c, "band": True}}
    plot("traj", {"kind": "panels", "arms": arms, "records": rec, "sharey": False, "ncols": 4, "legend_spare": True, "xscale": "log", "process_loc": "lower left",
                  "panels": [{"label": "", "ylabel": y, "yscale": "log", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for _, y, _ in qty]})
    return cl


FIT = r"$\mathrm{med}_{\rm val}|\ln r|$, fit on block 7"
EDGE = (("val", r"$\mathrm{med}_{\rm val}|\ln r|$", lambda s: s["val"]["med_r"]), ("val_mse", r"MSE$_{\rm val}(\ln V/B)$", lambda s: s["val"]["mse"]),
        ("train_mse", r"MSE$_{\rm train}(\ln V/B)$", lambda s: s["train"]["mse"]), ("last_block", FIT, lambda s: s["refit_blocks"]["b7"]))
SETT = {"177": ("LPh", "H", "batch 177, lr $9.2\\times10^{-4}$", "purple", "X"), "385": ("LP", "SPatS", "batch 385, lr $1.8\\times10^{-3}$", "green", "D"),
        "710": ("LP*", "SP*", "batch 710, lr $2.9\\times10^{-2}$", "#8c510a", "<")}


def ratio(tr, x, y, k, f):
    a, b = ([f(s[k]) for s in tr[z].values()] for z in (x, y))
    return R.gm(a) / R.gm(b), R.band(a, b)


def edge():
    tr = {**TF.trajs(), **trajs()}
    rec, cl = [], {}
    for p, (key, _, f) in enumerate(EDGE):
        for n, (x, y, *_) in SETT.items():
            for k in sorted(tr[x][43]):
                if k:
                    q, b = ratio(tr, x, y, k, f)
                    rec += [{"panel": p, "arm": n, "x": k / TF.T, "y": q}, {"panel": p, "arm": n + "b", "x": k / TF.T, "lo": q / b, "hi": q * b}]
                    cl.setdefault(key, {}).setdefault(n, {})[f"{k / TF.T:.3g}"] = {"ratio": R.r3(q), "band": R.r3(b)}
    arms = {n: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-"} for n, (_, _, l, c, m) in SETT.items()}
    arms |= {n + "b": {"label": None, "color": v[3], "band": True} for n, v in SETT.items()}
    plot("edge", {"kind": "panels", "arms": arms, "records": rec, "sharey": False, "ncols": 3, "legend_spare": True, "xscale": "log", "process_loc": "upper left",
                  "panels": [{"label": "", "ylabel": "fine-tuned / scratch,\n" + y, "yscale": "log", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1], "hlines": [1], "ylim": yl}
                             for (_, y, _), yl in zip(EDGE, ([1e-4, 50], [1e-7, 1e4], [1e-7, 1e4], [.05, 100]))]})
    # at k = T: the lead per region and on the training median, the head's and the blocks' distance
    e = {r: lambda s, r=r: s["val"]["regions"][r] for r in ("top10_M2", "bottom50_M2", "singular10_ymin", "rest")}
    e |= {"train": lambda s: s["train"]["med_r"], "dist_head": lambda s: s["dist_rel"]["head"]}
    cl["T"] = {n: {r: dict(zip(("ratio", "band"), map(R.r3, ratio(tr, x, y, TF.T, f)))) for r, f in e.items()} for n, (x, y, *_) in SETT.items()}
    # each network's fall over the last interval of the checkpoints
    cl["last_fall"] = {a: R.r3(R.gm([s[23320]["val"]["med_r"] / s[TF.T]["val"]["med_r"] for s in tr[a].values()])) for a in tr}
    return cl


def weights():
    tr, rec, cl = trajs(), [], {}
    g = ["embedding_frames", *(f"block{i}" for i in range(8)), "head"]
    for a in LAB:
        def put(p, x, v, key):
            TF.add(rec, p, a, x, v)
            cl.setdefault(key[0], {}).setdefault(a, {})[key[1]] = R.r3(R.gm(v))
        end = [s[TF.T] for s in tr[a].values()]
        for x, k in enumerate(g):
            put(0, x, [s["dist_rel"][k] for s in end], ("dist_T", k))
        for x in range(8):
            put(1, x, [s["refit_blocks"][f"b{x}"] for s in end], ("fit_T", f"b{x}"))
    arms = {}
    for a, (l, c, m) in LAB.items():
        arms |= {a: {"label": l, "color": c, "marker": m, "ms": 3, "line": "-"}, a + "b": {"label": None, "color": c, "band": True}}
    plot("weights", {"kind": "panels", "arms": arms, "records": rec, "sharey": False, "ncols": 3, "legend_spare": True, "process_loc": "upper left", "panels": [
        {"label": "", "ylabel": r"$\Delta_g(T,0)$", "yscale": "log", "xlabel": "$g$: embedding (e), block, head (h)", "xticks": list(range(10)), "xticklabels": ["e", *map(str, range(8)), "h"],
         "yticks": [.2, .5, 1, 2, 5], "ylim": [.12, 7]},
        {"label": "", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$, fit on $g$", "yscale": "log", "xlabel": "block $g$", "xticks": list(range(8)), "xticklabels": list(map(str, range(8)))}]})
    return cl


def groups():
    """the fine-tune's head starts from the fitted output layer, its distance is from the parent's own: the fit is in it from the first step.
    After the data (cold read 2026-12-23: the blocks were one median along training): the distance from the start of single groups of weights along k/T"""
    tr, rec, cl = trajs(), [], {}
    g = (("embedding_frames", "embedding"), ("block0", "block 0"), ("block4", "block 4"), ("block7", "block 7"), ("head", "head"))
    for p, (k, _) in enumerate(g):
        for a in LAB:
            for q in sorted(tr[a][43]):
                if q:
                    v = [s[q]["dist_rel"][k] for s in tr[a].values()]
                    TF.add(rec, p, a, q / TF.T, v)
                    cl.setdefault(k, {}).setdefault(a, {})[f"{q / TF.T:.3g}"] = R.r3(R.gm(v))
    arms = {}
    for a, (l, c, m) in LAB.items():
        arms |= {a: {"label": l, "color": c, "marker": m, "ms": 2.5, "line": "-"}, a + "b": {"label": None, "color": c, "band": True}}
    plot("groups", {"kind": "panels", "arms": arms, "records": rec, "sharey": False, "ncols": 3, "legend_spare": True, "xscale": "log", "process_loc": "lower left", "panel_loc": "upper left",
                    "panels": [{"label": n, "ylabel": r"$\Delta_g(k,0)$", "yscale": "log", "ylim": [3e-8, 20], "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for _, n in g]})
    return cl


def main():
    d = R.seeds()
    F.draw(d, ("test", "val"), "settings", r"med $|\ln[(V/B)_{\rm pred}/(V/B)_{\rm true}]|$", [1e-6, 2e-3], GROUPS, "s23", 2.4)
    F.draw(d, ("test_mse", "val_mse"), "settings_mse", r"MSE$(\ln V/B)$", [1e-10, 1e-3], GROUPS, "s23", 2.4)
    lr()
    out = {"traj": traj(), "edge": edge(), "weights": weights(), "groups": groups()}
    json.dump(out, open(os.path.join(R.DATA, "s23_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
