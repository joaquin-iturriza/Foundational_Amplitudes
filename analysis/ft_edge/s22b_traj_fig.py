"""ft_edge step 22 Part B, step [18] (words-check 2026-12-22): the runs of s22b_read.seeds along training and in the weights,
and which events carry their squared error. Descriptive reads after the data: no outcome label comes from them.
  traj     along k/T (T = 34000): val median |ln r|, val MSE(ln V/B), train MSE(ln V/B); weights: the block and head distance from the
           start, the change per step, Muon's momentum norm (s21_traj_fig.WTS); one column per setting group (COLS),
           seed geometric mean, band the lowest and highest seed (data/step21_traj.json, step22_traj.json)
  tail     test events at theta_sel (data/reread_s21, reread_s22b), in bins of sqrt(s) (the edges are quantiles of the test events,
           EDGES): median |r| and mean r^2 per bin, seed geometric mean, band the lowest and highest seed
  numbers  final: X/Y at k = T of the val and train median and MSE and of val MSE over train MSE, band exp(2 se) as s22b_read;
           tail: per arm the seed mean share of sum r^2 in the 1% of events lowest in sqrt(s), and in the 50 of 5000 largest |r|
    python3 analysis/ft_edge/s22b_traj_fig.py [--claims]   -> figs/ft_edge_s22b_{traj,weights,tail}.{png,pdf}, data/s22b_traj_fig.json
"""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402
from s21_traj_fig import WTS, series  # noqa: E402
from s22b_read import SEEDS, band, gm, r3  # noqa: E402

T = 34000
NEW = {"SPs": "SP*", "LPs": "LP*", "SPc": "SPc"}
LAB = {"S": ("from scratch, target's own $\\mu$, $\\sigma$,\nbatch 385, lr $1.8\\times10^{-3}$", "blue", "o"),
       "SPatS": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 385, lr $1.8\\times10^{-3}$", "green", "D"),
       "LP": ("fine-tuned, fitted head,\nbatch 385, lr $1.8\\times10^{-3}$", "sky", "v"),
       "C": ("fine-tuned, its head,\nbatch 385, lr $1.8\\times10^{-3}$", "#4d4d4d", "P"),
       "SP": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 290, lr $2.8\\times10^{-3}$", "vermillion", "s"),
       "SPc": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 290, lr $1.1\\times10^{-3}$", "orange", "^"),
       "SP*": ("from scratch, parent's $\\mu$, $\\sigma$,\nbatch 710, lr $2.9\\times10^{-2}$", "purple", "X"),
       "LP*": ("fine-tuned, fitted head,\nbatch 710, lr $2.9\\times10^{-2}$", "#8c510a", "<")}
COLS = (("S", "SPatS", "LP", "C"), ("SP", "SPc", "SP*", "LP*"))
OUT = (("val", r"$\mathrm{med}_{\rm val}|\ln r|$", lambda s, k, kp: s["val"]["med_r"]),
       ("val_mse", r"MSE$_{\rm val}(\ln V/B)$", lambda s, k, kp: s["val"]["mse"]),
       ("train_mse", r"MSE$_{\rm train}(\ln V/B)$", lambda s, k, kp: s["train"]["mse"]))
QE = (0, .01, .02, .05, .1, .2, .4, .6, .8, 1)   # finer at the threshold, where the test errors rise; chosen after the data, and
# the notes' threshold shares are read from the first bins (laststep.QLOW: how a share's result moves with its size)
PAIRS = (("LP", "SPatS"), ("C", "SPatS"), ("LP*", "SP*"), ("LP*", "LP"), ("SP*", "SPatS"), ("SP*", "SP"), ("SPatS", "S"), ("SP*", "S"))


def trajs():
    """{arm: {seed: {step: row}}}"""
    out = {}
    t21, t22 = (json.load(open(os.path.join(HERE, "data", f"step{n}_traj.json"))) for n in (21, 22))
    for r in json.load(open(os.path.join(HERE, "data", "step21_runs.json"))):
        out.setdefault(r["arm"], {})[r["seed"]] = {s["step"]: s for s in t21[r["run_dir"]]["steps"]}
    for r in json.load(open(os.path.join(HERE, "data", "step22_runs.json"))):
        if r.get("rid") and r["arm"] in NEW:
            out.setdefault(NEW[r["arm"]], {})[r["seed"]] = {s["step"]: s for s in t22[r["run_dir"]]["steps"]}
    for a, v in out.items():
        assert sorted(v) == SEEDS.get(a, [42, 43, 44]) and all(max(s) == T for s in v.values()), a
    assert set(out) == set(LAB), sorted(out)
    return out


def arms_spec():
    arms = {}
    for a, (lab, c, m) in LAB.items():
        arms[a] = {"label": lab, "color": c, "marker": m, "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": c, "band": True}
    arms["LP"].update(zorder=5, ms=3.5)   # as laststep.py: over the other fine-tune, whose curve it meets at the last step
    arms["C"].update(lw=2.4, ms=5)
    return arms


def add(rec, p, a, x, v):
    rec += [{"panel": p, "arm": a, "x": x, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}]


def plot(name, panels, rec, xscale="log", h=1.7):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s22b_{name}", "arms": arms_spec(), "records": rec,
            "sharey": False, "ncols": 2, "legend_spare": True, "spare_h_mult": h, "xscale": xscale, "panels": panels,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s22b_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def share_y(panels, rec):
    """the two columns of a row on one y range: the settings are read against each other"""
    for i in range(0, len(panels), 2):
        v = [d[k] for d in rec if d["panel"] in (i, i + 1) for k in ("y", "lo", "hi") if k in d]
        for p in panels[i:i + 2]:
            p["ylim"] = [min(v) / 2, max(v) * 2]


def along(name, tr, qty):
    panels, rec, cl = [], [], {}
    for i, (key, ylab, f) in enumerate(qty):
        for j, col in enumerate(COLS):
            panels.append({"label": "", "ylabel": ylab, "yscale": "log", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]})
            for a in col:
                for x, v in series(tr[a], f, T).items():
                    if min(v) > 0:
                        add(rec, 2 * i + j, a, x, v)
                        cl.setdefault(key, {}).setdefault(a, {})[f"{x:.3g}"] = r3(gm(v))
    share_y(panels, rec)
    plot(name, panels, rec)
    return cl


def groups(tr):
    """each weight group's distance from the start at k = T, in the order the input passes them (words-check 2026-12-23:
    the blocks were shown as one median)"""
    g = ["embedding_frames", *(f"block{i}" for i in range(8)), "head"]
    panels, rec, cl = [], [], {}
    for j, col in enumerate(COLS):
        panels.append({"label": "", "ylabel": r"$\Delta_g(T,0)$", "yscale": "log", "xlabel": "$g$: embedding (e), block, head (h)",
                       "xticks": list(range(len(g))), "xticklabels": ["e", *map(str, range(1, 9)), "h"]})
        for a in col:
            for x, k in enumerate(g):
                v = [s[T]["dist_rel"][k] for s in tr[a].values()]
                add(rec, j, a, x, v)
                cl.setdefault(a, {})[k] = r3(gm(v))
    share_y(panels, rec)
    plot("groups", panels, rec, "linear")
    return cl


def events():
    """{arm: [(sqrts, |r|) per seed]}: the same test events in every run"""
    out, q0 = {}, None
    for s in ("s21", "s22b"):
        for k, v in sorted(RO.load(s)[1].items()):
            a = re.sub(r"_t\d+$", "", k.split("|")[3])
            q0 = v["row"] if q0 is None else q0
            assert np.array_equal(v["row"], q0), k
            out.setdefault(NEW.get(a, a), []).append((v["sqrts"].astype(float), np.abs(v["r"].astype(float))))
    assert {a: len(v) for a, v in out.items()} == {a: len(SEEDS.get(a, [42, 43, 44])) for a in LAB}
    return out


def tail(ev):
    q = ev["S"][0][0]
    ed = np.quantile(q, QE)
    b = np.clip(np.digitize(q, ed) - 1, 0, len(ed) - 2)
    x = [float(np.median(q[b == i])) for i in range(len(ed) - 1)]
    panels, rec, cl = [], [], {"edges_GeV": [r3(e) for e in ed]}
    for i, (key, ylab, f) in enumerate((("med", r"$\mathrm{med}_{\rm test}|\ln r|$", np.median), ("mse", r"MSE$_{\rm test}(\ln V/B)$", lambda r: np.mean(r ** 2)))):
        for j, col in enumerate(COLS):
            panels.append({"label": "", "ylabel": ylab, "yscale": "log", "xlabel": r"$\sqrt{s}$ [GeV]",
                           "xticks": [400, 600, 900], "xticklabels": ["400", "600", "900"]})
            for a in col:
                per = np.array([[f(r[b == n]) for n in range(len(x))] for _, r in ev[a]])
                for n, xx in enumerate(x):
                    add(rec, 2 * i + j, a, xx, per[:, n].tolist())
                cl.setdefault(key, {})[a] = [r3(gm(per[:, n])) for n in range(len(x))]
    share_y(panels, rec)
    plot("tail", panels, rec)
    for a, vs in ev.items():
        top = [np.sort(r ** 2)[::-1][:50].sum() / (r ** 2).sum() for _, r in vs]
        thr = [(r[b == 0] ** 2).sum() / (r ** 2).sum() for _, r in vs]
        cl.setdefault("share_top50", {})[a] = {"mean": r3(np.mean(top)), "min": r3(min(top)), "max": r3(max(top))}
        cl.setdefault("share_threshold", {})[a] = {"mean": r3(np.mean(thr)), "min": r3(min(thr)), "max": r3(max(thr))}
    return cl


def final(tr):
    g = {"val_med": lambda s: s["val"]["med_r"], "train_med": lambda s: s["train"]["med_r"], "val_mse": lambda s: s["val"]["mse"],
         "train_mse": lambda s: s["train"]["mse"], "val_over_train_mse": lambda s: s["val"]["mse"] / s["train"]["mse"]}
    v = {a: {k: [f(s[T]) for s in tr[a].values()] for k, f in g.items()} for a in tr}
    out = {"gm": {a: {k: r3(gm(x)) for k, x in d.items()} for a, d in v.items()}}
    for x, y in PAIRS:
        out[f"{x}/{y}"] = {k: {"ratio": r3(gm(v[x][k]) / gm(v[y][k])), "band": r3(band(v[x][k], v[y][k]))} for k in g}
    return out


def main():
    tr = trajs()
    peak = lambda d, k0=0.1: {a: max(v for k, v in x.items() if float(k) >= k0) for a, x in d.items()}
    out = {"traj": along("traj", tr, OUT), "weights": along("weights", tr, WTS), "groups": groups(tr), "tail": tail(events()), "final": final(tr)}
    out["peak_after_warmup"] = {"val": peak(out["traj"]["val"]), "dist_blocks": peak(out["weights"]["dist_blocks"])}
    out["peak_step"] = peak(out["weights"]["step"], 0)
    json.dump(out, open(os.path.join(HERE, "data", "s22b_traj_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        print(json.dumps(out))


if __name__ == "__main__":
    main()
