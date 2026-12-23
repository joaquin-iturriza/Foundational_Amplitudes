"""ft_edge step 32's figures (step32_design.txt, "Figures"), from s32_read.load's runs and s32_read.py gate's file. All on one-loop b b~ -> Z Z, D_train 3162, 8500 steps.
  search   every trial of the lr search from scratch against its lr: the validation loss it is ranked by, and the last step's val median (the 16 added trials and the old pick)
  ends     the last step's val median and MSE of ln r, and the test median at the lowest validation loss, against the lr of each setting; S, SP, LP, and LPh at the pick
  traj     the val median along k/T, one panel a setting
  distance every block's distance from its start along k/T: LP/SP at the pick and at t t~'s settings, LPh/LP at the pick
  start    the last step's val median against the error of a linear fit on the last block at step 0: SP (random start), LP, LPh at the pick
    python3 analysis/ft_edge/s32_fig.py [search|ends|traj|distance|start]...   -> figs/ft_edge_s32_<name>.{png,pdf}, data/s32_<name>_spec.json
"""
import json, math, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s31_fig as F  # noqa: E402
import s32_read as Q  # noqa: E402
from s31_submit import TT, pick  # noqa: E402

T, gm, add = F.T, F.gm, F.add
BBZZ = r"$b\bar b\to ZZ$, one loop"
ARM = {**F.ARM, "LPh": ("fine-tuned, parent without\ntree-level $ZZ$", "vermillion", "s")}
MED, MSE = r"$\mathrm{med}_{\rm val}|\ln r|$", r"$\mathrm{MSE}_{\rm val}(\ln r)$"
LR = "training.lr"


def plot(name, **spec):
    p = os.path.join(Q.DATA, f"s32_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s32_{name}", "process": BBZZ, "sharey": False, "legend_spare": True, "spare_h_mult": 0.6, "xscale": "log", "ncols": 2, **spec}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def looks(names, line):
    out = {a: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": line} for a, (l, c, m) in names.items()}
    return out if not line else out | {a + "b": {"label": None, "color": c, "band": True} for a, (_, c, _) in names.items()}


def settings(tr):
    """[(key, lr, batch, {arm: its key in tr})], by lr: the pick, t t~'s settings and every candidate whose runs are in (from the runs, as s32_read.read does)"""
    hp = pick()[0]
    out = [("pick", hp, {"S": "S", "SP": "SP", "LP": "LP", "LPh": "LPh"}), ("ttset", TT, {a: f"{a}_ttset" for a in ("S", "SP", "LP")})]
    hps = {t["hp_idx"]: t["hp"] for t in json.load(open(Q.STATE))["trials"].values()}
    for h in sorted({int(a.split("_hp")[1]) for a in tr if "_hp" in a}):
        out.append((f"hp{h}", hps[h], {"S": f"S_hp{h}", "LP": f"LP_hp{h}"}))
    return sorted([(k, h[LR], h["training.batchsize"], a) for k, h, a in out], key=lambda x: x[1])


def search(tr):
    trials, g, rec = list(json.load(open(Q.STATE))["trials"].values()), json.load(open(Q.GATE)), []
    top = 3 * max(t["val_loss"] for t in trials if t["status"] == "observed")
    for t in trials:
        if t["status"] == "observed":
            rec.append({"panel": 0, "arm": "old" if t["idx"] < 8 else "new", "x": t["hp"][LR], "y": t["val_loss"]})
        elif t["status"] == "failed" and Q.is_div(t):
            rec.append({"panel": 0, "arm": "div", "x": t["hp"][LR], "y": top})   # at the top edge: it has no loss
        if t["status"] != "observed":
            print("NOT DRAWN AS A LOSS, for the caption:", t["idx"], "lr %.3g" % t["hp"][LR], t["status"], t.get("cause"))
    for s in g["sides"].values():
        rec += [{"panel": 1, "arm": "new", "x": t["hp"][LR], "y": t["med"]} for t in s["trials"]]
    hp, h = pick()
    m = [s["med_r"] for s in json.load(open(os.path.join(HERE, "data", "s31_gate.json")))["steps"] if s["step"] == T]
    rec.append({"panel": 1, "arm": "old", "x": hp[LR], "y": m[0]})
    plot("search", arms={"old": {"label": "from scratch, first search", "color": "blue", "marker": "o", "ms": 3.5, "line": ""}, "new": {"label": "from scratch, added rates", "color": "orange", "marker": "s", "ms": 3.5, "line": ""},
                         **({"div": {"label": "training diverged", "color": "vermillion", "marker": "x", "ms": 5, "line": ""}} if any(r["arm"] == "div" for r in rec) else {})},
         records=rec, process_loc="upper right", panels=[{"yscale": "log", "label": "", "xlabel": r"learning rate $\eta$", "ylabel": y, **k} for y, k in (("validation loss", {}), (MED + ", step $8500$", {"hlines": [Q.PASS]}))])


def ends(tr):
    rec = []
    for p, m in enumerate(("val_med", "val_mse", "test_med")):
        for _, lr, _, arms in settings(tr):
            for a, k in arms.items():
                v = Q.R.E(Q.tr4(tr), k, Q.MEAS[m])
                if v is not None:
                    rec.append({"panel": p, "arm": a, "x": lr * 1.05 ** (list(ARM).index(a) - 1.5), "y": gm(v), "yerr": [gm(v) - float(v.min()), float(v.max()) - gm(v)]})
    plot("ends", arms=looks(ARM, ""), records=rec, process_loc="upper right", panels=[{"yscale": "log", "label": "", "xlabel": r"learning rate $\eta$", "ylabel": y} for y in (
        MED + ", step $8500$", MSE + ", step $8500$", r"$\mathrm{med}_{\rm test}|\ln r|$, lowest loss")])


def steps(net):
    """{step: the four seeds' reads there}; the settings do not share all their steps"""
    out = {}
    for s, st in net.items():
        for x in st:
            if s in Q.FOUR and x["step"] and "val" in x:
                out.setdefault(x["step"], []).append(x)
    return {k: v for k, v in sorted(out.items()) if len(v) >= 3}


def traj(tr):
    rec, pan = [], []
    for _, lr, b, arms in settings(tr):
        for a, k in arms.items():
            for s, v in steps(tr.get(k, {})).items():
                add(rec, len(pan), a, s / T, [x["val"]["med_r"] for x in v])
        e = math.floor(math.log10(lr))
        pan.append({"yscale": "log", "label": rf"$\eta={lr / 10 ** e:.1f}\times10^{{{e}}}$, batch ${b}$", "loc": "lower left", "xlabel": F.KX["xlabel"], "ylabel": MED, "vlines": [0.1], "ylim": [1e-5, 30]})
    plot("traj", arms=looks(ARM, "-"), records=rec, process_loc="upper right", panels=pan)


PAIR = {"pick": ("fine-tuned over from scratch,\n$\\eta=7.1\\times10^{-4}$", "blue", "o"), "ttset": ("fine-tuned over from scratch,\n$\\eta=1.8\\times10^{-3}$", "orange", "D"),
        "lph": ("fine-tuned, parent without over\nwith tree-level $ZZ$", "vermillion", "s")}


def distance(tr):
    r, rec = Q.along(tr)["ratios"], []
    for c, k in (("pick", "LP/SP"), ("ttset", "LP_ttset/SP_ttset"), ("lph", "LPh/LP")):
        for p in range(8):
            for s, v in r.get(k, {}).get(f"block{p}", {}).items():
                add(rec, p, c, s / T, [v["q"] / v["b"], v["q"] * v["b"]])
    plot("distance", arms=looks(PAIR, "-"), records=rec, process_loc="lower right", ncols=3, panels=[
        {**F.KX, "label": f"block {p}", "loc": "upper left", "vlines": [0.1], "hlines": [1.0], "ylim": [0.1, 5], "yticks": [0.2, 0.5, 1, 2], "yticklabels": ["0.2", "0.5", "1", "2"], "ylabel": r"ratio of $\|\theta_k-\theta_0\|/\|\theta_0\|$"} for p in range(8)])


def start(tr):
    rec, t4 = [], Q.tr4(tr)
    for a in ("SP", "LP", "LPh"):
        y = Q.R.E(t4, a)
        if y is not None:
            rec.append({"panel": 0, "arm": a, "x": gm(Q.at0(tr, a)), "y": gm(y), "yerr": [gm(y) - float(y.min()), float(y.max()) - gm(y)]})
    plot("start", arms=looks({a: ARM[a] for a in ("SP", "LP", "LPh")}, ""), records=rec, ncols=1, process_loc="lower right", panels=[
        {"yscale": "log", "label": "", "xlabel": MED + ", new output layer, $k=0$", "xticks": [1e-3, 2e-3, 5e-3, 1e-2], "xticklabels": ["$10^{-3}$", r"$2\times10^{-3}$", r"$5\times10^{-3}$", "$10^{-2}$"], "ylabel": MED + ", step $8500$"}])


if __name__ == "__main__":
    tr, _ = Q.load()
    fs = {f.__name__: f for f in (search, ends, traj, distance, start)}
    for n in sys.argv[1:] or fs:
        fs[n](tr)
