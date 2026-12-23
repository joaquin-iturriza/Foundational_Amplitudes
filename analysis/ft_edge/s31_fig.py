"""ft_edge step 31's figures (step31_design.txt, "Figures"), from s31_read.load's runs.
  sizes    one-loop t t~: the last step's val median and MSE of ln r, and the test median at the lowest validation loss, against D_train; S, SP, LP
  regions  the last step's val median in readout.REG's four regions: one-loop t t~ at three sizes, one-loop b b~ -> Z Z
  traj     one-loop t t~ at D_train = 1000 and 10^4 along k/T: the val median, and that of a new linear fit on the last block's output
  distance every block's distance from its start along k/T, the fine-tune's over that from scratch at the same standardization (LP/SP): one-loop t t~ at two sizes, one-loop b b~ -> Z Z
  similar  along k/T, the three arms: the similarity (CKA, mean over blocks) of the representations to those at the start, and the blocks' change per step between two reads
  kin      the mean of V/B in bins of sqrt(s) and of cos(theta) of the third particle, the prediction's deviation from the truth; test events, lowest validation loss
  blocks   the distance of the embedding and of all eight blocks from the start, after the warmup and at the last step: both sizes, and one-loop b b~ -> Z Z
           (the output layer is left out: the rebuilt step 0 of a fine-tune has another output layer than the run's, step31_design.txt)
  second   one-loop b b~ -> Z Z, five arms: the last step's val median and MSE of ln r, and the test median at the lowest validation loss
  btraj    the same runs along k/T: the val median, that of a new linear fit on the last block's output, the distance of three groups from the start
  width    from scratch at a width sigma over from scratch at the target's own, against sigma / sigma_own and against 1e-5 sigma over scratch's error; all processes
  angle    part D: |ln r| against 1 - |cos theta_t|, the parent on tree-level e+e- -> t t~ and its fine-tune on V/B
    python3 analysis/ft_edge/s31_fig.py [sizes|regions|traj|distance|similar|kin|blocks|second|btraj|width|angle]...   -> figs/ft_edge_s31_<name>.{png,pdf}, data/s31_<name>_spec.json
"""
import json, math, os, subprocess, sys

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


def ends(tr, name, cells, panel, **spec):
    """cells: [(arm, x, its key in tr)]; the last step's val median and MSE, and the test median at the lowest validation loss"""
    rec = []
    for p, get in enumerate((lambda s: s["val"]["med_r"], lambda s: s["val"]["mse"], lambda s: s["test_med"])):
        for a, x, k in cells:
            v = R.E(tr, k, get)
            if v is not None:
                rec.append({"panel": p, "arm": a, "x": x, "y": gm(v), "yerr": [gm(v) - float(v.min()), float(v.max()) - gm(v)]})
    plot(name, records=rec, panels=[{"yscale": "log", "label": "", **panel, "ylabel": y} for y in (
        r"$\mathrm{med}_{\rm val}|\ln r|$, step $8500$", r"$\mathrm{MSE}_{\rm val}(\ln r)$, step $8500$", r"$\mathrm{med}_{\rm test}|\ln r|$, lowest loss")], **spec)


REG = {"top10_M2": r"$10\%$ largest $V/B$", "bottom50_M2": r"$50\%$ smallest $V/B$", "singular10_ymin": r"$10\%$ smallest $y_{\min}$", "rest": "other events"}


def regions(tr):
    rec, cells = [], [(" d3", "$10^3$"), (" d3p5", "$3162$"), (" d4", "$10^4$"), ("", "$ZZ$")]
    for p, g in enumerate(REG):
        for i, (t, _) in enumerate(cells):
            for a in ARM:
                v = R.E(tr, a + t, lambda s: s["val"]["regions"][g])
                rec.append({"panel": p, "arm": a, "x": i + 0.12 * (list(ARM).index(a) - 1), "y": gm(v), "yerr": [gm(v) - float(v.min()), float(v.max()) - gm(v)]})
    plot("regions", arms={a: {**d, "line": ""} for a, d in arms(False).items() if a in ARM}, records=rec, xscale="linear", process="one loop", process_loc="lower right", panels=[
        {"label": l, "loc": "upper left", "yscale": "log", "ylim": [3e-6, 3e-3], "xlabel": r"$t\bar t$ by $D_{\rm train}$, then $ZZ$", "xticks": list(range(4)), "xticklabels": [n for _, n in cells],
         "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$"} for l in REG.values()])


def sizes(tr):
    ends(tr, "sizes", [(a, n, f"{a} {d}") for a in ARM for d, n in SIZE.items()], {"xlabel": r"training events $D_{\rm train}$"}, arms=arms(True), process_loc="upper right")


def along(tr, name, what):
    """what: [(panel dict, D tag, value of a step)]"""
    rec = []
    for p, (_, d, f) in enumerate(what):
        for a in ARM:
            net = tr[f"{a} {d}"]
            for i, s0 in enumerate(net[43]):
                if s0["step"]:
                    add(rec, p, a, s0["step"] / T, [f(st[i]) for st in net.values()])
    plot(name, arms=arms(), records=rec, process_loc="upper right", panels=[{**KX, "vlines": [0.1], **q} for q, *_ in what])


def traj(tr):
    along(tr, "traj", [({"label": rf"$D_{{\rm train}}={l}$", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$" + z, "ylim": yl, "loc": "lower left"}, d, f)
                       for z, yl, f in (("", [1e-6, 30], lambda s: s["val"]["med_r"]), (", refitted output layer", [1e-5, 1e-2], lambda s: s["refit_blocks"]["b7"]))
                       for d, l in (("d3", "10^3"), ("d4", "10^4"))])


CASE = {"d3": (r"$e^+e^-\to t\bar t$, $10^3$ events", "blue", "o"), "d4": (r"$e^+e^-\to t\bar t$, $10^4$ events", "sky", "v"), "zz": (r"$b\bar b\to ZZ$, $3162$ events", "vermillion", "s")}


def distance(tr):
    al, rec = R.along(tr), []
    for p in range(8):
        for c in CASE:
            for k, v in al[c][f"block{p}"]["LP/SP"].items():
                add(rec, p, c, k / T, [v["q"] / v["b"], v["q"] * v["b"]])
    plot("distance", arms={c: {"label": l, "color": h, "marker": m, "ms": 3.5, "line": "-"} for c, (l, h, m) in CASE.items()} | {c + "b": {"label": None, "color": h, "band": True} for c, (_, h, _) in CASE.items()},
         records=rec, ncols=3, process="one loop", process_loc="lower right", panels=[{**KX, "label": f"block {p}", "loc": "upper left", "vlines": [0.1], "hlines": [1.0], "ylim": [0.1, 5], "yticks": [0.2, 0.5, 1, 2], "yticklabels": ["0.2", "0.5", "1", "2"], "ylabel": r"$d_{\rm ft}/d_{\rm scratch}$"} for p in range(8)])


def similar(tr):
    rec, pan = [], []
    for t, l in ((" d3", r"$e^+e^-\to t\bar t$, $10^3$ events"), (" d4", r"$e^+e^-\to t\bar t$, $10^4$ events"), ("", r"$b\bar b\to ZZ$, $3162$ events")):
        for a in ARM:
            net, p = tr[a + t], len(pan)
            for i, s0 in enumerate(net[43]):
                k = s0["step"]
                if k:
                    v = [R.CKA(st[i]) for st in net.values()]
                    rec += [{"panel": p, "arm": a, "x": k / T, "y": float(np.mean(v))}, {"panel": p, "arm": a + "b", "x": k / T, "lo": min(v), "hi": max(v)}]
                if k > 1:   # the first step's change is 0: the warmup starts at a learning rate of 0
                    add(rec, p + 1, a, k / T, [R.UPD(st[i]) / (k - net[43][i - 1]["step"]) for st in net.values()])
        pan += [{**KX, "yscale": "linear", "label": l, "loc": "lower left", "ylim": [0.3, 1.05], "vlines": [0.1], "ylabel": r"$\frac{1}{8}\sum_b\,\mathrm{CKA}(h_b^{(k)},h_b^{(0)})$"},
                {**KX, "label": l, "loc": "upper left", "ylim": [3e-7, 1e-3], "vlines": [0.1], "ylabel": r"$\|\theta_k-\theta_{k'}\|/[(k-k')\,\|\theta_{k'}\|]$"}]
    plot("similar", arms=arms(), records=rec, process="", spare_h_mult=0.5, panels=pan)


def kin(tr, draw=True):
    import readout as RO
    from laststep import QC
    from s22b_traj_fig import QE
    rec, pan, runs, per = [], [], RO.load("s31")[1], {}
    for tag, l in (("ee_ttbar_nlo|1000|{}_d3", CASE["d3"][0]), ("ee_ttbar_nlo|10000|{}_d4", CASE["d4"][0]), ("bbx_zz_nlo|3162|{}", CASE["zz"][0])):
        ts = (200, 1000, 5000) if "bbx" in tag else (400, 600, 900)
        for j in range(2):
            for a in ARM:
                vs, ref = [], None
                for k, v in runs.items():
                    if k.split("|", 1)[1].rsplit("_t", 1)[0] != tag.format(a):
                        continue
                    m, lnt = v["mom_ids"].astype(float), v["lnt"].astype(float)
                    assert (m[:, 3] > 0).all() and (ref is None or np.array_equal(ref, lnt)), k   # the first particle runs along +z; the seeds share their test events
                    ref = lnt
                    x = v["sqrts"].astype(float) if j == 0 else m[:, 11] / np.linalg.norm(m[:, 9:12], axis=1)
                    ed = np.quantile(x, QE) if j == 0 else QC
                    b = np.clip(np.digitize(x, ed) - 1, 0, len(ed) - 2)
                    vs.append([abs(np.exp(lnt[b == n] + v["r"][b == n].astype(float)).mean() / np.exp(lnt[b == n]).mean() - 1) for n in range(len(ed) - 1)])
                    xs = [float(np.median(np.log10(x[b == n]) if j == 0 else x[b == n])) for n in range(len(ed) - 1)]   # drawn at log10(sqrt(s)): plot.py's panels share one x scale
                assert len(vs) == 4, (tag, a, len(vs))
                per[len(pan), a] = np.array(vs)
                for n, xx in enumerate(xs):
                    add(rec, len(pan), a, xx, [v[n] for v in vs])
            pan.append({"label": l, "loc": "upper left", "yscale": "log", "xlabel": (r"$\sqrt{s}$ [GeV]", r"$\cos\theta$")[j],
                        "ylabel": r"$|\langle V/B\rangle_{\rm pred}/\langle V/B\rangle_{\rm true}-1|$", **({"xticks": [math.log10(t) for t in ts], "xticklabels": [str(t) for t in ts]} if j == 0 else {})})
    if not draw:
        out = {pan[p]["label"].split("$, $")[-1].split(" ")[0].strip("$") + ("_ZZ" if p > 3 else "") + ("_sqrts" if p % 2 == 0 else "_cos"): {a: {"min": float("%.3g" % min(y)), "max": float("%.3g" % max(y)), "gm": float("%.3g" % gm(y))}
                for a in ARM if (y := [r["y"] for r in rec if r["panel"] == p and r["arm"] == a])} for p in range(len(pan))}
        for p, k in enumerate(list(out)):   # the fine-tune over scratch at the target's own standardization: each seed's geometric mean over the bins, and bin by bin (geometric means over seeds; the ratios outside their band)
            x, y = per[p, "LP"], per[p, "S"]
            q, b = R.ratio(*(np.exp(np.log(v).mean(1)) for v in (x, y)))
            each = [R.ratio(x[:, n], y[:, n]) for n in range(x.shape[1])]
            out[k]["LP/S"] = {"q": float("%.3g" % q), "b": float("%.3g" % b), "bins_above": sum(e > 1 for e, _ in each), "bins_resolved": sum(e > w or e < 1 / w for e, w in each), "bins": len(each)}
        return out
    plot("kin", arms=arms(), records=rec, process="", spare_h_mult=0.5, xscale="linear", panels=pan)


B = {"S": ARM["S"], "SP": ARM["SP"], "SPw": ("from scratch, own $\\mu$, $37.5\\,\\sigma$", "orange", "s"), "LP": ARM["LP"], "LPs": ("fine-tuned, output row at lr$/9.6$", "purple", "^")}
BBZZ = r"$b\bar b\to ZZ$, one loop"


def b_arms(line):
    return {a: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": line} for a, (l, c, m) in B.items()}


def second(tr):
    ends(tr, "second", [(a, i + 1, a) for i, a in enumerate(("S", "SP", "SPw", "LP", "LPs"))], {"xlabel": " ", "xticks": []}, arms=b_arms(""), xscale="linear", process=BBZZ, process_loc="upper left")


def blocks(tr):
    rec, pan, names = [], [], ["embedding_frames"] + [f"block{i}" for i in range(8)]
    for t, l in ((" d3", r"$e^+e^-\to t\bar t$, $10^3$ events"), (" d4", r"$e^+e^-\to t\bar t$, $10^4$ events"), ("", r"$b\bar b\to ZZ$, $3162$ events")):
        for k in (885, T):
            if "S" + t not in tr:
                continue
            for a in B:
                for i, g in enumerate(names):
                    v = [s["dist_rel"][g] for st in tr.get(a + t, {}).values() for s in st if s["step"] == k and "val" in s]
                    if v:
                        add(rec, len(pan), a, i, v)
            pan.append({"label": f"{l}, $k={k}$", "loc": "upper left", "xlabel": "embedding, then blocks", "xticks": list(range(9)), "xticklabels": ["emb."] + [str(i) for i in range(8)],
                        "yscale": "log", "ylim": [1e-2, 3], "ylabel": r"$\|\theta_k-\theta_0\|/\|\theta_0\|$"})
    plot("blocks", arms=b_arms("-") | {a + "b": {"label": None, "color": c, "band": True} for a, (_, c, _) in B.items()}, records=rec, xscale="linear", process="one loop", process_loc="lower right", panels=pan)


def btraj(tr):
    rec, dist = [], lambda g: lambda s: s["dist_rel"][g]
    what = [(r"$\mathrm{med}_{\rm val}|\ln r|$", lambda s: s["val"]["med_r"]), (r"$\mathrm{med}_{\rm val}|\ln r|$, refitted output layer", lambda s: s["refit_blocks"]["b7"]),
            *((r"$\|\theta_k-\theta_0\|/\|\theta_0\|$, " + n, dist(g)) for g, n in (("embedding_frames", "embedding"), ("block0", "block 0"), ("block7", "block 7")))]
    for p, (_, f) in enumerate(what):
        for a in B:
            for i, s0 in enumerate(tr[a][43]):
                if s0["step"]:
                    add(rec, p, a, s0["step"] / T, [f(st[i]) for st in tr[a].values()])
    plot("btraj", arms=b_arms("-") | {a + "b": {"label": None, "color": c, "band": True} for a, (_, c, _) in B.items()}, records=rec, process=BBZZ, process_loc="lower left",
         panels=[{**KX, "label": "", "ylabel": y, "vlines": [0.1]} for y, _ in what])


WIDTH = {"tt_w": (r"$e^+e^-\to t\bar t$, one loop, four $\sigma$", "blue", "o"), "tt_D": (r"the same, three $D_{\rm train}$", "sky", "v"),
         "zz1": (r"$b\bar b\to ZZ$, one loop", "vermillion", "s"), "zz0": (r"$b\bar b\to ZZ$, tree level", "orange", "D"), "uu": (r"$u\bar u\to d\bar dg$, one loop, two $D_{\rm train}$", "green", "^")}


def widths(tr):
    """[(arm, sigma, sigma_own, errors at sigma, errors at the own width)], validation medians at step 8500; u u~ -> d d~ g test medians (loop_transfer_uudd)"""
    out = [("tt_D", R.S_PAR, .146, R.E(tr, f"SP {d}"), R.E(tr, f"S {d}")) for d in SIZE]
    out += [("zz1", w, .570, R.E(tr, a), R.E(tr, "S")) for a, w in (("SP", R.S_PAR), ("SPw", R.S_WIDE)) if R.E(tr, a) is not None]
    for n, target, own, arms_ in (("14r", "ee_ttbar_nlo", .146, {"sd0p3611": .361, "sd0p8938": .894, "sd2p212": 2.21, "sd5p474": R.S_PAR}), ("6", "bbx_zz", 2.30, {"SP": 5.48})):
        t, v = json.load(open(f"{R.DATA}/step{n}_traj.json")), {}
        for r in json.load(open(f"{R.DATA}/step{n}_runs.json")):
            if r["target"] == target and r["arm"] in ("S", *arms_):
                v.setdefault(r["arm"], []).append(t[r["run_dir"]]["steps"][-1]["val"]["med_r"])
        out += [("tt_w" if n == "14r" else "zz0", w, own, np.array(v[a]), np.array(v["S"])) for a, w in arms_.items()]
    u = json.load(open(os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "edge_read.json")))["runs"]
    for d in ("d4", "d6"):
        e = lambda a: np.array([u[f"{d}_{a}_s{s}"]["all"] for s in (42, 43, 44)])
        out.append(("uu", 1.20, 1.154, e("SP"), e("S")))
    return out


def width(tr, draw=True):
    rec, tab = [], []
    for a, w, own, x, y in widths(tr):
        q, b = R.ratio(x, y)
        at375 = {"zz1": 1.06 ** -2, "tt_w": 1 / 1.06}.get(a, 1) if w / own > 30 else 1
        dodge = 1.06 ** sum(t["arm"] == a and t["sigma"] == w for t in tab) * at375   # points at one sigma / sigma_own side by side
        tab.append({"arm": a, "sigma": w, "rho": w / own, "floor_over_E": 1e-5 * w / gm(y), "q": q, "b": b})
        rec += [{"panel": p, "arm": a, "x": tab[-1][k] * (dodge if p == 0 else 1), "y": q, "yerr": [q - q / b, q * b - q]} for p, k in enumerate(("rho", "floor_over_E"))]
    xs = np.geomspace(1e-5, 30, 60)
    for a, k in (("k1", 1), ("k2", 2)):
        rec += [{"panel": 1, "arm": a, "x": float(x), "y": float(max(1, k * x))} for x in xs]
    if not draw:
        return {"width": tab}
    y = {"yscale": "log", "label": "", "hlines": [1.0], "ylabel": r"$\mathrm{med}|\ln r|(\sigma)\,/\,\mathrm{med}|\ln r|(\sigma_{\rm own})$"}
    plot("width", arms={a: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": ""} for a, (l, c, m) in WIDTH.items()}
         | {"k1": {"label": r"$\max(1,\,x)$ and $\max(1,\,2x)$", "color": "grey", "marker": "", "line": "--"}, "k2": {"label": None, "color": "grey", "marker": "", "line": "--"}},
         records=rec, process="", panels=[{**y, "xlabel": r"$\sigma\,/\,\sigma_{\rm own}$"}, {**y, "xlabel": r"$10^{-5}\,\sigma\,/\,\mathrm{med}|\ln r|(\sigma_{\rm own})$"}])


def angle(tr):
    import s26_edge as Ed, s26_read as S
    import s31_angle as A
    from s26_fig import BINS
    z = np.load(A.NPZ); w = (z["q"] > A.QS[0]) & (z["q"] < A.QS[1]); rec = []
    c0 = np.load(Ed.NPZ)["c"].astype(float); sets = [("par", z["c"][w], np.abs(z["lnr"][w]) + 1e-12)]
    for (a, s), rd in S.runs().items():
        f = os.path.join(S.OUT, S.name(rd) + "_pool.npz")
        if a in ("LP", "SPatS") and os.path.exists(f):
            y = np.load(f); new = np.ones(Ed.N_POOL, bool); new[Ed.draw(s)] = False
            sets.append(("ft" if a == "LP" else "sc", c0[new], np.abs(y["lnr"][list(y["steps"]).index(S.T)].astype(float)[new]) + 1e-12))
    for p, side in enumerate((-1, 1)):
        for a in ("par", "ft", "sc"):
            for lo, hi in zip(BINS, BINS[1:]):
                v = [(float(np.exp(np.log(1 - np.abs(c[m])).mean())), float(np.exp(np.log(r[m]).mean()))) for b, c, r in sets if b == a
                     if (m := (c * side > 0) & (1 - np.abs(c) >= lo) & (1 - np.abs(c) < hi)).sum() >= 10]
                if v:
                    add(rec, p, a, gm([x for x, _ in v]), [q for _, q in v])
    lab = {"par": ("pretrained network, $|\\mathcal{M}|^2$ at tree level", "black", "o"), "ft": ("fine-tuned from it, one-loop $V/B$", "sky", "v"), "sc": ("from scratch at its $\\mu$, $\\sigma$, one-loop $V/B$", "green", "D")}
    plot("angle", arms={a: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-"} for a, (l, c, m) in lab.items()} | {a + "b": {"label": None, "color": c, "band": True} for a, (_, c, _) in lab.items()},
         records=rec, process=r"$e^+e^-\to t\bar t$", process_loc="upper right", panels=[
             {"label": l, "loc": "lower left", "yscale": "log", "ylim": [1e-6, 1e-1], "yticks": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "yticklabels": [f"$10^{{{i}}}$" for i in range(-6, -1)], "ylabel": r"$|\ln r|$, geometric mean", "xlabel": r"$1-|\cos\theta_t|$"} for l in (r"$\cos\theta_t<0$", r"$\cos\theta_t>0$")])


if __name__ == "__main__":
    tr, _ = R.load()
    F = {f.__name__: f for f in (sizes, regions, traj, distance, similar, kin, blocks, second, btraj, width, angle)}
    if sys.argv[1:] == ["--claims"]:
        sys.exit(print(json.dumps({**width(tr, draw=False), "kin": kin(tr, draw=False)})))
    for n in sys.argv[1:] or F:
        F[n](tr)
