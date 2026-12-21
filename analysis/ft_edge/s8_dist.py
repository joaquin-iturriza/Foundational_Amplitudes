"""ft_edge step [8] (CLAUDE.md headline measure; words-check item 1, 2026-12-21): delta plots and true-against-predicted
distributions of the test events, for the arms of one set, from the per-event test predictions at the best checkpoint
(reread_<set>_*.npz, readout.load; r = ln((V/B)_pred/(V/B)_true), lnt = ln (V/B)_true, the same 5000 test events in
every run). Per arm: each seed's histogram, then the arithmetic mean over seeds and its lowest-highest seed range as a
band (D254). Two figures: the density of log10|r| (delta plot); the counts of ln(V/B), true and predicted, with their ratio
(true against predicted).

    python3 analysis/ft_edge/s8_dist.py s15r|s14r|s16r     -> figs/ft_edge_<set>_{delta,truepred}.png/.pdf, data/<set>_{delta,truepred}_spec.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402

FT = "fine-tuned, batch 385, lr 0.0018"
# (label, colour) per arm, legend order; s15r and s14r as their trajectory figures (s15_traj.py, s14_traj.py)
SETS = {"s15r": {"S": (r"from scratch, target's own $\mu$, $\sigma$", "blue"),
                 "SP": (r"from scratch, parent's $\mu$, $\sigma$", "vermillion"),
                 "FatS": (FT, "green"), "F655": ("fine-tuned, batch 285, lr 0.012", "purple"),
                 "F": ("fine-tuned, batch 1339, lr 0.055", "black", "--")},
        "s14r": {"S": (r"own $\mu$, $\sigma=0.146$", "blue"), "sd0p3611": (r"own $\mu$, $\sigma=0.361$", "sky"),
                 "sd0p8938": (r"own $\mu$, $\sigma=0.894$", "green"), "sd2p212": (r"own $\mu$, $\sigma=2.21$", "orange"),
                 "sd5p474": (r"own $\mu$, $\sigma=5.474$", "purple"),
                 "SP": (r"parent's $\mu=0.220$, $\sigma=5.474$", "vermillion")},
        "s16r": {"S": (r"from scratch, target's own $\mu$, $\sigma$", "blue"),
                 "SP": (r"from scratch, parent's $\mu$, $\sigma$", "vermillion"),
                 "FatS": (FT + " (Jean Zay)", "green"), "C": (FT + " (CC)", "grey"),
                 "LP": (FT + ", head fitted on the frozen parent", "sky"),
                 "HR": (FT + r", head zeroed", "orange"), "SR": (FT + r", $\sigma$ row zeroed", "purple"),
                 "FZ": (FT + ", blocks 0-7 frozen", "yellow")}}
NB = 40      # source: display only (no number is read from it): 40 bins keep ~125 of 5000 events per bin
FLOOR = R.FLOOR


def per_arm(s):
    _, runs = R.load(s)
    by = {}
    for t, v in runs.items():
        by.setdefault(t.split("|")[3].rsplit("_t", 1)[0], []).append(v)
    return by


def spec(s):
    arms_of, by = SETS[s], per_arm(s)
    by = {a: by[a] for a in arms_of if a in by}
    ld = {a: [np.log10(np.maximum(np.abs(v["r"].astype(float)), FLOOR)) for v in vs] for a, vs in by.items()}
    allv = np.concatenate([x for v in ld.values() for x in v])
    ed = np.linspace(allv.min(), allv.max(), NB + 1)
    lnt = next(iter(by.values()))[0]["lnt"].astype(float)
    assert all(np.array_equal(v["lnt"], by[a][0]["lnt"]) for a in by for v in by[a]), "test events differ between runs"
    pr = [lnt + v["r"].astype(float) for vs in by.values() for v in vs]   # the edges hold every true and predicted event
    et = np.linspace(min(lnt.min(), min(x.min() for x in pr)), max(lnt.max(), max(x.max() for x in pr)) + 1e-9, NB + 1)
    truth = np.histogram(lnt, et)[0]
    arms, rec, tp = {}, [], []
    for a, (lab, c, *ls) in arms_of.items():   # ls: a line style, where the colour is the truth line's black
        if a not in by:
            continue
        arms[a] = {"label": lab, "color": c, "marker": None, **({"line": ls[0]} if ls else {})}
        arms[a + "_b"] = {"label": None, "color": c, "band": True}
        dens = np.array([np.histogram(x, ed)[0] / len(x) / np.diff(ed) for x in ld[a]])
        x = 0.5 * (ed[1:] + ed[:-1])
        rec += [{"panel": 0, "arm": a, "x": float(xi), "y": float(y)} for xi, y in zip(x, dens.mean(0))]
        rec += [{"panel": 0, "arm": a + "_b", "x": float(xi), "lo": float(lo), "hi": float(hi)}
                for xi, lo, hi in zip(x, dens.min(0), dens.max(0))]
        pred = np.array([np.histogram(lnt + v["r"].astype(float), et)[0] for v in by[a]], float)
        tp.append({"arm": a, "edges": et.tolist(), "truth": truth.tolist(), "pred": pred.mean(0).tolist(),
                   "pred_lo": pred.min(0).tolist(), "pred_hi": pred.max(0).tolist()})
    proc = r"$e^{+}e^{-}\to t\bar t$, one loop"
    delta = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_{s}_delta", "arms": arms, "records": rec,
             "ncols": 2, "legend_spare": True, "process": proc, "process_loc": "upper right",
             "xlabel": r"$\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
             "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
             "panels": [{"label": "", "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
                         "yscale": "linear"}]}
    truep = {"kind": "truepred", "out": f"analysis/ft_edge/figs/ft_edge_{s}_truepred", "records": tp,
             "arms": {a: {k: v for k, v in arms[a].items() if k != "marker"} for a in arms_of if a in by},
             "process": proc, "xlabel": r"$\ln(V/B)$", "legend_cell": True,
             "ratio_lim": [0.5, 1.5], "ratio_ticks": [0.5, 1, 1.5]}   # a scale on the ratio (cold read); the tail bins of 3-9 events reach it
    return delta, truep


def claims(s):
    """per arm: the geometric mean over seeds of the test median |r|, and the largest |N_pred/N_true - 1| of the
    seed-mean counts over the bins holding at least 50 true events (the bulk of the truepred figure)"""
    _, truep = spec(s)
    out = {}
    for a, vs in per_arm(s).items():
        out[a] = {"gmed": float("%.3g" % np.exp(np.mean([np.log(np.median(np.abs(v["r"]))) for v in vs]))), "n": len(vs)}
    for d in truep["records"]:
        t, q = np.asarray(d["truth"], float), np.asarray(d["pred"], float)
        k = t >= 50
        out[d["arm"]]["bulk_ratio_dev"] = float("%.3g" % np.abs(q[k] / t[k] - 1).max())
        out[d["arm"]]["bulk_ratio_dev_pct"] = float("%.3g" % (100 * np.abs(q[k] / t[k] - 1).max()))
    return out


if __name__ == "__main__":
    s = sys.argv[1]
    if "--claims" in sys.argv:
        print(json.dumps(claims(s)))
        sys.exit()
    for sp, kind in zip(spec(s), ("delta", "truepred")):
        p = os.path.join(HERE, "data", f"{s}_{kind}_spec.json")
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
