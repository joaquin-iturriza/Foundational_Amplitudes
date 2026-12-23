"""ft_edge step [8] (CLAUDE.md headline measure; words-check item 1, 2026-12-21): delta plots and true-against-predicted
distributions of the test events, for the arms of one set, from the per-event test predictions at the best checkpoint
(reread_<set>_*.npz, readout.load; r = ln((V/B)_pred/(V/B)_true), lnt = ln (V/B)_true, the same 5000 test events in
every run). Per arm: each seed's histogram, then the arithmetic mean over seeds and its lowest-highest seed range as a
band (D254). Two figures: the density of log10|r| (delta plot); the counts of ln(V/B), true and predicted, with their ratio
(true against predicted).

A third figure (D613: MSE and per-region errors beside them): per arm at the selected checkpoint, the test median |r|,
MSE(ln V/B) = mean r^2 and the median |r| in the four regions of readout.REG, from data/step<set>_read.json (readout.py
collect), each the geometric mean over seeds with the lowest-highest seed as a bar (D254).

    python3 analysis/ft_edge/s8_dist.py s15r|s14r|s16r|s17r|s18r|s22b|s23|s27|s31zz|s31d3|s31d4     -> figs/ft_edge_<set>_{delta,truepred,measures}.png/.pdf, data/<set>_{...}_spec.json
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
        "s14r": {"S": (r"from scratch, own $\mu$, $\sigma=0.146$", "blue"), "sd0p3611": (r"from scratch, own $\mu$, $\sigma=0.361$", "#a29dd1"),
                 "sd0p8938": (r"from scratch, own $\mu$, $\sigma=0.894$", "#7f72bd"), "sd2p212": (r"from scratch, own $\mu$, $\sigma=2.21$", "#5b3a9e"),
                 "sd5p474": (r"from scratch, own $\mu$, $\sigma=5.474$", "#3b0f70"),
                 "SP": (r"from scratch, parent's $\mu=0.220$, $\sigma=5.474$", "vermillion")},
}
import s16_read  # noqa: E402   step 16's arms in its figures' names and colours
SETS["s16r"] = {a: (lab, c) for a, (lab, c, _) in s16_read.ARMS.items()}
# s16r's delta plot in two panels (cold read 2026-12-21: six curves overlap in one): the from-scratch networks with the
# earlier fine-tune and its rerun; the rerun with the four changed fine-tunes
PANELS = {"s16r": [("S", "SP", "FatS", "C"), ("C", "LP", "HR", "SR", "FZ")]}
import s17_read  # noqa: E402   step 17's arms in its figures' names and colours
SETS["s17r"] = {a: (lab, c) for a, (lab, c, _) in s17_read.ARMS.items()}
import s18_read  # noqa: E402   step 18: step 17's names and colours, the mean on its squared error dashed
SETS["s18r"] = {a: (lab, c, ls) for a, (lab, c, _, ls) in s18_read.ARMS.items()}
# from scratch; the fine-tunes on the NLL; the fine-tunes on the squared error (cold read 2026-12-22: in one panel
# the fine-tunes' bands hid the squared-error lines)
PANELS["s18r"] = [("S", "Smu", "SP", "SPmu"), ("C", "LP", "S"), ("Cmu", "LPmu", "Smu")]
# from scratch at the target's own standardization repeated in the fine-tunes' panel as the reference, line only
# (cold read 2026-12-22: the right panel had nothing to read the fine-tunes against)
REF = {"s18r": {1: ("S",), 2: ("Smu",)}}
import s22b_traj_fig as S22B  # noqa: E402   step 22 Part B: every 34000-step network, step 21's and step 22's in one set
SETS["s22b"] = {a: (lab, c) for a, (lab, c, _) in S22B.LAB.items()}
PANELS["s22b"] = list(S22B.COLS)
import s23_fig as S23  # noqa: E402   step 23: the second search's two settings beside step 21's S and SP
SETS["s23"] = {a: (lab, c) for a, (lab, c, _) in S23.LAB.items()}
# step 27: the network is the panel (its colour in step 27's other figures for the unchanged runs), the change of the lr the colour and line
_S27 = {"up3540": (r"every lr $\times7.65$ from step 3540", "orange", ":"), "down3540": ("every lr smaller from step 3540", "black", "--"),
        "head0": (r"output row's lr $/37.5$ from step 0", "purple", "-.")}
_OWN27 = {"S": (r"scratch, target's $\mu$, $\sigma$", "blue"), "SPatS": (r"scratch, parent's $\mu$, $\sigma$", "green"), "LP": ("fine-tuned, fitted head", "sky")}
PANELS["s27"] = [("S", "S_up3540", "S_down3540"), ("SPatS", "SPatS_head0", "SPatS_down3540"), ("LP", "LP_head0", "LP_down3540")]   # ft_edge_s27_final's order
SETS["s27"] = {a: _S27[a.split("_")[1]] if "_" in a else (_OWN27[a][0] + ", unchanged", _OWN27[a][1]) for pn in PANELS["s27"] for a in pn}
PANEL_NAMES = {"s27": [_OWN27[pn[0]][0] for pn in PANELS["s27"]]}
import s31_fig as S31  # noqa: E402   step 31: one-loop b b~ -> Z Z, the set of its own process
SETS["s31zz"] = {a: (lab, c) for a, (lab, c, _) in S31.B.items()}
SETS.update({f"s31{d}": {f"{a}_{d}": (lab, c) for a, (lab, c, _) in S31.ARM.items()} for d in ("d3", "d4")})   # step 31: one-loop t t~ at 1000 and 10^4 events
PROC = {"s31zz": ("bbx_zz_nlo", S31.BBZZ), **{f"s31{d}": ("ee_ttbar_nlo", S31.CASE[d][0]) for d in ("d3", "d4")}}   # stacked in one figure: the label tells the two sizes apart   # (target of the runs' tags, label); the others are one-loop t t~
JOIN = {"s31zz": ("s31",), "s31d3": ("s31",), "s31d4": ("s31",), "s22b": ("s21", "s22b"), "s23": ("s21", "s23"), "s27": ("s21", "s27")}   # a set read from several rereads
NAME = {**S22B.NEW, "SPh": "H", "SPm": "M"}
# the true-against-predicted figure's arms, where a set has more than one ratio panel shows: the fine-tune and the
# network from scratch at the two settings compared, and the reference
TALL = {"s22b": 1.7, "s23": 1.2, "s27": 1.2}   # the legend box's height in plot boxes: eight two-line names
TP_ARMS = {"s22b": {"S": r"scratch, target's $\mu$, $\sigma$, batch 385", "SPatS": r"scratch, parent's $\mu$, $\sigma$, batch 385",
                    "LP": "fine-tuned, fitted head, batch 385", "SP*": r"scratch, parent's $\mu$, $\sigma$, batch 710",
                    "LP*": "fine-tuned, fitted head, batch 710"},
           "s23": {"S": r"scratch, target's $\mu$, $\sigma$, batch 385", "SP": r"scratch, parent's $\mu$, $\sigma$, batch 290", "H": r"scratch, parent's $\mu$, $\sigma$, batch 177",
                   "M": r"scratch, parent's $\mu$, $\sigma$, batch 2148", "LPh": "fine-tuned, fitted head, batch 177"},
           "s27": {"S": _OWN27["S"][0], "SPatS": _OWN27["SPatS"][0], "SPatS_head0": _OWN27["SPatS"][0] + "\noutput row's lr $/37.5$",
                   "LP": _OWN27["LP"][0], "LP_head0": _OWN27["LP"][0] + "\noutput row's lr $/37.5$"}}
TP_LOOK = {"s27": {"SPatS_head0": {"color": "vermillion", "line": "--"}, "LP_head0": {"color": "purple", "line": "--"}}}
# a set's arms whose test predictions are not their trained network (s16_read.SEL_INVALID): left out of every figure
INVALID = {"s16r": set(s16_read.SEL_INVALID)}
NB = 40      # source: display only (no number is read from it): 40 bins keep ~125 of 5000 events per bin
FLOOR = R.FLOOR


def per_arm(s):
    by = {}
    for t, v in ((t, v) for x in JOIN.get(s, (s,)) for t, v in R.load(x)[1].items()):
        if s in PROC and t.split("|")[1] != PROC[s][0]:
            continue
        a = t.split("|")[3].rsplit("_t", 1)[0]
        a = NAME.get(a, a) if s in JOIN and s not in PROC else a
        if a not in INVALID.get(s, ()):
            by.setdefault(a, []).append(v)
    n = {a: len(v) for a, v in by.items()}
    assert s != "s23" or all(n.get(a) == k for a, k in {"S": 6, "SP": 6, "H": 6, "M": 6, "LPh": 3}.items()), n   # the captions' seeds
    assert s != "s27" or all(n.get(a) == (3 if "3540" in a else 6) for a in SETS[s]), n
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
        for pn in PANELS.get(s, [None]):   # a panel per group of arms (s16r: the references, the changed fine-tunes)
            if pn is not None and a not in pn:
                continue
            i = 0 if pn is None else PANELS[s].index(pn)
            rec += [{"panel": i, "arm": a, "x": float(xi), "y": float(y)} for xi, y in zip(x, dens.mean(0))]
            if a not in REF.get(s, {}).get(i, ()):
                rec += [{"panel": i, "arm": a + "_b", "x": float(xi), "lo": float(lo), "hi": float(hi)}
                        for xi, lo, hi in zip(x, dens.min(0), dens.max(0))]
        pred = np.array([np.histogram(lnt + v["r"].astype(float), et)[0] for v in by[a]], float)
        tp.append({"arm": a, "edges": et.tolist(), "truth": truth.tolist(), "pred": pred.mean(0).tolist(),
                   "pred_lo": pred.min(0).tolist(), "pred_hi": pred.max(0).tolist()})
    rr = [p / q for d in tp for p, q in zip(d["pred"], d["truth"]) if q > 0]   # the seed means: a band past it is cut at the frame
    lo, hi = (0.5, 1.5) if 0.5 <= min(rr) and max(rr) <= 1.5 else (0.0, float(np.ceil(2 * max(rr)) / 2))
    proc = PROC[s][1] if s in PROC else r"$e^{+}e^{-}\to t\bar t$, one loop"
    delta = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_{s}_delta", "arms": arms, "records": rec,
             "ncols": len(PANELS.get(s, [None])) + 1, "legend_spare": True, "process": proc, "process_loc": "upper right",
             "xlabel": r"$\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
             "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
             "panels": [{"label": nm, "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
                         "yscale": "linear"} for nm in PANEL_NAMES.get(s, [""] * len(PANELS.get(s, [None])))]}
    truep = {"kind": "truepred", "out": f"analysis/ft_edge/figs/ft_edge_{s}_truepred", "records": tp,
             "arms": {a: {k: v for k, v in arms[a].items() if k != "marker"} for a in arms_of if a in by},
             "process": proc, "xlabel": r"$\ln(V/B)$", "legend_cell": True,
             **({"ratio_ticks": [0.5, 1, 2]} if s == "s16r" else {"ratio_lim": [lo, hi], "ratio_ticks": [1, hi] if s == "s31d3" else [lo, 1, hi]}),   # s16r: the asinh ratio axis, linear over the bulk (cold read 2026-12-21: 0-4 flattened it)
             "truth_band": r"ratio $1\pm1/\sqrt{N_{\rm true}}$"}   # a scale on the ratio (cold read) holding every bin
    if s in TP_ARMS:
        truep["records"] = [d for d in tp if d["arm"] in TP_ARMS[s]]
        truep["arms"] = {a: dict(truep["arms"][a], label=lab, **TP_LOOK.get(s, {}).get(a, {})) for a, lab in TP_ARMS[s].items()}
    if s in KEYED:   # eight full names do not fit the legend's box: colour keys the arm, line the loss
        for a in arms:
            arms[a]["label"] = None
        delta["arms"] = {**KEYED[s](), **arms}
        # the true-against-predicted check of the squared-error arms alone, by their step-17 names (their NLL
        # counterparts are fig. s17r_truepred's); eight curves in one ratio panel do not read
        mu = {a: a[:-2] for a in arms_of if a.endswith("mu") and a in by}
        truep["records"] = [d for d in truep["records"] if d["arm"] in mu]
        truep["arms"] = {a: dict(truep["arms"][a], label=s17_read.ARMS[b][0]) for a, b in mu.items()}
        truep["ratio_h"] = 0.6   # cold read 2026-12-22: the ratio panel too flat to read the tail bins
        truep["ratio_ticks"] = [0, 1, 2, 4]
    if s in TALL:
        delta["spare_h_mult"] = TALL[s]
    if s == "s27":   # one entry per change of the lr
        delta["process_loc"] = "upper left"
        delta["ylim"] = [-0.9, 4.8]
        for pn in delta["panels"]:
            pn["loc"] = "lower right"
        seen = set()
        for a in delta["arms"].values():
            a["label"] = None if a.get("label") in seen else a.get("label")
            seen.add(a["label"])
    if s == "s22b":
        delta["ylim"] = [-0.25, 5.8]
        delta["process_loc"] = "upper left"   # cold read 2026-12-23: the label lay on the fine-tunes' second peaks
    return delta, truep


def _keys18():
    return {**{f"key_{a}": {"label": lab, "color": c, "marker": "None", "key": True}
               for a, (lab, c, _) in s17_read.ARMS.items() if a in ("S", "SP", "C", "LP")},
            "key_nll": {"label": "Gaussian NLL", "color": "black", "marker": "None", "key": True},
            "key_mse": {"label": "mean on its squared error", "color": "black", "marker": "None", "line": "--", "key": True}}


KEYED = {"s18r": _keys18}


MEAS = (("all", r"$\mathrm{med}_{\rm test}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$", "all test events"),
        ("mse", r"$\langle \ln^2((V/B)_{\rm pred}/(V/B)_{\rm true})\rangle_{\rm test}$", "all test events"),
        ("top10_M2", None, r"10% largest $V/B$"), ("bottom50_M2", None, r"50% smallest $V/B$"),
        ("singular10_ymin", None, R.REG["singular10_ymin"]), ("rest", None, R.REG["rest"]))


def measures(s):
    """{arm: {measure: [per-seed values]}} at the selected checkpoint, from data/step<set>_read.json (a joined
    set: from its rereads, by readout.regions, which wrote that file)"""
    if s in JOIN:
        out = {}
        for a, vs in per_arm(s).items():
            reg = [R.regions(v["lnt"].astype(float), v["r"].astype(float), v["ymin"]) for v in vs]
            out[a] = {m: [g["all"]["mse"] if m == "mse" else g[m]["med_r"] for g in reg] for m, *_ in MEAS}
        return out
    pr = json.load(open(os.path.join(HERE, "data", f"step{s[1:]}_read.json")))["ee_ttbar_nlo"]["arms"]["per_run"]
    out = {}
    for key, v in sorted(pr.items()):
        a = key.split("|")[3].rsplit("_t", 1)[0]
        if a in INVALID.get(s, ()):
            continue
        for m, *_ in MEAS:
            out.setdefault(a, {}).setdefault(m, []).append(v[m])
    return out


BAND_REF = {"s17r": [("SP", "#D55E00"), ("S", "#0072B2")], "s18r": [("Smu", "#0072B2")]}   # step 17: the text reads every fine-tune against both from-scratch arms


def measures_spec(s):
    arms_of, by = SETS[s], measures(s)
    mk = {a: v[2] for a, v in {"s16r": s16_read.ARMS, "s17r": s17_read.ARMS, "s18r": s18_read.ARMS, "s22b": S22B.LAB, "s23": S23.LAB}.get(s, {}).items()}   # step 16, 17's markers as in its trajectory figure
    if s == "s27":
        mk = {a: {"S": "o", "SPatS": "D", "LP": "v"}[a.split("_")[0]] for a in arms_of}
    arms = {a: {"label": lab, "color": c, "marker": mk.get(a, "osDPv^<>"[i % 8]), "ms": 4, "line": ""}
            for i, (a, (lab, c, *_)) in enumerate(arms_of.items()) if a in by}
    rec = []
    for p, (m, *_) in enumerate(MEAS):
        for i, a in enumerate(arms):
            ys = [y for y in by[a][m] if y > 0 and np.isfinite(y)]
            assert len(ys) == len(by[a][m]), f"{s} {a} {m}: a seed without a positive value"
            g = float(np.exp(np.mean(np.log(ys))))
            rec.append({"panel": p, "arm": a, "x": i, "y": g, "yerr": [max(g - min(ys), 0.0), max(max(ys) - g, 0.0)]})
    n_arms = len(arms)
    for ref, col in BAND_REF.get(s, ()):   # the arms the text compares the others against, times and over the band
        if ref not in arms:                  # max(s, 2.38) at its least
            continue
        b = R.band(3162)
        arms["band_" + ref] = {"label": arms[ref]["label"] + rf", $\times\!/\!\div\,{b:.3g}$", "color": col, "band": True}
        for p, (m, *_) in enumerate(MEAS):
            g = next(d["y"] for d in rec if d["panel"] == p and d["arm"] == ref)
            rec += [{"panel": p, "arm": "band_" + ref, "x": x, "lo": g / b, "hi": g * b} for x in (-0.5, n_arms - 0.5)]
    if s in KEYED:   # as the delta plot: colour and marker key the arm, a filled or open marker the loss
        for a in arms:
            arms[a]["label"] = None if not a.startswith("band_") else rf"$\times\!/\!\div\,{R.band(3162):.3g}$ around the open blue circle"
            if a.endswith("mu"):
                arms[a]["open"] = True
        k = KEYED[s]()
        for a in ("S", "SP", "C", "LP"):
            k[f"key_{a}"] |= {"marker": s17_read.ARMS[a][2], "ms": 4, "line": ""}
        k["key_nll"] |= {"marker": "o", "ms": 4, "line": "", "color": "grey"}
        k["key_mse"] |= {"marker": "o", "ms": 4, "line": "", "color": "grey", "open": True}
        arms = {**k, **arms}
    return {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_{s}_measures", "arms": arms, "records": rec,
            "sharey": False, "ncols": 4 if s in KEYED or s in TALL else 7, "legend_spare": True, "spare_h_mult": TALL.get(s, 1.0), "xscale": "linear",   # keyed: its taller legend pushes one row's ticks off the canvas
           
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "upper left", "panel_loc": "lower right",
            "panels": [{"label": lab, **({"xticks": [1, 4, 7], "xticklabels": ["scratch,\nown", "scratch,\nparent's", "fine-\ntuned"]} if s == "s27" else {"xticks": []}), "yscale": "log",
                        "ylabel": yl or r"$\mathrm{med}_{\rm test}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"}
                       for m, yl, lab in MEAS]}


def claims(s):
    """per arm, read on its set's true-against-predicted figure's own bins (spec(): they span the true events and every
    arm's predictions in the set, so dev_pct and pull of the same runs differ between sets; gmed and mode_seeds do not):
    gmed      the geometric mean over seeds of the test median |r|
    dev_pct   the largest |N_pred / N_true - 1| (percent) of the seed-mean counts of ln(V/B) over every bin with true events
    pull      the largest |N_pred - N_true| / sqrt(N_true) over those bins (the figure's own bins; pull_ntrue that bin's
              true count): the deviation in units of the true count's
              Poisson error, so a tail bin of 3 events and a bulk bin of 200 are judged on one scale (no event threshold)
    mode_seeds  each seed's modal bin of log10|r| (its peak, on the set's delta-plot bins) and its peak density"""
    by = per_arm(s)
    seeds = {}
    for key in (k for x in JOIN.get(s, (s,)) for k in R.load(x)[1]):   # the same order per_arm reads them in
        if s in PROC and key.split("|")[1] != PROC[s][0]:
            continue
        a = key.split("|")[3].rsplit("_t", 1)[0]
        seeds.setdefault(NAME.get(a, a) if s in JOIN and s not in PROC else a, []).append(int(key.rsplit("|s", 1)[1]))
    delta, tp = spec(s)
    lnt = next(iter(by.values()))[0]["lnt"].astype(float)
    # the true-against-predicted figure's own bins (they span the predictions too; cold read 2026-12-22 found the
    # claim read on bins over the true range alone, which the figure does not draw)
    et = np.asarray(tp["records"][0]["edges"], float)
    tr = np.histogram(lnt, et)[0].astype(float)
    k = tr > 0
    x = sorted({d["x"] for d in delta["records"] if d["panel"] == 0 and "y" in d})
    ed = np.r_[x[0] - (x[1] - x[0]) / 2, (np.array(x[1:]) + np.array(x[:-1])) / 2, x[-1] + (x[1] - x[0]) / 2]
    out = {}
    for a, vs in by.items():
        q = np.mean([np.histogram(lnt + v["r"].astype(float), et)[0] for v in vs], 0)
        modes = {}
        for sd, v in zip(seeds[a], vs):
            h = np.histogram(np.log10(np.maximum(np.abs(v["r"].astype(float)), FLOOR)), ed)[0] / len(v["r"]) / np.diff(ed)
            modes[f"s{sd}"] = {"mode": float("%.2g" % x[int(h.argmax())]), "peak": float("%.3g" % h.max())}
        out[a] = {"gmed": float("%.3g" % np.exp(np.mean([np.log(np.median(np.abs(v["r"]))) for v in vs]))), "n": len(vs),
                  "dev_pct": float("%.3g" % (100 * np.abs(q[k] / tr[k] - 1).max())),
                  "pull": float("%.3g" % (np.abs(q[k] - tr[k]) / np.sqrt(tr[k])).max()),
                  "pull_seeds": {f"s{sd}": float("%.3g" % (np.abs(np.histogram(lnt + v["r"].astype(float), et)[0][k] - tr[k]) / np.sqrt(tr[k])).max()) for sd, v in zip(seeds[a], vs)},
                  "pull_ntrue": int(tr[k][(np.abs(q[k] - tr[k]) / np.sqrt(tr[k])).argmax()]), "mode_seeds": modes}
    return out


if __name__ == "__main__":
    s = sys.argv[1]
    if "--claims" in sys.argv:
        if s in JOIN:   # no step<set>_read.json: the seeds in per_arm's order (their run keys sorted)
            seeds = {a: {m: [float("%.3g" % x) for x in v] for m, v in d.items()} for a, d in measures(s).items()}
        else:
            pr = json.load(open(os.path.join(HERE, "data", f"step{s[1:]}_read.json")))["ee_ttbar_nlo"]["arms"]["per_run"]
            seeds = {}   # each seed's value per measure, for a claim about one seed
            for key, v in pr.items():
                seeds.setdefault(key.split("|")[3].rsplit("_t", 1)[0], {}).update(
                    {m: {**seeds.get(key.split("|")[3].rsplit("_t", 1)[0], {}).get(m, {}), key.rsplit("|", 1)[1]: float("%.3g" % v[m])}
                     for m, *_ in MEAS})
        print(json.dumps(claims(s) | {"seeds": seeds, "measures": {a: {m: float("%.3g" % np.exp(np.mean(np.log(v))))
                                                            for m, v in d.items()} for a, d in measures(s).items()}}))
        sys.exit()
    # step 31's t t~ sizes: the measures are ft_edge_s31_sizes and _regions
    for sp, kind in zip((*spec(s), None if s in ("s31d3", "s31d4") else measures_spec(s)), ("delta", "truepred", "measures")):
        if sp is None:
            continue
        p = os.path.join(HERE, "data", f"{s}_{kind}_spec.json")
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
