"""Plan ft_edge steps 3 and 5b: every observed trial of a fine-tune and a scratch search, read in median |ln(pred/true)|.

Per search: each trial's recorded validation MSE (val_loss_no_reg, the search's objective), its validation and test
median |ln| (readout.load, the sigma stage's predictions), and per region on test; the trial the search picks (lowest
validation MSE) against the trial the validation median would pick. Per pair of searches (one target, one protocol):
G = scratch / fine-tune of the picked trials' test median |ln|, each pick, against readout.band(3162).
    python3 analysis/ft_edge/search_read.py   -> data/search_read.json, figs/ft_edge_search_picks (tools/plot.py)
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402

# (cell set, target, protocol label): the batch-searched step-3 searches, the full-batch corrected t t~ re-runs
PAIRS = (("s3", "bbx_zz", "batch searched"), ("s3", "ee_ttbar_nlo", "batch searched"),
         ("s2rsrch", "ee_ttbar_nlo", "full batch"))
# FTEDGE_STEP=7: the step-7 searches under the settings in force (parent_shared for the fine-tune, own for scratch: the
# two arms' val MSE are on different standardizations, so the figure's x is the validation median, which is not)
STEP = os.environ.get("FTEDGE_STEP", "3")
TARGETS7 = tuple(t for t in os.environ.get("FTEDGE_TARGETS", "bbx_zz,ee_ttbar_nlo").split(",") if t)
if STEP == "7":
    PAIRS = tuple(("s7", t, "settings in force") for t in TARGETS7)
# FTEDGE_STEP=13: the step-7 scratch search against its re-run under the parent's target standardization; G = SP / scratch
INITS = ("ft", "scr")   # (denominator, numerator) of G
if STEP == "13":
    PAIRS, INITS = (("s13", "ee_ttbar_nlo", "parent's standardization"),), ("scr", "sp")
# FTEDGE_STEP=14: the width dose at the target's own mean, one pair per width w (cells.S14_WIDTHS): the step-7 scratch
# search against the search at standardized width w; G = w / scratch, one panel per width
WIDTHS14 = ("sd0p3611", "sd0p8938", "sd2p212", "sd5p474")
if STEP == "14":
    PAIRS = tuple(("s14", "ee_ttbar_nlo", w) for w in WIDTHS14)
SUF = "" if STEP == "3" else f"_s{STEP}"


def inits(proto):
    """(denominator, numerator) of G for one pair: step 14's width w against scratch, else INITS"""
    return ("scr", proto) if STEP == "14" else INITS


def key(s, tg, proto):
    return f"{s}|{tg}|{proto}" if STEP == "14" else f"{s}|{tg}"


def trials(s, target):
    rec = {f"{c['set']}|{c['target']}|{c['D']:g}|{c['arm']}|s{c['seed']}": c["recorded"]["val_mse_std"]
           for c in json.load(open(os.path.join(HERE, "data", "cells.json"))) if c["set"] == s and c["target"] == target}
    _, te = R.load(s, "test")
    _, va = R.load(s, "val")
    out, missing = {}, {}
    for t in rec:   # every trial of the cells, one without predictions listed apart
        if t not in te or t not in va:
            missing[t] = {"val_mse": rec[t]}
            continue
        v = te[t]
        reg = R.regions(v["lnt"], v["r"], v.get("ymin"))
        out[t] = {"init": t.split("|")[3].split("_t")[0], "val_mse": rec[t],
                  "val_med": float(np.median(np.abs(va[t]["r"]))), "test": {k: x["med_r"] for k, x in reg.items()}}
    return out, missing


def read():
    res, cache = {}, {}
    for s, tg, proto in PAIRS:
        I = inits(proto)
        if (s, tg) not in cache:
            cache[s, tg] = trials(s, tg)
        tr, miss = ({t: v for t, v in x.items() if t.split("|")[3].split("_t")[0] in I} for x in cache[s, tg])
        D = next(c["D"] for c in json.load(open(os.path.join(HERE, "data", "cells.json"))) if c["set"] == s and c["target"] == tg)
        row = {"n": {i: sum(v["init"] == i for v in tr.values()) for i in I}, "pick": {}, "trials": tr,
               "missing": miss, "band": R.band(D)}
        for by in ("val_mse", "val_med"):
            p = {i: min((t for t, v in tr.items() if v["init"] == i), key=lambda t: tr[t][by]) for i in I}
            d, n = I
            G = {reg: tr[p[n]]["test"][reg] / tr[p[d]]["test"][reg] for reg in tr[p[d]]["test"]}
            row["pick"][by] = {"trial": p, "test_all": {i: tr[p[i]]["test"]["all"] for i in p}, "G": G,
                               # G = numerator / denominator of INITS: above the band the numerator is worse
                               "class": R.cls(G["all"], row["band"]) if I == ("ft", "scr") else
                               {"gain": f"{n} worse", "loss": f"{n} better", "within": "within"}[R.cls(G["all"], row["band"])],
                               # a trial without predictions could be the median's pick: provisional until re-read
                               "provisional": bool(miss) and by == "val_med"}
        row["same_pick"] = {i: row["pick"]["val_mse"]["trial"][i] == row["pick"]["val_med"]["trial"][i] for i in I}
        res[key(s, tg, proto)] = row
    return res


ARMS = {"ft": ("fine-tuned", "vermillion", "o"), "scr": ("from scratch", "blue", "s")}
if STEP == "13":   # step2_read's styles for the same arms (one style per arm across the set, cold read 2026-12-15)
    ARMS = {"scr": ("from scratch", "blue", "s"), "sp": ("from scratch,\nparent's standardization", "orange", "P")}   # the set's name on two lines: one plot box


if STEP == "14":   # the width arms: sigma of the standardized target at its own mean (tstats/<w>/data_stats.json)
    ARMS = {"scr": ("from scratch", "blue", "s"), **{w: (r"$\sigma_y=%s$" % w[2:].replace("p", "."), c, m) for w, c, m in
            zip(WIDTHS14, ("orange", "green", "purple", "red"), ("P", "D", "v", "^"))}}


XK = "val_mse" if STEP == "3" else "val_med"


def vb_labels(tg):
    """the one-loop target is V/B (data.target_over_born): its panel's axes say so, the tree's keep |M|^2"""
    if tg != "ee_ttbar_nlo":
        return {}
    q = r"(V/B)_{\rm pred}/(V/B)_{\rm true}"
    return {"ylabel": r"$\mathrm{med}_{\rm test}\,|\ln(" + q + r")|$",
            "xlabel": r"$\mathrm{MSE}_{\rm val}(\ln V/B)$" if XK == "val_mse" else r"$\mathrm{med}_{\rm val}\,|\ln(" + q + r")|$"}


def spec(res):
    recs, arms = [], {}
    for k, (i, (lab, col, mk)) in enumerate(ARMS.items()):
        arms[i] = {"label": lab, "color": col, "marker": mk, "line": ""}
    # one ring marks each search's pick: one legend entry for both, so the legend fits inside the axes (cold read
    # 2026-12-15: a per-arm pick entry put it outside)
    arms["pick"] = {"label": r"its lowest $\mathrm{MSE}_{\rm val}$", "color": "black", "marker": "o", "line": "",
                    "open": True, "ms": 15}
    for j, (s, tg, proto) in enumerate(PAIRS):
        row = res[key(s, tg, proto)]
        for t, v in row["trials"].items():
            recs.append({"panel": j, "arm": v["init"], "x": v[XK], "y": v["test"]["all"]})
        for i in inits(proto):
            t = row["pick"]["val_mse"]["trial"][i]
            recs.append({"panel": j, "arm": "pick", "x": row["trials"][t][XK], "y": row["trials"][t]["test"]["all"]})
    return {"kind": "panels", "out": os.path.join(HERE, "figs", f"ft_edge{SUF}_search_picks"), "records": recs, "arms": arms,
            "sharey": False, "xscale": "log", "yscale": "log", "panel_loc": "lower right",   # the points rise along the diagonal
            "xlabel": r"$\mathrm{MSE}_{\rm val}(\ln|\mathcal{M}|^2)$" if XK == "val_mse" else
                      r"$\mathrm{med}_{\rm val}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$", "ylabel": R.YR,
            "panels": [dict({"label": R.TARGETS[tg]}, **vb_labels(tg)) for _, tg, proto in PAIRS]}   # the protocol (batch searched / full) in the caption: the process label names the process only


if __name__ == "__main__":
    res = read()
    json.dump(res, open(os.path.join(HERE, "data", f"search_read{SUF}.json"), "w"), indent=1)
    for k, row in res.items():
        print(k, row["n"], "same pick:", row["same_pick"], "without predictions:", row["missing"])
        for by, p in row["pick"].items():
            d, n = p["trial"]
            print(f"  by {by}: {d} {p['trial'][d]} {p['test_all'][d]:.3g}  {n} {p['trial'][n]} {p['test_all'][n]:.3g}"
                  f"  G={n}/{d} {p['G']['all']:.3f} {p['class']}{' (provisional)' if p['provisional'] else ''}  regions " + " ".join(f"{r}:{g:.2f}" for r, g in p["G"].items()))
    if "--figs" in sys.argv:
        f = os.path.join(HERE, "data", f"search_picks{SUF}_spec.json")
        json.dump(spec(res), open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)
