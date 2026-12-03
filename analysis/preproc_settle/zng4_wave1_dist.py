#!/usr/bin/env python3
"""preproc_settle step 19 (D747), Joaquin 2026-12-03 ("from the runs we have now ... the mse, median delta and our
measure's plots, with also the numbers"): per observed trial of the lr-only Z+4g searches, Delta = ln(|M|^2_pred/
|M|^2_true) on Suprio's 5e5 test events from the trial's sigma_stage/preds_test.npz, Delta = ln(raw_pred/raw_truth)
(the reading zng4_lr_read.py checked against kit_predict; re-checked here on the same row). Per trial: MSE(Delta),
median(Delta) signed, median |Delta|, non-finite count. Each network's best trial by val_loss_no_reg (the search's
selection, sweeps_local/<sweep>/driver_state.json) gets the figure of zng4_arch_oldbests.png's layout.

    python analysis/preproc_settle/zng4_wave1_dist.py collect   # LLoCa on Jean Zay (login read), slim on CC (CPU job)
    python analysis/preproc_settle/zng4_wave1_dist.py plot      # -> data/zng4_wave1_best.plot.json (plot_lr: data/zng4_wave1_lr_*.plot.json)
    python tools/plot.py analysis/preproc_settle/data/zng4_wave1_best.plot.json   # -> figs/zng4_wave1_best.{png,pdf}

Histograms are made on the site on a fine fixed grid (FINE, 1e-3 wide on [-30, 30], overflow counted and refused)
and merged here into 200 bins over the union of both networks' Delta ranges, snapped outward to the fine grid, so
no event is off the frame. P(|Delta| > eps) is counted on the site on a fixed log grid of eps."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "data", "zng4_wave1_dist.json")
FIG = os.path.join(HERE, "figs", "zng4_wave1_best")
CHECK = "runs/preproc_zngarch_slim_z4g/trial_0623"   # kit_predict's median |Delta| 4.4788e-4 (zng4_arch_oldbests.json)
SWEEP = {"lloca": "zng4_lloca_lr_defaults", "slim": "zng4_slim_lr_defaults"}
LABEL = {"lloca": "LLoCa", "slim": "L-GATr slim"}
STYLE = {"lloca": "vermillion", "slim": "blue"}

SITE = r'''
import glob, json, sys
import numpy as np, yaml
FINE = np.linspace(-30.0, 30.0, 60001)
EPS = np.logspace(-12, 2, 1401)
out = {}
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(pat + "/sigma_stage/preds_test.npz")):
        z = np.load(f)
        with np.errstate(all="ignore"):
            q = np.log(z["raw_pred"].ravel() / z["raw_truth"].ravel())
        ok = np.isfinite(q); d = q[ok]
        run = f[:-len("/sigma_stage/preds_test.npz")]
        a = np.sort(np.abs(d))
        out[run] = {"n": int(q.size), "n_nonfinite": int((~ok).sum()),
                    "lr": float(yaml.safe_load(open(run + "/config.yaml"))["training"]["lr"]),
                    "mse": float(np.mean(d ** 2)), "median": float(np.median(d)), "med_abs": float(np.median(a)),
                    "min": float(d.min()), "max": float(d.max()),
                    "overflow": int(((d < FINE[0]) | (d > FINE[-1])).sum()),
                    "fine": np.histogram(d, FINE)[0].tolist(),
                    "exceed": (1.0 - np.searchsorted(a, EPS, side="right") / len(a)).tolist()}
print("ZNG4W1 " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    lloca = site_python(SITE, ["runs/zng4_lloca_lr_defaults/trial_*"], "ZNG4W1", site="jeanzay")
    slim = site_python(SITE, ["runs/zng4_slim_lr_defaults/trial_*", CHECK], "ZNG4W1")
    c = slim.pop(CHECK)
    ref = json.load(open(os.path.join(HERE, "data", "zng4_arch_oldbests.json")))["slim"]["med_abs"]
    assert abs(c["med_abs"] / ref - 1) < 0.01, (c["med_abs"], ref)   # the reading reproduces kit_predict
    res = {"check": {"preds_test": c["med_abs"], "kit_predict": ref}, "trials": {}}
    for net, d in (("lloca", lloca), ("slim", slim)):
        st = json.load(open(os.path.join(ROOT, "sweeps_local", SWEEP[net], "driver_state.json")))["trials"]
        rid = {t["hp_idx"]: t for t in st.values() if t.get("status") == "observed"}
        for run, v in d.items():
            assert v["overflow"] == 0, (run, v["min"], v["max"])
            hp = int(run.split("trial_")[1][:4])
            t = rid[hp]
            res["trials"][run] = {"net": net, "rid": t["rid"], "val_loss": t["val_loss"], **v}
    json.dump(res, open(OUT, "w"))
    for run, v in sorted(res["trials"].items(), key=lambda kv: (kv[1]["net"], kv[1]["lr"])):
        print("%s lr %.3g %s: MSE(Delta) %.3g, median(Delta) %+.3g, median|Delta| %.3g, val %.3g, %d of %d non-finite"
              % (LABEL[v["net"]], v["lr"], v["rid"], v["mse"], v["median"], v["med_abs"], v["val_loss"],
                 v["n_nonfinite"], v["n"]))


def best(res):
    """Each network's trial with the lowest val_loss_no_reg (the search's selection)."""
    return {net: min((v for v in res["trials"].values() if v["net"] == net), key=lambda v: v["val_loss"])
            for net in LABEL}


def plot():
    """The best trials' Delta figure as a spec (kind delta), drawn by tools/plot.py: the site's fine histograms merged
    into ~200 bins over the union of both networks' ranges, snapped outward to the fine grid."""
    res = json.load(open(OUT))
    b = best(res)
    fine = np.linspace(-30.0, 30.0, 60001)
    lo = min(v["min"] for v in b.values()); hi = max(v["max"] for v in b.values())
    i0 = max(int(np.searchsorted(fine, lo, side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(fine, hi, side="left")), len(fine) - 1)
    step = max((i1 - i0 + 199) // 200, 1)                       # ~200 bins of whole fine bins over the union
    cuts = list(range(i0, i1, step)) + [i1]
    eps = np.logspace(-12, 2, 1401)
    recs = []
    for net, v in b.items():
        h = np.add.reduceat(np.array(v["fine"]), cuts[:-1])[:len(cuts) - 1]
        h[-1] = int(np.sum(v["fine"][cuts[-2]:cuts[-1]]))          # the last coarse bin stops at the union's end
        assert h.sum() == v["n"] - v["n_nonfinite"], (net, h.sum())
        recs.append({"arm": net, "edges": fine[cuts].tolist(), "counts": h.tolist(), "eps": eps.tolist(),
                     "exceed": v["exceed"], "med_abs": v["med_abs"]})
    spec = {"kind": "delta", "out": os.path.relpath(FIG, ROOT), "records": recs,
            "arms": {net: {"label": LABEL[net], "color": STYLE[net]} for net in b},
            "eps_xlim": [float(eps[np.argmax(np.array(b["slim"]["exceed"]) < 1)] / 10), None],
            "process": r"$q\bar q\to Z+4g$"}
    _spec(spec, FIG)
    for net, v in b.items():
        print("best %s: %s lr %.3g val %.3g MSE %.3g median %+.3g med|D| %.3g"
              % (net, v["rid"], v["lr"], v["val_loss"], v["mse"], v["median"], v["med_abs"]))


def _spec(spec, fig):
    """Write a figure's spec next to the data, drawn by tools/plot.py."""
    p = os.path.join(HERE, "data", os.path.basename(fig) + ".plot.json")
    json.dump(spec, open(p, "w"))
    print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


R = r"\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"
QTY = {"mse": (r"$\langle[" + R + r"]^2\rangle$", True),
       "median": (r"$\mathrm{med}\," + R + r"$", False),
       "med_abs": (r"$\mathrm{med}\,|" + R + r"|$", True)}


def plot_lr():
    """One figure per quantity (Joaquin 2026-12-03: "the mse, median delta and our measure's plots"): the quantity
    against the learning rate, one line per network, its earlier search best (step 18, kit_predict on the same test
    events, zng4_arch_oldbests.json) as an open square at its lr. Specs drawn by tools/plot.py."""
    from zngarch_launch import best_trial
    res = json.load(open(OUT))
    old = json.load(open(os.path.join(HERE, "data", "zng4_arch_oldbests.json")))
    for q, (ylab, logy) in QTY.items():
        recs, arms = [], {}
        for net in LABEL:
            arms[net] = {"label": LABEL[net], "color": STYLE[net]}
            arms[net + "_old"] = {"label": LABEL[net] + ", earlier best", "color": STYLE[net], "marker": "s",
                                  "line": "", "open": True}
            recs += [{"arm": net, "x": v["lr"], "y": v[q]} for v in res["trials"].values() if v["net"] == net]
            ob, _ = best_trial(f"preproc_zngarch_{net}_z4g")
            recs.append({"arm": net + "_old", "x": ob["hp"]["training.lr"], "y": old[net][q]})
        fig = os.path.join(HERE, "figs", "zng4_wave1_lr_" + q)
        spec = {"kind": "metric", "out": os.path.relpath(fig, ROOT), "arms": arms, "records": recs,
                "xlabel": r"learning rate $\eta$", "ylabel": ylab, "xscale": "log",
                "legend": "upper left", "process": r"$q\bar q\to Z+4g$"}
        if logy:
            spec["yscale"] = "log"
        else:
            spec.update(hline={"y": 0.0, "label": "no bias"}, sci_y=True)
        _spec(spec, fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot", "plot_lr"])
    {"collect": collect, "plot": plot, "plot_lr": plot_lr}[ap.parse_args().cmd]()
