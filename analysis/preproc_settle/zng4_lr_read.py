#!/usr/bin/env python3
"""preproc_settle step 19 (D747): per observed trial of the lr-only Z+4g searches (zng4_{lloca,slim}_lr_defaults), the
median |ln(|M|^2_pred/|M|^2_true)| on Suprio's 5e5 test events, read from the trial's own sigma_stage/preds_test.npz
(raw_pred against raw_truth; F of the target R = |M|^2/F cancels in the ratio). How raw_* is read (linear values or
logs) is fixed by a check row: the step 18 slim best (runs/preproc_zngarch_slim_z4g/trial_0623) read the same way against its
kit_predict median (data/zng4_arch_oldbests.json, natural log).

    python analysis/preproc_settle/zng4_lr_read.py collect   # LLoCa on Jean Zay (login read), slim on CC (CPU job)
    python analysis/preproc_settle/zng4_lr_read.py plot      # -> data/zng4_lr_wave.plot.json
    python tools/plot.py analysis/preproc_settle/data/zng4_lr_wave.plot.json   # -> figs/zng4_lr_wave.{png,pdf}"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

OUT = os.path.join(HERE, "data", "zng4_lr_read.json")
OLD = os.path.join(HERE, "data", "zng4_arch_oldbests.json")
FIG = os.path.join(HERE, "figs", "zng4_lr_wave")
SPEC = os.path.join(HERE, "data", "zng4_lr_wave.plot.json")   # drawn by tools/plot.py
CHECK = "runs/preproc_zngarch_slim_z4g/trial_0623"
SITE = r'''
import glob, json, sys
import numpy as np, yaml
out = {}
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(pat + "/sigma_stage/preds_test.npz")):
        z = np.load(f); rp, rt = z["raw_pred"].ravel(), z["raw_truth"].ravel()
        d = rp - rt                                          # raw_* in log
        with np.errstate(all="ignore"):
            q = np.log(rp / rt)                              # raw_* linear (|M|^2 or R)
        run = f[:-len("/sigma_stage/preds_test.npz")]
        lr = float(yaml.safe_load(open(run + "/config.yaml"))["training"]["lr"])
        out[run] = {"n": int(d.size), "lr": lr, "raw_min": float(rt.min()), "raw_max": float(rt.max()),
                    "diff": {"n_nonfinite": int((~np.isfinite(d)).sum()), "med": float(np.median(np.abs(d[np.isfinite(d)])))},
                    "lnratio": {"n_nonfinite": int((~np.isfinite(q)).sum()), "med": float(np.median(np.abs(q[np.isfinite(q)])))}}
print("ZNG4LR " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    lloca = site_python(SITE, ["runs/zng4_lloca_lr_defaults/trial_*"], "ZNG4LR", site="jeanzay")
    slim = site_python(SITE, ["runs/zng4_slim_lr_defaults/trial_*", CHECK], "ZNG4LR")
    old = json.load(open(OLD))["slim"]["med_abs"]
    c = slim.pop(CHECK)
    # which reading of raw_* reproduces kit_predict's ln median on the check row: ln(pred/true) of linear values,
    # or a difference of logs (natural or base 10)
    ways = {("lnratio", 1.0): c["lnratio"]["med"], ("diff", 1.0): c["diff"]["med"], ("diff", 2.302585): c["diff"]["med"] * 2.302585}
    hit = [w for w, m in ways.items() if abs(m / old - 1) < 0.05]
    assert len(hit) == 1, f"check row {c} against kit_predict's {old}: {hit}"
    (key, scale), = hit
    res = {"check": {"row": c, "kit_predict_ln": old, "reading": key, "scale_to_ln": scale}, "trials": {}}
    for net, d in (("lloca", lloca), ("slim", slim)):
        for run, v in d.items():
            res["trials"][run] = {"net": net, **v, "n_nonfinite": v[key]["n_nonfinite"], "med_abs_ln": v[key]["med"] * scale}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res["check"]))
    for run, v in sorted(res["trials"].items(), key=lambda kv: (kv[1]["net"], kv[1]["lr"])):
        print(v["net"], run.split("/")[-1], "lr %.3g" % v["lr"], "med|ln ratio| %.3g" % v["med_abs_ln"],
              "n %d nonfinite %d" % (v["n"], v["n_nonfinite"]))


def plot():
    """The spec of the figure (lr against median |ln ratio| per network, its earlier best as an open square), drawn by
    tools/plot.py."""
    from zngarch_launch import best_trial
    d, old = json.load(open(OUT)), json.load(open(OLD))
    recs, arms = [], {}
    for net, col, name in (("lloca", "vermillion", "LLoCa"), ("slim", "blue", "L-GATr slim")):
        arms[net] = {"label": name, "color": col}
        arms[net + "_old"] = {"label": name + ", earlier best", "color": col, "marker": "s", "line": "", "open": True}
        recs += [{"arm": net, "x": v["lr"], "y": v["med_abs_ln"]} for v in d["trials"].values() if v["net"] == net]
        ob, _ = best_trial(f"preproc_zngarch_{net}_z4g")
        recs.append({"arm": net + "_old", "x": ob["hp"]["training.lr"], "y": old[net]["med_abs"]})
    spec = {"kind": "metric", "out": os.path.relpath(FIG, ROOT), "arms": arms, "records": recs,
            "xlabel": r"learning rate $\eta$", "xscale": "log", "yscale": "log",
            "ylabel": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
            "legend": "upper left", "process": r"$q\bar q\to Z+4g$"}
    json.dump(spec, open(SPEC, "w"), indent=1)
    print(f"python tools/plot.py {os.path.relpath(SPEC, ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot"])
    {"collect": collect, "plot": plot}[ap.parse_args().cmd]()
