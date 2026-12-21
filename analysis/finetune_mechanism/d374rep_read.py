"""finetune_mechanism step [2] (design_2026-12-18.txt v3, step A; D539 "why are they causing a problem now?"): the D374
input arms rerun at D374's own setup (job_kit.sh mode A: catalog trial_1262 base, LLoCa muP, batch 16384, 8000 steps,
cosine, 1e5 events), rescale off (input_soft_eps 0) and on (1e-8), seeds 42-44, on e+e- -> u u~ g and q q~ -> Z+4g.

Measures per run: bulk_test MSE(log10|M|^2) (tools/kit_predict.py, kit_result.json), the best validation mu-MSE in
log|M|^2 units (min val_mse_curve x prepd_std^2, the D539 reads' measure), the deepest soft_x stratum's MSE where the
file has one; r = soft/off three-seed geometric mean with its 2-sigma interval (zng4g_d1e3_read.ratio). A run whose
validation exceeds ten times its best so far is listed as a blow-up (read at its best checkpoint, as the run selects).

    python3 analysis/finetune_mechanism/d374rep_read.py [--cached]
        -> data/d374rep.json, figs/d374rep.spec.json, figs/d374rep (tools/plot.py)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from analysis.common.readers import site_python  # noqa: E402
from zng4g_d1e3_read import ratio  # noqa: E402

PROCS = {"uug": "ee_uug", "zng": "uq_zgggg"}
ARMS = ("off", "soft")
SEEDS = {"uug": (42, 43, 44, 45, 46, 47), "zng": (42, 43, 44)}   # u u~ g 45-47: outcome (c) of its 42-44 read

REMOTE = r'''
import json, os, sys
out = {}
for a in sys.argv[1:]:
    lab, d = a.split("#")
    r = {}
    for key, f in (("kit", "kit_benchmark/kit_result.json"), ("res", "result.json"), ("stats", "data_stats.json")):
        try:
            j = json.load(open(os.path.join(d, f)))
            if key == "kit":
                r["strata"] = {k: v.get("logmse") for k, v in j["strata"].items()}
            elif key == "res":
                r["val_mse_curve"] = j.get("val_mse_curve")
            else:
                r["std"] = j["prepd_std"][0]
        except Exception as e:
            r[key + "_error"] = repr(e)[:120]
    out[lab] = r
print("D374REP " + json.dumps(out))
'''


def run_dir(p, arm, s):
    return f"runs/kit/kit_A_{PROCS[p]}_me2_n100000_t8000_d374rep_{arm}_seed{s}"


def deepest_soft(strata):
    soft = {k: v for k, v in strata.items() if "/soft_x_" in k and v is not None}
    if not soft:
        return None
    k = min(soft, key=lambda k: float(k.split("/soft_x_")[1].split("_")[0]))   # lowest lower edge
    return soft[k]


def main():
    cache = os.path.join(HERE, "data", "d374rep_raw.json")
    if "--cached" in sys.argv:
        raw = json.load(open(cache))
    else:
        args = [f"'{p}|{a}|{s}#{run_dir(p, a, s)}'" for p in PROCS for a in ARMS for s in SEEDS[p]]
        raw = site_python(REMOTE, args, "D374REP")
        json.dump(raw, open(cache, "w"))
    res = {"missing": [], "blowups": [], "cells": {}}
    vals = {}
    for k, v in raw.items():
        p, a, s = k.split("|")
        if not v.get("val_mse_curve") or "std" not in v:
            res["missing"].append(k)
            continue
        c = np.array(v["val_mse_curve"], float) * v["std"] ** 2
        if np.any(c > 10 * np.minimum.accumulate(c)):
            res["blowups"].append(k)
        # Z+4g has no KIT scorer (job log: "no benchmark scorer ... predictions only"): its read is the validation one,
        # the measure of D539's Z+4g numbers
        st = v.get("strata")
        bulk = next(x for n, x in st.items() if n.startswith("bulk_test/")) if st else None
        vals.setdefault(p, {}).setdefault(a, {})[int(s)] = {"bulk": bulk, "val": float(c.min()),
                                                              "soft": deepest_soft(st) if st else None}
    for p in PROCS:
        cell = {}
        for m in ("bulk", "val", "soft"):
            per = {a: [vals.get(p, {}).get(a, {}).get(s, {}).get(m) for s in SEEDS[p]] for a in ARMS}
            if any(x is None for a in ARMS for x in per[a]):
                continue
            cell[m] = {a: per[a] for a in ARMS}
            cell[m]["soft_over_off"] = ratio(np.array(per["soft"]), np.array(per["off"]))
            cell[m]["soft_over_off"]["log10_r"] = float(np.log10(cell[m]["soft_over_off"]["r"]))   # decades
        res["cells"][p] = cell
    json.dump(res, open(os.path.join(HERE, "data", "d374rep.json"), "w"), indent=1)
    print(json.dumps(res))
    plot(res)


PANELS = [("uug", "bulk", r"$e^+e^-\to u\bar u g$, bulk test events", r"$\mathrm{MSE}(\log_{10}|\mathcal{M}|^2)$"),
          ("uug", "soft", r"$e^+e^-\to u\bar u g$, deepest soft bin", r"$\mathrm{MSE}(\log_{10}|\mathcal{M}|^2)$"),
          ("uug", "val", r"$e^+e^-\to u\bar u g$, validation", r"$\mathrm{MSE}_{\rm val,\,best}(\log|\mathcal{M}|^2)$"),
          ("zng", "val", r"$q\bar q\to Z+4g$, validation", r"$\mathrm{MSE}_{\rm val,\,best}(\log|\mathcal{M}|^2)$")]


def plot(res):
    """Per panel each arm's seeds side by side (tools/plot.py kind panels); a blown-up run drawn open."""
    arms = {"off": {"label": "momenta as given", "color": "blue", "marker": "o", "line": ""},
            "soft": {"label": r"momenta log-rescaled, $\epsilon=10^{-8}$", "color": "vermillion", "marker": "s", "line": ""},
            "off_blown": {"label": None, "color": "blue", "marker": "o", "line": "", "open": True},
            "soft_blown": {"label": None, "color": "vermillion", "marker": "s", "line": "", "open": True},
            "key_blown": {"label": "open: blew up, read at\nits best checkpoint",
                          "color": "black", "marker": "o", "line": "", "open": True, "key": True}}
    recs = []
    for i, (p, m, _, _) in enumerate(PANELS):
        for x, a in enumerate(ARMS):
            for j, (s, y) in enumerate(zip(SEEDS[p], res["cells"][p][m][a])):
                arm = a + "_blown" if f"{p}|{a}|{s}" in res["blowups"] else a
                recs.append({"panel": i, "arm": arm, "x": x + 0.08 * (j - (len(SEEDS[p]) - 1) / 2), "y": y})
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "d374rep"), "records": recs, "arms": arms,
            "panels": [{"label": lab, "xticks": [], "ylabel": yl} for _, _, lab, yl in PANELS], "ncols": 2, "legend_panel": 1, "legend": "lower left",
            "sharey": False, "yscale": "log", "xlabel": "input arm (one marker per seed)"}
    path = os.path.join(HERE, "figs", "d374rep.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)


if __name__ == "__main__":
    main()
