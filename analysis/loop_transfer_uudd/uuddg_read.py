"""Kraemer (5), D782/D785: one-loop u u~ -> d d~ g on V/B, fine-tuned from the one-loop 2 -> 2 pretraining
ltu_pre_vb_L22 (ftLvb) against scratch on V/B (scrvb), on the mixture pool (_smix), lr from the lr law, no search,
seeds 42-44, D_train 10^2..10^4 (design passed 2026-12-04 13:56 UTC).

    LTR_SITE=jeanzay python analysis/loop_transfer_uudd/uuddg_read.py collect   # preds_test.npz of the 30 runs
    python analysis/loop_transfer_uudd/uuddg_read.py read                       # data/uuddg_read.json, figure specs, figures

collect goes through transfer_read.py collect (LTR_FAM=ltumk_uuddg_: data/transfer_read_uuddg.npz). The measure is
transfer_read.measures (median |ln(|V_pred|/|V_true|)| first, V_pred = V/B prediction x exact Born); a cell is the
3-seed median with min and max; per-region: the same median in terciles of the gluon's E_g/sqrt(s_hat) (soft) and
of min Delta R(g, d or d~) (collinear) on the test events (pool_coverage.measures, rows [u, u~, d, d~, g]).
"""
import json
import os
import subprocess
import time
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ["LTR_FAM"] = "ltumk_uuddg_"
import transfer_read as T  # noqa: E402
import pool_coverage as PC  # noqa: E402

P = "uubar_ddbarg_qcdborn_nlo"
KS = (4, 5, 6, 7, 8)
ARMS = ("scrvb", "ftLvb")
SEEDS = (42, 43, 44)
OUT = os.path.join(HERE, "data", "uuddg_read.json")
SPECS = os.path.join(HERE, "data", "uuddg_specs")
FIG = os.path.join(HERE, "figs_uuddg")
LAB = r"$u\bar u\to d\bar d g$, one loop"
NAME = {"scrvb": r"scratch, $V/B$", "ftLvb": "one-loop $2\\to2$\npretrained, $V/B$"}
STY = {"scrvb": {"color": "orange", "marker": "s"}, "ftLvb": {"color": "purple", "marker": "P"}}
REG = {"x_g": r"$E_g/\sqrt{\hat s}$", "dR_g": r"$\min\Delta R(g,q)$"}


def tag(a, k, s):
    return f"ltumk_shstd_{a}{'16k' if k >= 7 else ''}_{P}_d{k}__trial_{s:04d}"


def collect():
    args = [f"{tag(a, k, s)}@{P}" for a in ARMS for k in KS for s in SEEDS]
    # off CC's login nodes the read is a CPU job: the first call submits it and exits non-zero (CCJ_NO_RESULT), a later
    # call reads it; run detached (tools/detach.py), so re-ask every 2 min for up to an hour
    for _ in range(30):
        r = subprocess.run([sys.executable, os.path.join(HERE, "transfer_read.py"), "collect", *args],
                           capture_output=True, text=True)
        print(r.stdout[-2000:] + r.stderr[-2000:], flush=True)
        if r.returncode == 0:
            return
        if "CCJ_NO_RESULT" not in r.stdout + r.stderr and "CCJ_BUSY" not in r.stdout + r.stderr:
            sys.exit("collect failed")
        time.sleep(120)
    sys.exit("collect: no result after an hour")


def terciles(x, ad):
    e = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
    i = np.clip(np.digitize(x, e[1:-1]), 0, 2)
    return [float(np.median(x[i == n])) for n in range(3)], [float(np.median(ad[i == n])) for n in range(3)]


def read():
    z = np.load(T.NPZ)
    cells, recs = {}, {"metric": [], "region": {r: [] for r in REG}}
    for a in ARMS:
        for k in KS:
            m, reg = {}, {r: [] for r in REG}
            for s in SEEDS:
                t = tag(a, k, s)
                if f"{t}/vt" not in z.files:
                    continue
                vt, vp, b = z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"]
                m[s] = T.measures(vt, vp, b)
                km = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))
                ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                for r in REG:
                    reg[r].append(terciles(km[r], ad))
            if not m:
                continue
            c = {key: T.seed_stats([v[key] for v in m.values()]) for key in next(iter(m.values()))}
            c["seeds"] = sorted(m)
            c["raw"] = {s: str(z[f"{tag(a, k, s)}/raw"]) for s in m}
            c["terciles"] = {r: {"x": np.median([v[0] for v in reg[r]], 0).tolist(),
                                 "med_abs_ln": np.median([v[1] for v in reg[r]], 0).tolist()} for r in REG}
            cells[f"{a}/d{k}"] = c
            med = c["med_abs_ln"]
            recs["metric"].append({"arm": a, "x": 10 ** (k / 2), "y": med["median"],
                                   "yerr": [med["median"] - med["min"], med["max"] - med["median"]]})
    comp = {}
    for k in KS:   # ratio > 1: the fine-tune is better; band: the larger of the two cells' seed max/min
        s, f = cells.get(f"scrvb/d{k}"), cells.get(f"ftLvb/d{k}")
        if s and f:
            r = s["med_abs_ln"]["median"] / f["med_abs_ln"]["median"]
            band = max(c["med_abs_ln"]["max"] / c["med_abs_ln"]["min"] for c in (s, f))
            comp[f"d{k}"] = {"scrvb_over_ftLvb": r, "band": band,
                             "verdict": "beyond, for" if r > band else "beyond, against" if 1 / r > band else "within"}
    json.dump({"src": "analysis/loop_transfer_uudd/uuddg_read.py read", "cells": cells, "comparison": comp},
              open(OUT, "w"), indent=1)
    for k, v in comp.items():
        print(f"{k}: med|ln| scrvb/ftLvb = {v['scrvb_over_ftLvb']:.3g}, band {v['band']:.3g}: {v['verdict']}")
    figures(z, cells, recs)


def figures(z, cells, recs):
    os.makedirs(SPECS, exist_ok=True)
    arms = {a: dict(STY[a], label=NAME[a]) for a in ARMS}
    specs = [{"kind": "metric", "out": os.path.join(FIG, "uuddg_curve"), "records": recs["metric"], "arms": arms,
              "process": LAB, "legend": "lower left", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log",
              "ylabel": T.YLAB}]
    for k in (4, 8):
        runs = {a: tag(a, k, 42) for a in ARMS if f"{tag(a, k, 42)}/vt" in z.files}
        if not runs:
            continue
        d = {a: np.log(np.abs(z[f"{t}/vp"]) / np.abs(z[f"{t}/vt"])) for a, t in runs.items()}
        e = np.linspace(min(v.min() for v in d.values()), max(v.max() for v in d.values()), 61)
        eps = np.logspace(-4, np.log10(max(np.abs(v).max() for v in d.values())), 60)
        specs.append({"kind": "delta", "out": os.path.join(FIG, f"uuddg_delta_d{k}"), "arms": arms, "process": LAB,
                      "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)",
                      "records": [{"arm": a, "edges": e.tolist(), "counts": np.histogram(v, e)[0].tolist(),
                                   "eps": eps.tolist(), "exceed": [float(np.mean(np.abs(v) > x)) for x in eps],
                                   "med_abs": float(np.median(np.abs(v)))} for a, v in d.items()]})
        km = {a: PC.measures(z[f"{t}/mom"].reshape(len(d[a]), -1)) for a, t in runs.items()}
        for key, xl in (("x_g", REG["x_g"]), ("dR_g", REG["dR_g"])):
            x0 = next(iter(km.values()))[key]
            e = np.quantile(x0, np.linspace(0, 1, 31)) if key == "x_g" else np.linspace(x0.min(), x0.max(), 31)
            specs.append({"kind": "truepred", "out": os.path.join(FIG, f"uuddg_kin_{key}_d{k}"), "arms": arms,
                          "process": LAB, "xlabel": xl, "ylabel": r"$\sum|V|$ per bin",
                          "ratio_label": "pred/true",
                          "records": [{"arm": a, "edges": e.tolist(),
                                       "pred": np.histogram(km[a][key], e, weights=np.abs(z[f"{t}/vp"]))[0].tolist(),
                                       "truth": np.histogram(km[a][key], e, weights=np.abs(z[f"{t}/vt"]))[0].tolist()}
                                      for a, t in runs.items()]})
        for r, xl in REG.items():
            specs.append({"kind": "metric", "out": os.path.join(FIG, f"uuddg_region_{r}_d{k}"), "arms": arms,
                          "process": LAB, "xlabel": xl, "ylabel": T.YLAB, "yscale": "log",
                          "xscale": "log" if r == "x_g" else "linear", "legend": "upper left",
                          "records": [{"arm": a, "x": x, "y": y} for a in ARMS if f"{a}/d{k}" in cells
                                      for x, y in zip(*cells[f"{a}/d{k}"]["terciles"][r].values())]})
            ys = [d["y"] for d in specs[-1]["records"]]   # headroom above the points for the legend and process label
            sp = max(max(ys) / min(ys), 1.5)   # room below the points for the process label, above for the legend
            specs[-1].update(ylim=[min(ys) / sp ** 0.6, max(ys) * sp ** 1.3], process_loc="lower right")
    for s in specs:
        f = os.path.join(SPECS, os.path.basename(s["out"]) + ".json")
        json.dump(s, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    {"collect": collect, "read": read}[sys.argv[1]]()
