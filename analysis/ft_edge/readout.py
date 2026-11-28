"""Plan ft_edge step 1, the home half: is the fine-tune's lost edge over scratch an artefact of MSE(ln|M|^2)?

Per run of data/cells.json (reread.py on CC brings its per-event test predictions at the best checkpoint), with
r = ln(|M|^2_pred / |M|^2_true) and Delta = e^r - 1:
  med_r      median |r|, the symmetric relative error (Joaquin 2026-11-28: median |Delta| is asymmetric, a 100x
             undershoot gives 0.99, a 100x overshoot 99)
  med_delta  median |Delta| (D627)
  mse        mean r^2 = MSE(ln|M|^2), the measure the cells were first read in (checked against the recorded value)
each on all test events and per region: the events with the 10% largest true |M|^2, the 50% smallest, the 10% of
smallest y_min = min_{i<j finals} s_ij / s_hat (the most singular), and the rest. A cell's edge is the ratio fine-tune /
scratch of a measure (below 1: the fine-tune is better).

    python3 analysis/ft_edge/readout.py collect <set>   # reads the CC job's output (reread.py) -> data/reread_<set>.npz
    python3 analysis/ft_edge/readout.py                 # -> data/readout.json, figs/ft_edge_*
"""
import base64, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA = os.path.join(HERE, "data")


def collect(s, site="ccin2p3", text=None):
    """`text`: the output of an earlier call (a file), else the site is asked (CC: the CPU job's output)."""
    cmd = ["python", "analysis/ft_edge/reread.py", s] + (["--site", site] if site != "ccin2p3" else [])
    job = ["--job"] if site == "ccin2p3" else []
    r = subprocess.run(["site", "--timeout", "3600", "run", *job, "--item", "ft_edge", "--allow-stale", site, "FA",
                        "--", *cmd], capture_output=True, text=True) if text is None else None
    stdout = open(text).read() if text else r.stdout
    line = next((l for l in stdout.splitlines() if l.startswith("FTEDGE ")), None)
    if line is None:
        sys.exit("no FTEDGE line: " + stdout[-400:])
    d, arr, meta = json.loads(line[7:]), {}, {}
    for t, v in d.items():
        meta[t] = {"run_dir": v["run_dir"], "missing": v.get("missing")}
        for sp in ("val", "test"):
            x = v.get(sp)
            if not x:
                continue
            meta[t][sp] = {k: x[k] for k in x if k != "arrays"}
            z = np.load(io.BytesIO(base64.b64decode(x["arrays"])))
            for k in z.files:
                arr[f"{t}/{sp}/{k}"] = z[k]
    np.savez_compressed(os.path.join(DATA, f"reread_{s}_{site}.npz"), _meta=np.array(json.dumps(meta)), **arr)
    print(f"{s}: {sum(1 for m in meta.values() if not m['missing'])} of {len(meta)} runs with predictions")


def measures(r):
    a = np.abs(r)
    return {"med_r": float(np.median(a)), "med_delta": float(np.median(np.abs(np.expm1(r)))),
            "mse": float(np.mean(r ** 2)), "n": int(len(r))}


def regions(lnt, r, ymin):
    hi, lo = np.quantile(lnt, 0.9), np.quantile(lnt, 0.5)
    out = {"all": measures(r), "top10_M2": measures(r[lnt >= hi]), "bottom50_M2": measures(r[lnt <= lo])}
    if ymin is not None and np.isfinite(ymin).mean() > 0.99:   # events not found in a pool (<1%) leave the regions
        q = np.nanquantile(ymin, 0.1)
        out["singular10_ymin"] = measures(r[ymin <= q])
        out["rest"] = measures(r[(ymin > q) & (lnt < hi)])
    return out


def load(s, split="test"):
    import glob
    meta, runs = {}, {}
    for f in sorted(glob.glob(os.path.join(DATA, f"reread_{s}_*.npz"))):
        z = np.load(f)
        for t, m in json.loads(str(z["_meta"])).items():
            if f"{t}/{split}/r" in z.files:
                runs[t] = {k: z[f"{t}/{split}/{k}"] for k in ("lnt", "r", "ymin", "sqrts", "row")
                           if f"{t}/{split}/{k}" in z.files}
            meta[t] = m
    return meta, runs


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:   # collect <set> [<site> [<output file>]]
        collect(*sys.argv[2:5])
        sys.exit()
    out = {}
    for s in ("dsave", "restart", "zng4g"):
        meta, runs = load(s)
        out[s] = {"missing": {t: m["missing"] for t, m in meta.items() if m["missing"]},
                  "cells": {t: regions(v["lnt"], v["r"], v.get("ymin")) for t, v in runs.items()}}
    json.dump(out, open(os.path.join(DATA, "readout.json"), "w"), indent=1)
    for s, o in out.items():
        print(s, len(o["cells"]), "read,", len(o["missing"]), "missing")
