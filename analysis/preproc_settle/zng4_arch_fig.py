#!/usr/bin/env python3
"""preproc_settle step 20: q qbar -> Z+4g, muP LLoCa against muP L-GATr slim at the bests of the step 18 searches
(D672 b; LLoCa with the diagram encoder on), scored on Suprio's 5e5 test events (uq2 split, bulk_test) by
tools/kit_predict.py (job_kit.sh KIT_SCORE_ONLY): the per-event error Delta = ln(|M|^2_pred/|M|^2_true).

    python analysis/preproc_settle/zng4_arch_fig.py collect   # CPU job on CC (site_python) -> data/zng4_arch_oldbests.json
    python analysis/preproc_settle/zng4_arch_fig.py plot      # -> data/zng4_arch_oldbests.plot.json
    python tools/plot.py analysis/preproc_settle/data/zng4_arch_oldbests.plot.json   # -> figs/zng4_arch_oldbests.{png,pdf}

Figure, 1x2: (a) the distribution of Delta per network (log counts); (b) the fraction of test events with
|Delta| > eps against eps, each network's median |Delta| marked where its curve crosses 1/2."""
import argparse
import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA = os.path.join(HERE, "data", "zng4_arch_oldbests.json")
FIG = os.path.join(HERE, "figs", "zng4_arch_oldbests")
SPEC = os.path.join(HERE, "data", "zng4_arch_oldbests.plot.json")   # drawn by tools/plot.py
# run whose kit_benchmark/predictions.h5 is read: the search's best trial dir, scored in place
RUNS = {"lloca": ("runs/preproc_zngarch_lloca_z4g/trial_2152", "FA-ccin2p3-a5fd10db", "FA-ccin2p3-305f599c"),
        "slim": ("runs/preproc_zngarch_slim_z4g/trial_0623", "FA-ccin2p3-f05bc596", "FA-ccin2p3-565381de")}
LABEL = {"lloca": "LLoCa, diagram encoder on", "slim": "L-GATr slim"}
STYLE = {"lloca": ("vermillion", "o"), "slim": ("blue", "o")}

SITE = r'''
import json, sys
import numpy as np, h5py
sys.path.insert(0, ".")
from tools import kit_hardps as kh
src = kh.h5_path("uq2_zgggg")
out = {}
d = {}
for arg in sys.argv[1:]:
    name, run = arg.split("=")
    with h5py.File(run + "/kit_benchmark/predictions.h5", "r") as P, h5py.File(src, "r") as T:
        keys = [(s, st, k) for s in P for st in P[s] for k in P[s][st]]
        assert len(keys) == 1, keys                      # one block: bulk_test of the uq2 split
        s, st, k = keys[0]
        p, t = P[s][st][k][:], T[s][st][k][:]
        assert p.shape == t.shape, (p.shape, t.shape)
        d[name] = (p - t) * np.log(10.0)                 # log10 in the files -> natural log
        bad = int((~np.isfinite(d[name])).sum())
        d[name] = d[name][np.isfinite(d[name])]          # counted in n_nonfinite; the histogram needs finite edges
        out[name] = {"block": "%s/%s/%s" % (s, st, k), "n": int(len(p)), "n_nonfinite": bad,
                     "run_dir": P.attrs["run_dir"], "med_abs": float(np.median(np.abs(d[name]))),
                     "mse": float(np.mean(d[name] ** 2)), "q16": float(np.quantile(d[name], .16)),
                     "q84": float(np.quantile(d[name], .84)), "median": float(np.median(d[name]))}
lo = min(float(v.min()) for v in d.values()); hi = max(float(v.max()) for v in d.values())
edges = np.linspace(lo, hi, 201)                           # union of both networks' ranges: no event off the frame
eps = np.logspace(np.log10(max(min(float(np.abs(v[v != 0]).min()) for v in d.values()), 1e-9)),
                  np.log10(max(float(np.abs(v).max()) for v in d.values())), 300)
for name, v in d.items():
    out[name]["hist"] = np.histogram(v, edges)[0].tolist()
    a = np.sort(np.abs(v))
    out[name]["exceed"] = (1.0 - np.searchsorted(a, eps, side="right") / len(a)).tolist()
out["edges"] = edges.tolist(); out["eps"] = eps.tolist()
print("ZNG4ARCH " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    out = site_python(SITE, ["%s=%s" % (k, v[0]) for k, v in RUNS.items()], "ZNG4ARCH")
    for k, v in RUNS.items():
        out[k]["trial_run"], out[k]["score_run"] = v[1], v[2]
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    json.dump(out, open(DATA, "w"), indent=1)
    for k in RUNS:
        print(k, {x: out[k][x] for x in ("block", "n", "n_nonfinite", "med_abs", "mse", "median", "q16", "q84")})


def plot():
    """The spec of the figure, drawn by tools/plot.py (kind delta)."""
    d = json.load(open(DATA))
    recs = [{"arm": k, "edges": d["edges"], "counts": d[k]["hist"], "eps": d["eps"], "exceed": d[k]["exceed"],
             "med_abs": d[k]["med_abs"]} for k in RUNS]
    arms = {k: {"label": LABEL[k], "color": STYLE[k][0]} for k in RUNS}
    spec = {"kind": "delta", "out": os.path.relpath(FIG, ROOT), "arms": arms, "records": recs,
            "process": r"$q\bar q\to Z+4g$"}
    json.dump(spec, open(SPEC, "w"))
    print(f"python tools/plot.py {os.path.relpath(SPEC, ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot"])
    {"collect": collect, "plot": plot}[ap.parse_args().cmd]()
