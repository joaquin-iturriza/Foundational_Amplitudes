#!/usr/bin/env python3
"""preproc_settle step 20: q qbar -> Z+4g, muP LLoCa against muP L-GATr slim at the bests of the step 18 searches
(D672 b; LLoCa with the diagram encoder on), scored on Suprio's 5e5 test events (uq2 split, bulk_test) by
tools/kit_predict.py (job_kit.sh KIT_SCORE_ONLY): the per-event error Delta = ln(|M|^2_pred/|M|^2_true).

    python analysis/preproc_settle/zng4_arch_fig.py collect   # CPU job on CC (site_python) -> data/zng4_arch_oldbests.json
    python analysis/preproc_settle/zng4_arch_fig.py plot      # -> figs/zng4_arch_oldbests.{png,pdf}

Figure, 1x2: (a) the distribution of Delta per network (log counts); (b) the fraction of test events with
|Delta| > eps against eps, each network's median |Delta| marked where its curve crosses 1/2."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA = os.path.join(HERE, "data", "zng4_arch_oldbests.json")
FIG = os.path.join(HERE, "figs", "zng4_arch_oldbests")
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
    import plot_style as ps
    ps.use()
    d = json.load(open(DATA))
    edges, eps = np.array(d["edges"]), np.array(d["eps"])
    fig, (a, b) = ps.figure(ncols=2)
    for k in RUNS:
        c, m = STYLE[k]
        a.stairs(d[k]["hist"], edges, color=getattr(ps.C, c))
        b.plot(eps, d[k]["exceed"], color=getattr(ps.C, c), label=LABEL[k])
        b.plot([d[k]["med_abs"]], [0.5], m, color=getattr(ps.C, c))
    a.set_yscale("log")
    a.set_xlabel(r"$\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")
    a.set_ylabel(r"events per bin")
    # P = 0 past the largest |Delta| has no place on a log axis: masked, not drawn as a drop to the frame under the legend
    b.set_xscale("log"); b.set_yscale("log", nonpositive="mask")
    b.set_xlabel(r"$\epsilon$")
    b.set_ylabel(r"$P(|\Delta|>\epsilon)$")
    b.plot([], [], "o", color=ps.C.grey, label=r"$\mathrm{med}\,|\Delta|$ at $P=1/2$")
    ps.legend(b, "lower left")   # one legend: both panels draw the same two networks in the same colours
    ps.process_label(a, r"$q\bar q\to Z+4g$")
    ps.save(fig, FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot"])
    {"collect": collect, "plot": plot}[ap.parse_args().cmd]()
