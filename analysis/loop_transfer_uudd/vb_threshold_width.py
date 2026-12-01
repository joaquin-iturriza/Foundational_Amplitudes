"""loop_transfer_uudd: is the few-percent gap between beta * V/B near the g g -> t t~ threshold and MK's (11/42) pi^2
(vb_threshold.py) the fixed top width? MadLoop keeps the card width WT = 1.4915 in the tree-like top propagators of the
loop diagrams while the loop integrals cannot (tools/nlo_virtual_pipeline.py _zero_top_width). Re-evaluates N rows of
kit_benchmark's threshold pool v4_gg_ttx_nlo__thr_345-431GeV (val, log-beta sampling down to beta = 1e-5) with our
gg_ttbar standalone (born_of_pool, the evaluator that generates the pools) twice, at the card width and with
DECAY 6 zeroed, each in its own process (the f2py module reads the card once); per log-beta bin the median beta * c0.

    python3 analysis/loop_transfer_uudd/vb_threshold_width.py [--cached]
        -> analysis/loop_transfer_uudd/data/vb_threshold_width.json; the last line printed is that JSON.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.common.readers import site_python  # noqa: E402

CACHE = os.path.join(HERE, "data", "vb_threshold_width.json")
N = 1500
PRED = 11 / 42 * 3.141592653589793 ** 2

REMOTE = r'''
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import datagen
pool = os.path.join(datagen.frozen_dir(), "v4_gg_ttx_nlo__thr_345-431GeV_val_amplitudes.npy")
scr = os.environ["SCRATCH"]
one = """
import os, sys; sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import nlo_virtual_pipeline as V, mg5_pipeline_final as mg
# the zero mode patches the card in place: never the shared standalone other jobs read (as neighbour_pools.width_check)
assert sys.argv[1] != "zero" or (os.environ.get("TMPDIR") and os.path.realpath(mg.WORK_DIR).startswith(
    os.path.realpath(os.environ["TMPDIR"]))), "zero mode patches the card: MG5_WORK_DIR must be private (under TMPDIR)"
sa = V.virt_standalone_dir("gg_ttbar"); card = os.path.join(sa, "Cards", "param_card.dat")
import contextlib
ctx = V._zero_top_width(card) if sys.argv[1] == "zero" else contextlib.nullcontext()
with ctx:
    V.born_of_pool("gg_ttbar", sys.argv[2], n_events=int(sys.argv[3]), seed=5, out=sys.argv[4])
"""
out = {}
for mode in ("card", "zero"):
    f = os.path.join(scr, "zz_probe_vbthr_%s_%d.npz" % (mode, os.getpid()))
    r = subprocess.run([sys.executable, "-c", one, mode, pool, str(N), f], capture_output=True, text=True,
                       env=dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib"))
    if r.returncode:
        print("VB_THRESHOLD_WIDTH " + json.dumps({"error": mode, "tail": (r.stdout + r.stderr)[-1500:]})); sys.exit(0)
    z = np.load(f); os.remove(f)
    a = np.load(pool, mmap_mode="r")[z["idx"]]
    p = a[:, :16].reshape(-1, 4, 4); q = p[:, 0] + p[:, 1]
    s = q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1); m2 = p[:, 2, 0] ** 2 - (p[:, 2, 1:] ** 2).sum(1)
    beta = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None)); c0 = z["c0"]
    edges = np.geomspace(1e-5, 1, 11); k = np.digitize(beta, edges) - 1
    out[mode] = {"n": int(len(c0)), "rel_vs_stored_median": float(np.median(np.abs(z["value"] / z["stored"] - 1))),
                 "bins": [{"lo": float(edges[j]), "hi": float(edges[j + 1]), "n": int((k == j).sum()),
                           "median_beta_c0": float(np.median((beta * c0)[k == j])) if (k == j).any() else None}
                          for j in range(10)]}
print("VB_THRESHOLD_WIDTH " + json.dumps(out))
'''


def main():  # dup-ok: the shared site_python cache-or-run boilerplate; the analysis (width at threshold) differs
    if "--cached" in sys.argv and os.path.exists(CACHE):
        st = json.load(open(CACHE))
    else:
        st = site_python("N = %d\n" % N + REMOTE, [], "VB_THRESHOLD_WIDTH", site="ccin2p3", timeout=3000)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(st, open(CACHE, "w"), indent=1)
    if "error" in st:
        sys.exit("vb_threshold_width: %s failed:\n%s" % (st["error"], st["tail"]))
    print("prediction beta * c0 -> (11/42) pi^2 = %.4f" % PRED)
    for mode, v in st.items():
        print("%s width (%d rows; median |V/V_stored - 1| %.2g):" % (mode, v["n"], v["rel_vs_stored_median"]))
        for b in v["bins"]:
            if b["n"]:
                print("   beta %.2g-%.2g  n %5d  median beta*c0 %.4f (/prediction %.4f)" % (
                    b["lo"], b["hi"], b["n"], b["median_beta_c0"], b["median_beta_c0"] / PRED))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
