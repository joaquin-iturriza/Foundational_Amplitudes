"""Our own pools of the processes in KIT's two-loop data (plan kit_twoloop_data), read on lxplus: g g -> t t~ and
u u~ -> t t~ one-loop (Born sidecar and virtual) and the loop-induced g g -> H H. Only our data moves (site to here);
KIT's data never leaves this machine.

Per pool (validation role): sqrt(s), the top (or first Higgs) polar angle cos(theta) from t = (p1 - p3)^2, the target
(last column), the Born sidecar (<pool>.born.npy, none for the loop-induced pool) and the per-event alpha_s
(<pool>.alphas.npy when present); up to N_MAX rows.

    .venv-cpu/bin/python analysis/kit_twoloop/ours.py [--cached]   -> backups/kit_2026-12-04/derived/ours_site.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from analysis.common.readers import site_python   # noqa: E402
from checks import KIT                             # noqa: E402

POOLS = ("gg_ttbar_nlo_345-1000GeV", "uubar_ttbar_nlo_362-1000GeV", "v4_gg_hh_loop_250-6000GeV")
CACHE = os.path.join(KIT, "derived", "ours_site.json")

REMOTE = r'''
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
import datagen
N_MAX = 20000
def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
out = {}
for name in sys.argv[1:]:
    pool = os.path.join(datagen.frozen_dir(), "%s_val_amplitudes.npy" % name)
    d = np.load(pool, mmap_mode="r")
    n = min(N_MAX, d.shape[0])
    rows = np.asarray(d[:n], dtype=np.float64)
    p = rows[:, :16].reshape(-1, 4, 4)
    s = mdot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    m2 = mdot(p[:, 2], p[:, 2])
    t = mdot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])
    beta = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None))
    cos = (t - m2 + s / 2) / (s * beta / 2)
    rec = {"n_pool": int(d.shape[0]), "pdg": rows[0, 16:20].tolist(), "mass": float(np.sqrt(np.median(m2))),
           "sqrt_s": np.sqrt(s).tolist(), "cos": cos.tolist(), "target": rows[:, -1].tolist()}
    for side in ("born", "alphas"):
        f = pool[:-4] + "." + side + ".npy"
        if os.path.exists(f):
            rec[side] = np.asarray(np.load(f, mmap_mode="r"), dtype=np.float64).reshape(-1)[:n].tolist()
    out[name] = rec
print("OURS " + json.dumps(out))
'''


def main():   # dup-ok: the cache-or-site_python pattern of pool_targets, other pools and printout
    if "--cached" in sys.argv and os.path.exists(CACHE):
        st = json.load(open(CACHE))
    else:
        st = site_python(REMOTE, list(POOLS), "OURS", site="lxplus", timeout=300)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(st, open(CACHE, "w"))
    for k, v in st.items():
        print(k, "n_pool", v["n_pool"], "read", len(v["target"]), "pdg", v["pdg"], "mass", v["mass"],
              "sidecars", [s for s in ("born", "alphas") if s in v])


if __name__ == "__main__":
    main()
