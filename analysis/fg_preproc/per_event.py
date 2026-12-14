"""fg_preproc step 2 (Joaquin 2026-12-14, "look into the processes where F_g fails or get no significant gain and explain
why"): per-event reads of the catalog_v4 F_g / F_R pair on the probes where F_g loses, and controls where it wins.

    python analysis/fg_preproc/per_event.py fetch      a login read on Jean Zay (both runs' catcase_read npz) -> data/per_event.json
    python analysis/fg_preproc/per_event.py selftest

Per probe and arm, from the read's own npz (tools/zero_shot_parent.py: t the true and q the predicted ln|M|^2, logF the
arm's ln F per event, pool and pool_row the scored events' rows): T = t - logF (the arm's true target) and
That = q - logF (the network's prediction of it), on the same events in both arms (pool rows checked equal), with
ln s_hat from the pool row's beam momenta. Every event the read scored is kept.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]
OUT = os.path.join(HERE, "data", "per_event.json")
RUNS = {"g": "runs/fgpre_v4_targetFg_T16770_s42", "R": "runs/fgpre_v4_targetR_T16770_s42"}

# (axis, probe): F_g's worst of each losing group (pair_fgpre_v4_summary.json rows, log10(m_g/m_R) > 0.21) and controls
PROBES = [("H5", "v4_gg_zh_loop"), ("HD5", "hd_gg_zh_loop"),                       # held-out loop-induced
          ("H2p5", "v4_us_acdgh"), ("H2p5", "v4_udx_dxguzz"), ("H2p5", "v4_uux_addxgz"),
          ("H2p5", "v4_ucx_dggsxz"),                                                # 2->5 with gluons, F_g loses
          ("H2p5", "v4_epem_aaavmvmx"), ("H2p5", "v4_epem_ccxgvevex"),             # 2->5, F_g wins
          ("DAN", "dc_gs_swpwm"), ("H2", "v4_uux_gzzz"), ("H2", "v4_ucx_cxghu"),   # gluons inside the trained span
          ("DAN", "dc_ssx_gddx"), ("DAN", "dc_ddx_zzz")]                            # outside; Joaquin's ZZZ

REMOTE = r'''
import json, os, sys
import numpy as np
runs, probes = json.loads(sys.argv[1]), json.loads(sys.argv[2])
out = {}
for ax, p in probes:
    rec = {}
    for arm, run in runs.items():
        f = os.path.join(os.environ["SCRATCH"], "zz_catcase_read_" + run.replace("/", "_"), ax, p + ".npz")
        with np.load(f) as z:
            t, q, lf = (z[k].astype(np.float64) for k in ("t", "q", "logF"))
            rows, pool = z["pool_row"].astype(np.int64), str(z["pool"])
        rec[arm] = {"T": (t - lf).tolist(), "That": (q - lf).tolist(), "lnM2": t.tolist(), "rows": rows.tolist(), "pool": pool}
    assert rec["g"]["rows"] == rec["R"]["rows"] and len(rec["g"]["rows"]) == len(rec["g"]["T"]), (ax, p)
    a = np.load(rec["g"]["pool"], mmap_mode="r")
    P = np.asarray(a[rec["g"]["rows"], :8], np.float64).reshape(-1, 2, 4).sum(1)
    rec["ln_shat"] = np.log(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)).tolist()
    for arm in runs:
        del rec[arm]["rows"]
    out[f"{ax}/{p}"] = rec
print("PEREVENT " + json.dumps(out))
'''


def fetch(a):
    from analysis.common.readers import site_python
    import subprocess
    r = site_python(REMOTE, [f"'{json.dumps(RUNS)}'", f"'{json.dumps(PROBES)}'"], "PEREVENT", site="jeanzay", job=False,
                    timeout=60)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"runs": RUNS, "commit": commit, "probes": r}, open(OUT, "w"))
    for k, v in r.items():
        print(k, len(v["ln_shat"]), "med|e| g %.3f R %.3f" % tuple(
            np.median(np.abs(np.subtract(v[x]["That"], v[x]["T"]))) for x in ("g", "R")))


def selftest():
    # T - That is ln|M|^2_true - ln|M|^2_pred whatever logF is: the read's m is recovered from the per-event file
    t, q, lf = np.array([1.0, 2.0]), np.array([1.5, 1.0]), np.array([3.0, -1.0])
    assert np.allclose((q - lf) - (t - lf), q - t)
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "selftest"])
    a = ap.parse_args()
    fetch(a) if a.cmd == "fetch" else selftest()
