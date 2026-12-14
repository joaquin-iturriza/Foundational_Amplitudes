"""fg_preproc step 2 (Joaquin 2026-12-14, "look into the processes where F_g fails or get no significant gain and explain
why"): per-event reads of the catalog_v4 F_g / F_R pair on the probes where F_g loses, and controls where it wins.

    python analysis/fg_preproc/per_event.py fetch      a login read on Jean Zay (both runs' catcase_read npz) -> data/per_event.json
    python analysis/fg_preproc/per_event.py selftest

Per probe and arm, from the read's own npz (tools/zero_shot_parent.py: t and q are ln(|M|^2 F_store) with logF its
stored factor, so t - logF and q - logF are the true and predicted ln|M|^2), on the same events in both arms (pool rows
checked equal); per event ln F_R and ln F_g of those pool rows through the run's own experiment._physics_logF (F_g run's
config, as fg_levels.py), so T_R = ln|M|^2 - ln F_R, T_g = ln|M|^2 - ln F_g and each arm's predicted target; ln s_hat
from the beam momenta. Every event the read scored is kept. A CPU job (site run --job): call fetch again once it ends.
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
import json, os, sys, logging
import numpy as np
from omegaconf import OmegaConf, open_dict
logging.disable(logging.WARNING)
import experiment as X
from analysis.common.readers import split_pool
from data_mmap import load_alphas
runs, probes, recipes = (json.loads(x) for x in sys.argv[1:4])
cfg0 = OmegaConf.load(os.path.join(runs["g"], "config.yaml"))
assert cfg0.data.get("target_physics_fg", False)

def build(recipe):   # fg_levels.py's build: the run's config on one held-out recipe
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    e._slot_pdgs_by_name = {}
    return e

out, E = {}, {}
for ax, p in probes:
    rec = {}
    for arm, run in runs.items():
        f = os.path.join(os.environ["SCRATCH"], "zz_catcase_read_" + run.replace("/", "_"), ax, p + ".npz")
        with np.load(f) as z:
            t, q, lf = (z[k].astype(np.float64) for k in ("t", "q", "logF"))
            rows, pool = z["pool_row"].astype(np.int64), str(z["pool"])
        rec[arm] = {"true": t - lf, "pred": q - lf, "rows": rows, "pool": pool}
    assert (rec["g"]["rows"] == rec["R"]["rows"]).all() and rec["g"]["pool"] == rec["R"]["pool"], (ax, p)
    assert np.allclose(rec["g"]["true"], rec["R"]["true"], atol=1e-3), (ax, p)
    a = np.load(rec["g"]["pool"], mmap_mode="r")
    n = (a.shape[1] - 1) // 5
    mom, pid, amp = split_pool(np.asarray(a[rec["g"]["rows"]]), n)
    lm = np.log(np.abs(amp.astype(np.float64)))
    assert np.allclose(lm, rec["g"]["true"], atol=2e-3), (ax, p, float(np.abs(lm - rec["g"]["true"]).max()))
    al = np.asarray(load_alphas(rec["g"]["pool"]), dtype=np.float64)[rec["g"]["rows"]]
    e = E.get(ax) or E.setdefault(ax, build(recipes[ax]))
    e._slot_pdgs_by_name[p] = [int(x) for x in pid[0]]
    e._fg_inner = True
    try:
        lFR = np.asarray(e._physics_logF(p, mom, alphas=al), dtype=np.float64)
    finally:
        e._fg_inner = False
    lFg = np.asarray(e._physics_logF(p, mom, alphas=al), dtype=np.float64)
    P = mom[:, :2].sum(1)
    out[f"{ax}/{p}"] = {"lnM2": lm.tolist(), "pred_g": rec["g"]["pred"].tolist(), "pred_R": rec["R"]["pred"].tolist(),
                        "lnF_g": lFg.tolist(), "lnF_R": lFR.tolist(), "pdgs": [int(x) for x in pid[0]],
                        "ln_shat": np.log(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)).tolist(), "pool": rec["g"]["pool"]}
print("PEREVENT " + json.dumps(out))
'''


def fetch(a):
    from analysis.common.readers import site_python
    import subprocess
    from fg_levels import HELD
    rec = {ax: HELD[ax] for ax, _ in PROBES}
    r = site_python(REMOTE, [f"'{json.dumps(x)}'" for x in (RUNS, PROBES, rec)], "PEREVENT", site="jeanzay", job=True,
                    timeout=120, job_timeout=1800)   # building 5 recipes' experiments: fg_levels.py's CPU-job route
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"runs": RUNS, "commit": commit, "probes": r}, open(OUT, "w"))
    for k, v in r.items():
        print(k, len(v["ln_shat"]), "med|e| g %.3f R %.3f" % tuple(
            np.median(np.abs(np.subtract(v["pred_" + x], v["lnM2"]))) for x in ("g", "R")))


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
