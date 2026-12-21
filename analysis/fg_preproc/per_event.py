"""fg_preproc step 2 (Joaquin 2026-12-14, "look into the processes where F_g fails or get no significant gain and explain
why"): per-event reads of the catalog_v4 F_g / F_R pair on the probes where F_g loses, and controls where it wins.

    python analysis/fg_preproc/per_event.py fetch      a login read on Jean Zay (both runs' catcase_read npz) -> data/per_event.json
    python analysis/fg_preproc/per_event.py fetch --single-flow --chunk K/N   the same on chunk K of N of the held-out
                                                   probes with quark beams and colourless finals (pair_why.single_flow),
                                                   merged into data/per_event.json (each chunk a login read under a minute)
    python analysis/fg_preproc/per_event.py logf       [3j] a login read on Jean Zay: per window/cut probe (__E20, __c30), the
                                                   run's own stored factor (-logF = ln F) and target t, both arms ->
                                                   data/logf_check.json; checked against fg_levels' T and interference.py's lnFg
    python analysis/fg_preproc/per_event.py selftest

Per probe and arm, from the read's own npz (tools/zero_shot_parent.py: t and q are ln(|M|^2 F_store) with logF its
stored factor, so t - logF and q - logF are the true and predicted ln|M|^2), on the same events in both arms (pool rows
checked equal, and t - logF checked against the pool rows' own |M|^2), ln s_hat from the beam momenta. Every event the
read scored is kept. (The per-process split of ln F_g - ln F_R is fails.py factors.)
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
          ("DAN", "dc_ssx_gddx"), ("DAN", "dc_ddx_zzz"),                            # outside; Joaquin's ZZZ
          # single colour flow (no coloured final state), for interference.py's C and I on the same pool rows: the
          # three such tree probes F_g loses beyond the seed band, the other ZZZ, and wins and draws beside them
          ("H1", "v4_uux_wpwm"), ("DAN", "dc_dux_wpwmwm"), ("H2", "v4_ddx_aahz"),
          ("DAN", "dc_uux_zzz"), ("DAN", "dc_ssx_zzz"), ("DAN", "dc_ccx_zzz"),
          ("DAN", "dc_udx_wpwpwm"), ("DAN", "dc_ssx_wpemvex"), ("H2", "v4_ddx_wpwmzz"), ("DAN", "dc_ccx_zhh")]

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
            rec[arm] = {"true": t - lf, "pred": q - lf, "rows": z["pool_row"].astype(np.int64), "pool": str(z["pool"])}
    assert (rec["g"]["rows"] == rec["R"]["rows"]).all() and rec["g"]["pool"] == rec["R"]["pool"], (ax, p)
    assert np.allclose(rec["g"]["true"], rec["R"]["true"], atol=1e-3), (ax, p)
    a = np.load(rec["g"]["pool"], mmap_mode="r")
    rows = np.asarray(a[rec["g"]["rows"]], np.float64)
    lm = np.log(np.abs(rows[:, -1]))
    assert np.allclose(lm, rec["g"]["true"], atol=2e-3), (ax, p, float(np.abs(lm - rec["g"]["true"]).max()))
    P = rows[:, :8].reshape(-1, 2, 4).sum(1)
    out[f"{ax}/{p}"] = {"lnM2": lm.tolist(), "pred_g": rec["g"]["pred"].tolist(), "pred_R": rec["R"]["pred"].tolist(),
                        "ln_shat": np.log(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)).tolist(), "pool": rec["g"]["pool"],
                        "rows": rec["g"]["rows"].tolist()}
print("PEREVENT " + json.dumps(out))
'''


def fetch(a):
    from analysis.common.readers import site_python
    import subprocess
    probes = PROBES
    if a.single_flow:
        from pair_why import single_flow
        k, n = (int(x) for x in a.chunk.split("/"))
        probes = [list(x) for x in single_flow()[k::n]]
    r = site_python(REMOTE, [f"'{json.dumps(x)}'" for x in (RUNS, probes)], "PEREVENT", site="jeanzay", job=False,
                    timeout=60)   # a login read under a minute (D544): the npz and their pool rows
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    old = json.load(open(OUT)) if os.path.exists(OUT) else {"probes": {}}
    assert old.get("runs", RUNS) == RUNS
    json.dump({"runs": RUNS, "commit": commit, "probes": {**old["probes"], **r}}, open(OUT, "w"))   # merged by probe
    for k, v in r.items():
        print(k, len(v["ln_shat"]), "med|e| g %.3f R %.3f" % tuple(
            np.median(np.abs(np.subtract(v["pred_" + x], v["lnM2"]))) for x in ("g", "R")))


LOGF = r'''
import json, os, sys
import numpy as np
runs, probes, full = json.loads(sys.argv[1]), json.loads(sys.argv[2]), set(json.loads(sys.argv[3]))
Q = [0.16, 0.5, 0.84]
out = {}
for ax, p in probes:
    rec = {}
    for arm, run in runs.items():
        f = os.path.join(os.environ["SCRATCH"], "zz_catcase_read_" + run.replace("/", "_"), ax, p + ".npz")
        with np.load(f) as z:
            t, lf, rows = z["t"].astype(np.float64), z["logF"].astype(np.float64), z["pool_row"].astype(np.int64)
        rec[arm] = {"n": int(len(t)), "T": np.quantile(t, Q).round(4).tolist(), "lnF": np.quantile(-lf, Q).round(4).tolist()}
        if p in full:
            rec[arm].update({"rows": rows.tolist(), "lnF_ev": (-lf).round(4).tolist()})
    out[f"{ax}/{p}"] = rec
print("LOGFCHK " + json.dumps(out))
'''


def logf(a):
    """[3j]: does the F of a window/cut probe in fg_levels / interference.py (taken from the base process's entry) equal
    the F the run itself used? Per probe and arm, the median target T and ln F from the read's npz, against fg_levels'
    med T (500 other events of the same pool, so equal within sampling) and, where interference.py read the same pool
    rows, row by row against its lnFg / lnFR"""
    from analysis.common.readers import site_python
    import fails as F
    _, S, L = F.load()
    probes = [[x["axis"], x["name"]] for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"] and "__" in x["name"]]
    ctrl = [[x["axis"], x["name"]] for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]
            and "__" not in x["name"] and x["name"].startswith("v4_") and not x["name"].endswith(("_loop", "_nlo"))][:20]
    full = [p for _, p in probes if os.path.exists(os.path.join(HERE, "data", f"interf_read_{p}.json"))]
    out = {}
    for i in range(0, len(probes + ctrl), 20):   # login reads under a minute each (D544)
        out.update(site_python(LOGF, [f"'{json.dumps(x)}'" for x in (RUNS, (probes + ctrl)[i:i + 20], full)], "LOGFCHK",
                               site="jeanzay", job=False, timeout=60))
    json.dump({"runs": RUNS, "probes": out}, open(os.path.join(HERE, "data", "logf_check.json"), "w"))
    analyse_logf()


def analyse_logf():
    import fails as F
    L = F.load()[2]
    d = json.load(open(os.path.join(HERE, "data", "logf_check.json")))["probes"]
    res = {}
    for grp, sel in (("window_cut", lambda k: "__" in k), ("control", lambda k: "__" not in k)):
        for arm, tk, fk in (("g", "T_g", "lnFg"), ("R", "T_R", "lnFR")):
            dif = [d[k][arm]["T"][1] - L[k.split("/")[1]][tk][2] for k in d if sel(k)]
            row = []
            for k in d:
                if sel(k) and "lnF_ev" in d[k][arm]:
                    ii = json.load(open(os.path.join(HERE, "data", f"interf_read_{k.split('/')[1]}.json")))
                    row.append(float(np.max(np.abs(np.asarray(ii[fk], float)[d[k][arm]["rows"]] - np.array(d[k][arm]["lnF_ev"])))))
            res[f"{grp}_{arm}"] = {"n": len(dif), "med_abs_dT": round(float(np.median(np.abs(dif))), 3),
                                  "max_abs_dT": round(float(np.max(np.abs(dif))), 3),
                                  "n_rowwise": len(row), "max_rowwise": round(max(row), 4) if row else None}
            print(json.dumps({"logf": f"{grp}_{arm}", **res[f"{grp}_{arm}"]}))
    return res


def selftest():
    # T - That is ln|M|^2_true - ln|M|^2_pred whatever logF is: the read's m is recovered from the per-event file
    t, q, lf = np.array([1.0, 2.0]), np.array([1.5, 1.0]), np.array([3.0, -1.0])
    assert np.allclose((q - lf) - (t - lf), q - t)
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "logf", "selftest"])
    ap.add_argument("--single-flow", action="store_true")
    ap.add_argument("--chunk", default="0/1")
    a = ap.parse_args()
    {"fetch": fetch, "logf": logf, "selftest": lambda a: selftest()}[a.cmd](a)
