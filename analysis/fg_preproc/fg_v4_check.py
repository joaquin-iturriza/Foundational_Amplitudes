"""fg_preproc step 2: can Suprio's F_g (tools/target_fg.py) be built for every process of the catalog_v4 pretraining
(recipes/catalog_v4_train.yaml) and of its held-out read (the catcase_read probe sets of
analysis/catalog_case/data/embed_reach.json, 'ours': H1 H2 H2p5 H5 HD5 H7E H7c, Daniel's held-out), and at what cost?

    python analysis/fg_preproc/fg_v4_check.py fetch     CPU job on CC (call again once it has ended)

Per process, on the first NEV events of its val pool (test where it has no val): target_fg.log_factors timed, the
number of diagrams, whether ln F_g is finite, the 16/50/84% quantiles of T_R = ln|M|^2 - ln F_R and T_g = ln|M|^2 -
ln F_g (the levels the held-out reading compares with the trained neighbours'), or the error it raised. Written to data/fg_v4_check.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "fg_v4_check.json")
SETS = ["H1", "H2", "H2p5", "H5", "HD5", "H7E", "H7c", "DAN"]   # DAN: the set "Daniel's held-out"

REMOTE = r'''
import json, sys, time
import numpy as np, yaml
sys.path.insert(0, "tools")
import target_fg as tf
import mg5_pipeline_final as mg
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas

NEV = int(sys.argv[1])
train = [e["name"] for e in yaml.safe_load(open("recipes/catalog_v4_train.yaml"))["processes"]]
sets = json.load(open("analysis/catalog_case/data/embed_reach.json"))["ours"]["sets"]
probes = sorted({n for s in sys.argv[2].split(",") for n in sets["Daniel's held-out" if s == "DAN" else s]} - set(train))

def one(name):
    pool = find_pool(name, role="val") or find_pool(name, role="test")
    if pool is None:
        return {"error": "no val or test pool"}
    n = len(mg.PROCESSES[name]["pdg_ids"])
    rows = np.asarray(np.load(pool, mmap_mode="r")[:NEV])
    mom, _, amp = split_pool(rows, n)
    a = np.asarray(load_alphas(pool), dtype=np.float64)[:len(rows)]
    t0 = time.time()
    lf = tf.log_factors(name, mom, a)
    dt = time.time() - t0
    proc = tf.load_process(name)
    return {"n_diag": len(proc["diagrams"]), "has_gluon": proc["has_gluon"], "n": len(rows),
            "us_per_event": 1e6 * dt / len(rows), "finite": bool(np.isfinite(lf["F_g"]).all()),
            "fg_minus_fr_med": float(np.median(lf["F_g"] - lf["F_R"])),
            **{k: [float(x) for x in np.quantile(np.log(np.abs(amp)) - lf[f], [0.16, 0.5, 0.84])]
               for k, f in (("T_R", "F_R"), ("T_g", "F_g"))}}

res = {}
for role, names in (("train", train), ("probe", probes)):
    for name in names:
        try:
            r = one(name)
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        r["role"] = role
        res[name] = r
print("FGV4 " + json.dumps(res))
'''


def fetch():
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    res = site_python(REMOTE, ["1000", ",".join(SETS)], "FGV4", job=True, timeout=600, job_timeout=7200)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=0)
    summary(res)


def summary(res):
    import numpy as np
    from collections import Counter
    for role in ("train", "probe"):
        r = {k: v for k, v in res.items() if v["role"] == role}
        err = {k: v["error"] for k, v in r.items() if "error" in v}
        ok = [v for v in r.values() if "error" not in v]
        print(f"{role}: {len(r)} processes, {len(err)} errors, {sum(not v['finite'] for v in ok)} with non-finite F_g")
        if ok:
            us = np.array([v["us_per_event"] for v in ok])
            print(f"  us/event median {np.median(us):.0f}, mean {us.mean():.0f}, max {us.max():.0f}")
        for e, c in Counter(e.split(":")[0] + ":" + e.split(":")[1][:60] for e in err.values()).most_common(10):
            print(f"  {c} x {e}")
        print("  errors:", sorted(err)[:40])


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    elif sys.argv[1:] == ["summary"]:
        summary(json.load(open(OUT)))
    else:
        sys.exit(__doc__)
