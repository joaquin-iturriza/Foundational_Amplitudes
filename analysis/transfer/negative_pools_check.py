"""After the D111 correction (tools/unshift_pools.py: stored - delta*Born*f), how many events of each corrected one-loop
pool carry |M|^2 <= 0, how many did before (the shifted column, rebuilt from the Born sidecar), and whether those are
MadLoop's own finite part: c0 = target/(Born f) per row, and on the 200 check rows MadLoop's re-evaluated c0 and
value against the stored one. Also the share of <= 0 events in one-loop pools never shifted (catalog_v3), as reference.
    python analysis/transfer/negative_pools_check.py [--out $SCRATCH/zz_unshift/negcheck.jsonl]
Reads every $SCRATCH/zz_unshift/manifest_*.jsonl on the site it runs on."""
import argparse, glob, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import nlo_conventions as C
import unshift_pools as U
from nlo_virtual_pipeline import born_path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "zz_unshift", "negcheck.jsonl"))
a = ap.parse_args()
wd = os.path.join(os.environ["SCRATCH"], "zz_unshift")
recs = {}
for f in sorted(glob.glob(os.path.join(wd, "manifest_*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        recs[r["pool"]] = r          # the last record of a pool wins (a retried part)
ent = {}                             # process -> its recipe's prefactor and alpha_s(mZ), as the correction read them


def _meta(pool):
    r = json.load(open(pool + ".recipe.json"))
    return bool(r.get("alphas_prefactor")), float(r.get("alphas_mz", 0.118))


out, tot = [], dict(pools=0, rows=0, le0_now=0, le0_before=0, check_neg=0, check_neg_bad=0)
for pool, r in sorted(recs.items()):
    if r.get("status") != "corrected" or not os.path.exists(pool) or not os.path.exists(born_path(pool)):
        continue
    d = np.load(pool, mmap_mode="r")
    y = np.asarray(d[:, -1], dtype=np.float64)
    born = np.load(born_path(pool))
    pre, amz = _meta(pool)
    p = np.asarray(d[:, :8], dtype=np.float64).reshape(-1, 2, 4).sum(1)
    s = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)
    f = U._factor(np.sqrt(s), pre, amz)
    add = C.CF * (3.0 * np.log(s / r["m"] ** 2) + 5.0) * born * f
    c0 = y / (born * f)
    q = {"pool": pool, "process": r["process"], "m": r["m"], "n": int(y.size), "le0_now": int((y <= 0).sum()),
         "le0_before": int((y + add <= 0).sum()), "born_le0": int((born <= 0).sum()),
         "c0_q05_50_95": [float(v) for v in np.quantile(c0, [0.05, 0.5, 0.95])], "c0_neg_frac": float((c0 < 0).mean())}
    tag = os.path.join(wd, os.path.basename(pool)[:-len(".npy")] + ".check.npz")
    if os.path.exists(tag):
        z = np.load(tag)
        neg = z["stored"] <= 0
        rel = np.abs(z["value"] - z["stored"]) / np.maximum(np.abs(z["stored"]), 1e-300)
        rc0 = np.abs(c0[z["idx"]] - z["c0"]) / np.maximum(np.abs(z["c0"]), 1e-300)
        q.update(check_n=int(z["idx"].size), check_neg=int(neg.sum()),
                 check_neg_max_rel=float(rel[neg].max()) if neg.any() else None,
                 check_c0_max_rel=float(rc0.max()), check_madloop_c0_neg=int((z["c0"] < 0).sum()))
        tot["check_neg"] += q["check_neg"]
        tot["check_neg_bad"] += int((rel[neg] > U.TOL).sum())
    out.append(q)
    tot["pools"] += 1; tot["rows"] += q["n"]; tot["le0_now"] += q["le0_now"]; tot["le0_before"] += q["le0_before"]
with open(a.out, "w") as fh:
    for q in out:
        fh.write(json.dumps(q) + "\n")
neg = [q for q in out if q["le0_now"]]
print(f"NEGCHECK corrected pools {tot['pools']}, rows {tot['rows']}; <=0 now {tot['le0_now']} in {len(neg)} pools, "
      f"<=0 before the correction {tot['le0_before']}; check rows with stored <=0: {tot['check_neg']}, "
      f"of them off MadLoop's re-evaluation by >{U.TOL}: {tot['check_neg_bad']}")
for q in sorted(neg, key=lambda q: -q["le0_now"] / q["n"]):
    print("NEG " + json.dumps({k: q.get(k) for k in ("process", "pool", "m", "n", "le0_now", "le0_before", "born_le0",
                                                      "c0_q05_50_95", "check_neg", "check_neg_max_rel",
                                                      "check_c0_max_rel", "check_madloop_c0_neg")}))

# reference: one-loop pools never shifted (catalog_v3, stored as MadLoop's own finite part from the start)
import mg5_pipeline_final as mg
import nlo_virtual_pipeline as nv
from analysis.common.readers import find_pool
n3 = r3 = z3 = 0
for name, cfg in mg.PROCESSES.items():
    vb = cfg.get("virt_base")
    if cfg.get("kind") != "virt" or not nv.VIRT_PROCESSES.get(vb, {}).get("_v3"):
        continue
    pth = find_pool(name, role="val")
    if pth is None:
        continue
    y = np.load(pth, mmap_mode="r")[:, -1]
    n3 += 1; r3 += y.size; k = int((y <= 0).sum()); z3 += k
    if k:
        print(f"V3NEG {name} {k}/{y.size}")
print(f"V3REF catalog_v3 one-loop val pools {n3}, rows {r3}, <=0 {z3}")
