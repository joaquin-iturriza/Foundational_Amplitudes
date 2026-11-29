#!/usr/bin/env python3
"""A one-loop pool's Born sidecar identity record (<pool>.born.npy.json, asserted by experiment._born_of_pool) rewritten
for a sidecar written at generation beside its pool (datagen before 2026-11-12 wrote the sidecar but not the record, so
a regenerated pool kept the record of the pool it replaced). The check before writing: the sidecar has the pool's rows,
every Born is positive, and the spread std ln|V/B| over the pool's rows is printed (a sidecar of another pool pairs
unrelated events: its spread is far above the process's, e.g. b b~ > Z Z 0.27, vb_spread.py).

    python tools/born_record.py <pool.npy> [<pool.npy> ...] [--write]
    python tools/born_record.py --from-npz <born_of_pool npz> <pool.npy> --write

--from-npz: the sidecar itself written from the npz nlo_virtual_pipeline.born_of_pool kept for the pool (every row,
row order), when born_of_pool wrote none because some rows' recomputed virtual missed the stored one by > 1e-6 (MadLoop's
stability rescue on a point; the tree-level Born of the row is unaffected). Written only when the npz's stored column
equals the pool's target column exactly (the rows are this pool's, in order), every row evaluated, the median relative
difference below 1e-10 (same evaluator settings) and at most MAX_UNSTABLE of the rows above 1e-6; then the record as below.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keyed_aug import pool_identity  # noqa: E402

MAX_UNSTABLE = 0.02   # v4_bg_bgg_nlo val/test 2026-11-29 (FA-ccin2p3-f73e4c85): 45 and 67 of 5000 rows, max rel 2.4e-2


def sidecar_from_npz(npz, pool):
    """Write <pool>.born.npy from born_of_pool's npz; returns None when written, else why not."""
    z = np.load(npz)
    v = np.load(pool, mmap_mode="r")[:, -1].astype(float)
    if not np.array_equal(z["idx"], np.arange(len(v))) or not z["rc_ok"].all():
        return "npz does not hold every row of the pool, each evaluated"
    if not np.array_equal(z["stored"], v):
        return "npz stored column is not the pool's target column"
    rel = np.abs(z["value"] - z["stored"]) / np.maximum(np.abs(z["stored"]), 1e-300)
    if np.median(rel) >= 1e-10 or (rel > 1e-6).mean() > MAX_UNSTABLE:
        return f"median rel {np.median(rel):.3g}, {(rel > 1e-6).sum()} rows above 1e-6"
    bp = pool[:-len(".npy")] + ".born.npy"
    tmp = f"{bp}.tmp{os.getpid()}.npy"
    np.save(tmp, z["born"])
    os.replace(tmp, bp)
    print("BORN_FROM_NPZ " + json.dumps({"pool": pool, "npz": npz, "rows_above_1e-6": int((rel > 1e-6).sum()),
                                         "max_rel": float(rel.max())}))
    return None


args = sys.argv[1:]
if "--from-npz" in args:
    i = args.index("--from-npz")
    npz = args[i + 1]
    del args[i:i + 2]
    assert "--write" in args and len([a for a in args if not a.startswith("--")]) == 1, "--from-npz takes one pool and --write"
    why = sidecar_from_npz(npz, next(a for a in args if not a.startswith("--")))
    if why:
        print("BORN_FROM_NPZ " + json.dumps({"npz": npz, "refused": why}))
        sys.exit(1)

for pool in [a for a in args if not a.startswith("--")]:
    bp = pool[:-len(".npy")] + ".born.npy"
    if not os.path.exists(bp):   # a pool without a Born sidecar (a glob over a cache): nothing to record
        print("BORN_RECORD " + json.dumps({"pool": pool, "no_sidecar": True}))
        continue
    v = np.load(pool, mmap_mode="r")[:, -1].astype(float)
    b = np.load(bp).astype(float).ravel()
    bad = f"{len(b)} rows, the pool {len(v)}" if len(b) != len(v) else "non-positive Born" if not np.all(b > 0) else None
    if bad:  # reported, never written; the other pools are still checked
        print("BORN_RECORD " + json.dumps({"pool": pool, "bad": bad}))
        continue
    old = json.load(open(bp + ".json")) if os.path.exists(bp + ".json") else None
    new = {"pool_identity": pool_identity(pool), "n_rows": int(len(v))}
    print("BORN_RECORD " + json.dumps({"pool": pool, "rows": len(v), "std_ln_vb": float(np.std(np.log(np.abs(v / b)))),
                                       "record_matches": bool(old and list(old["pool_identity"]) == list(new["pool_identity"])),
                                       "record_exists": old is not None}))
    if "--write" in sys.argv:
        tmp = f"{bp}.json.tmp{os.getpid()}"   # atomic: running jobs read the record
        json.dump(new, open(tmp, "w"))
        os.replace(tmp, bp + ".json")
        print("wrote", bp + ".json")
