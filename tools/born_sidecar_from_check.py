"""Write a pool's Born sidecar <pool>.born.npy (and its identity record) from the npz of a finished
`nlo_virtual_pipeline.py --born-of` check that refused it only because a few rows' re-evaluated one-loop value differs
from the stored one beyond 1e-6 (MadLoop's stability rescue treats a rare point differently; the Born, a tree, is not
part of that). The Born of every row was computed; what the sidecar needs is that its rows pair with the pool's, which
holds when the stored column is the pool's own bitwise, every row evaluated, the median relative difference is at
the clean pools' level and no row differs by more than RMAX (another event's value differs by orders of magnitude).
E28183 (loop_r step 10): six catalog_v4 one-loop entries, up to 439 of 50000 rows above 1e-6, max 0.024.
    python tools/born_sidecar_from_check.py <pool.npy> <check.npz> [<pool.npy> <check.npz> ...]
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keyed_aug import pool_identity  # noqa: E402

MED_MAX = 1e-9   # the clean pools of the same jobs read a median 1.6e-13 (FA-ccin2p3-9ade06e6)
RMAX = 0.05      # the largest row difference seen in the six refused entries is 0.024


def write(pool, check):
    d = np.load(pool, mmap_mode="r")
    z = np.load(check)
    n = d.shape[0]
    assert np.array_equal(z["idx"], np.arange(n)), f"{check}: not every row of {pool} was evaluated"
    assert z["rc_ok"].all(), f"{check}: {int((~z['rc_ok']).sum())} rows unusable"
    assert np.array_equal(z["stored"], np.asarray(d[:, -1], np.float64)), f"{check}: its stored column is not {pool}'s"
    rel = np.abs(z["value"] - z["stored"]) / np.maximum(np.abs(z["stored"]), 1e-300)
    assert np.median(rel) <= MED_MAX and rel.max() <= RMAX, \
        f"{pool}: median rel {np.median(rel):.3g}, max {rel.max():.3g}: the rows do not pair"
    bp = pool[:-4] + ".born.npy"
    np.save(bp, z["born"])
    rec = {"pool_identity": pool_identity(pool), "n_rows": int(n), "from_check": os.path.abspath(check),
           "n_rel_above_1e-6": int((rel > 1e-6).sum()), "max_rel": float(rel.max())}
    with open(bp + ".json", "w") as fh:
        json.dump(rec, fh)
    print("BORN_SIDECAR " + json.dumps({"pool": os.path.basename(pool), **{k: v for k, v in rec.items() if k != "pool_identity"}}))


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a and len(a) % 2 == 0, __doc__
    for p, c in zip(a[::2], a[1::2]):
        write(p, c)
    print("BORN_SIDECAR_DONE")
