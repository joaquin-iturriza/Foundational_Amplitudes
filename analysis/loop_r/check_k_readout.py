"""Does a V/B/K run's evaluation give back V/B (the K factor multiplied back, experiment.py:2261)? Compares the
raw_truth of two tools/eval_delta.py outputs, a V/B run and a V/B/K run on the same pool, event by event through
pool_row, for each split both hold. Prints one KREAD line: per split the events matched and max |ln(a/b)|.
Events at either run's target floor are left out and counted: under the sign head the target is abslog, log(max(|x|, s)),
so an event with |x| below the scale s (the pool's 1% quantile of |x|, its own per arm: |V/B| or |V/B/K|) has the floor as
its truth, which is the same standardized value for all of them, not V/B (ccj_2e9779f8e603: the 30 test events off by up
to 0.19 were all such, |V/B| <= 0.089; every event above the 5% quantile matched to 3.5e-7).
    python analysis/loop_r/check_k_readout.py <eval out dir of V/B> <eval out dir of V/B/K>
"""
import json, os, sys
import numpy as np

a_dir, b_dir = sys.argv[1:3]
out = {}
for split in ("test", "val"):
    fa, fb = (os.path.join(d, "preds_%s.npz" % split) for d in (a_dir, b_dir))
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A, B = np.load(fa), np.load(fb)
    def floored(T):   # standardized truth at its minimum: the abslog floor (a positive pool's log has no such pile)
        t = np.asarray(T["truth"]).reshape(len(T["pool_row"]), -1)[:, 0]
        return np.isclose(t, t.min(), rtol=0, atol=1e-5) & (np.isclose(t, t.min(), rtol=0, atol=1e-5).sum() > 1)
    ra = dict(zip(A["pool_row"].tolist(), zip(np.asarray(A["raw_truth"]).ravel(), floored(A))))
    common = [(ra[r][0], t) for r, t, f in zip(B["pool_row"].tolist(), np.asarray(B["raw_truth"]).ravel(), floored(B))
              if r in ra and not (f or ra[r][1])]
    x = np.array(common, float)
    out[split] = {"matched": len(x), "floored_left_out": int(sum(r in ra for r in B["pool_row"].tolist()) - len(x)), "max_abs_ln_ratio": float(np.abs(np.log(np.abs(x[:, 0] / x[:, 1]))).max()),
                  "sign_mismatch": int((np.sign(x[:, 0]) != np.sign(x[:, 1])).sum())}
print("KREAD " + json.dumps(out), flush=True)
ok = bool(out) and all(v["matched"] > 0 and v["max_abs_ln_ratio"] < 1e-6 and v["sign_mismatch"] == 0 for v in out.values())
print("KREAD_OK" if ok else "KREAD_FAIL", flush=True)
sys.exit(0 if ok else 1)
