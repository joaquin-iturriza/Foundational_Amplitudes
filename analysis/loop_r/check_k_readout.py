"""Does a V/B/K run's evaluation give back V/B (the K factor multiplied back, experiment.py:2261)? Compares the
raw_truth of two tools/eval_delta.py outputs, a V/B run and a V/B/K run on the same pool, event by event through
pool_row, for each split both hold. Prints one KREAD line: per split the events matched and max |ln(a/b)|.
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
    ra = dict(zip(A["pool_row"].tolist(), A["raw_truth"]))
    common = [(ra[r], t) for r, t in zip(B["pool_row"].tolist(), B["raw_truth"]) if r in ra]
    x = np.array(common, float)
    out[split] = {"matched": len(x), "max_abs_ln_ratio": float(np.abs(np.log(np.abs(x[:, 0] / x[:, 1]))).max()),
                  "sign_mismatch": int((np.sign(x[:, 0]) != np.sign(x[:, 1])).sum())}
print("KREAD " + json.dumps(out), flush=True)
ok = bool(out) and all(v["matched"] > 0 and v["max_abs_ln_ratio"] < 1e-6 and v["sign_mismatch"] == 0 for v in out.values())
print("KREAD_OK" if ok else "KREAD_FAIL", flush=True)
sys.exit(0 if ok else 1)
