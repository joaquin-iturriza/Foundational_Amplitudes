"""Kinematics for the transfer study in a relative measure (plan entry transfer_relmeasure, D613/D614): for the twelve
transfer_all probes, scratch against fine-tuned at D_train = 10^2 and 10^4, the test events' true and predicted |M|^2
with their momenta, read from tools/eval_delta.py's preds_test.npz (pool_row into the probe's test pool: the pool whose
|M|^2 at pool_row is the saved truth on every event, as ladder_nlo_hists.py finds it).

    python analysis/transfer/relmeasure_kin.py collect   # site reads (CC as a CPU job: call again to read) -> data/relmeasure_kin.npz
(plot: the next step, figs/relm_kin_<probe>: true against predicted log10|M|^2, sqrt(s_hat), cos(theta*), and the
median |ln(pred/true)| in ten equal-count bins of each)
"""
import base64, io, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis")); sys.path.insert(0, HERE)
NPZ = os.path.join(HERE, "data", "relmeasure_kin.npz")
KS = (4, 8)

REMOTE = r'''
import base64, glob, io, json, os, sys
import numpy as np
out, pools = {}, {}
for arg in sys.argv[1:]:
    t, probe = arg.split("@")
    d = next((os.path.join(os.environ["SCRATCH"], r, t) for r in ("zz_delta_relm", "zz_delta", "zz_delta_cpu")
              if os.path.exists(os.path.join(os.environ["SCRATCH"], r, t, "preds_test.npz"))), None)
    if d is None:
        continue
    z = np.load(os.path.join(d, "preds_test.npz"))
    tr, pr, row = z["raw_truth"].ravel(), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    hit = None
    for f in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], "**", probe + "_*test*amplitudes.npy"), recursive=True)):
        a = np.load(f, mmap_mode="r")
        if a.shape[0] > row.max() and np.allclose(a[row, -1], tr, rtol=1e-6, atol=0):
            hit = f; break
    if hit and hit not in pools:
        a = np.load(hit)
        pools[hit] = [list(a.shape), base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()]
    b = io.BytesIO(); np.savez_compressed(b, true=tr, pred=pr, row=row)
    out[t] = {"pool": hit, "arrays": base64.b64encode(b.getvalue()).decode()}
print("RELMKIN " + json.dumps({"runs": out, "pools": pools}))
'''


def collect():
    from common.readers import site_python
    import transfer_relmeasure as T
    want = {}
    for (g, p, a, k), _ in T.CELLS.items():
        if g != "transfer" or k not in KS:
            continue
        b = T.best(T.scr_names(p, k) if a == "scratch" else T.ft_names(p, k))
        if b:
            for s in (b[1], b[1] + "_002"):
                want[f"{s}__trial_{b[2]:04d}"] = p
    have, pools, where = {}, {}, {}
    for site in ("ccin2p3", "jeanzay"):
        ask = sorted(set(want) - set(where))
        if not ask:
            break
        got = site_python(REMOTE, [f"{t}@{want[t]}" for t in ask], "RELMKIN", site=site)
        for f, (shape, s) in got["pools"].items():
            pools[os.path.basename(f)] = np.frombuffer(base64.b64decode(s), np.float64).reshape(shape)
        for t, rec in got["runs"].items():
            z = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
            for k in z.files:
                have[f"{t}/{k}"] = z[k]
            have[f"{t}/pool"] = np.array(os.path.basename(rec["pool"]) if rec["pool"] else "")
            where[t] = site
        print(f"{site}: {len(got['runs'])} of {len(ask)} asked")
    for f, a in pools.items():
        have[f"pool/{f}"] = a
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, **have)


if __name__ == "__main__":
    {"collect": collect}[sys.argv[1]]()
