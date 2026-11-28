"""Plan ft_edge step 1, the site half: per run of data/cells.json, its per-event predictions at the best checkpoint,
joined to the pool events they score, packed small for the home half (readout.py).

Predictions: <run>/sigma_stage/preds_{val,test}.npz (HETEROSC runs: the sigma stage scores the mu head frozen at its
best checkpoint, the run's reported model, D276), else $SCRATCH/zz_delta/<sweep>__<trial>/preds_*.npz
(tools/eval_delta.py). A run with neither is listed as missing. The pool: of the recipe's processes
(config.yaml data.processes_file), the frozen pool of that role whose |M|^2 at pool_row equals the saved truth on every
event (rtol 1e-6); its momenta give the regions. Per event: ln|M|^2_true, r = ln(pred/true), sqrt(s_hat) (the two
incoming), y_min = min over final pairs of s_ij / s_hat, and the final-state particles' count.

    site run --job ccin2p3 FA -- python analysis/ft_edge/reread.py <set> [<set> ...]
        prints FTEDGE <json>: {tag: {run_dir, split: {pool, n, arrays(b64 npz)}} | {missing}}
"""
import base64, glob, io, json, os, sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from analysis.common.readers import split_pool  # noqa: E402


def preds(rd, split):
    for f in (os.path.join(rd, "sigma_stage", f"preds_{split}.npz"),
              os.path.join(os.environ["SCRATCH"], "zz_delta", "__".join(os.path.normpath(rd).split(os.sep)[-2:]),
                           f"preds_{split}.npz")):
        if os.path.exists(f):
            return f
    return None


def candidates(rd, split):
    cfg = yaml.safe_load(open(os.path.join(rd, "config.yaml")))
    pf = str(cfg["data"].get("processes_file") or "").replace("${PROJECT_DIR}", ROOT)
    pf = pf if os.path.isabs(pf) else os.path.join(ROOT, pf)
    names = [p["name"] for p in yaml.safe_load(open(pf))["processes"]] if os.path.exists(pf) else []
    dd = os.environ["DATA_DIR"]
    return sorted({f for n in names for f in glob.glob(os.path.join(dd, "**", f"{n}_*{split}*amplitudes.npy"),
                                                          recursive=True)})


def features(rows):
    n = (rows.shape[1] - 1) // 5
    p, ids, m2 = split_pool(rows, n)
    mink = lambda a: a[..., 0] ** 2 - (a[..., 1:] ** 2).sum(-1)
    s = mink(p[:, 0] + p[:, 1])
    fin = p[:, 2:]
    ij = [(i, j) for i in range(n - 2) for j in range(i + 1, n - 2)]
    sij = np.stack([mink(fin[:, i] + fin[:, j]) for i, j in ij], 1)
    return np.sqrt(np.maximum(s, 0)), (sij / s[:, None]).min(1), n - 2


def one(rd, split):
    f = preds(rd, split)
    if f is None:
        return None
    z = np.load(f)
    t, q, row = z["raw_truth"].ravel().astype(np.float64), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    rec = {"preds": f, "n": int(len(t)), "pool": None}
    arr = {"lnt": np.log(t).astype(np.float32), "r": np.log(q / t).astype(np.float32), "row": row.astype(np.int64)}
    for c in candidates(rd, split):
        a = np.load(c, mmap_mode="r")
        if a.shape[0] > row.max() and np.allclose(a[row, -1], t, rtol=1e-6, atol=0):
            sq, ym, nf = features(np.asarray(a[row]))
            arr["sqrts"], arr["ymin"] = sq.astype(np.float32), ym.astype(np.float32)
            rec["pool"], rec["n_final"] = c, int(nf)
            break
    b = io.BytesIO()
    np.savez_compressed(b, **arr)
    rec["arrays"] = base64.b64encode(b.getvalue()).decode()
    return rec


def tag(c):
    return f"{c['set']}|{c['target']}|{c['D']:g}|{c['arm']}|s{c['seed']}"


if __name__ == "__main__":
    cells = [c for c in json.load(open(os.path.join(ROOT, "analysis", "ft_edge", "data", "cells.json")))
             if c["set"] in sys.argv[1:] and c["site"] == "ccin2p3"]
    out = {}
    for c in cells:
        rd = os.path.join(ROOT, c["run_dir"])
        try:
            r = {s: one(rd, s) for s in ("val", "test")}
            out[tag(c)] = {"run_dir": c["run_dir"], **({"missing": "no predictions"} if not any(r.values()) else r)}
        except Exception as ex:  # a run whose directory or config is gone is listed, never dropped
            out[tag(c)] = {"run_dir": c["run_dir"], "missing": f"{type(ex).__name__}: {ex}"}
        print(tag(c), "missing" in out[tag(c)] and out[tag(c)]["missing"] or "ok", file=sys.stderr, flush=True)
    print("FTEDGE " + json.dumps(out))
