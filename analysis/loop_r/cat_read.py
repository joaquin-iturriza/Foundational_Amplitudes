"""loop_r step 10's catalogue readout: two catalogue pretrainings that differ only in their one-loop target (arm A: V/B,
arm B: V/B - U), read per pool from tools/eval_delta.py's preds_test.npz of each (the run's own test rows,
data.eval_subsample per pool). CPU, on the site holding the pools (CC):
    python analysis/loop_r/cat_read.py --a <A preds_test.npz> --b <B preds_test.npz> [--ref <R run's preds_test.npz>] \\
        --ready analysis/loop_r/data/cat_loop_ready_cc.json --out analysis/loop_r/data/cat_read.json
    python analysis/loop_r/cat_read.py --a <preds_test.npz> --ready ... --out ...    # one run: m(p) per pool only
Per pool p: m(p) = med|ln(|V_pred|/|V_true|)| over its test rows. raw_pred and raw_truth are each pool's own target in
raw space (V, or V/B with save_predictions' offset U already added back, experiment._raw), and the exact Born is
common to both, so |V_pred|/|V_true| = |raw_pred|/|raw_truth| on every row (no Born needed); MSE(ln|V|) beside.
x(p) = ln(m_B(p)/m_A(p)). Pool groups from the readiness record (cat_loop_ready.py): U (U != 0), U0 (U = 0: the same
target in both arms, so their x spread is the pair's own noise), loop (loop-induced, on R in both), const_vb (on R in
both, D375); every other pool of the preds file is a tree (on R in both).
Primary: mean x over the U pools against 2 SE; noise band = the 95th percentile of |x| over the U0 pools; a U pool is
better (worse) when x < -band (x > +band). Verdict: Better (mean < -2 SE and more better than worse), Mixed (mean <
-2 SE but not more better than worse), Worse (mean > +2 SE), else Level. Trees: mean x against 2 SE.
Regions (when both files carry pool_row): the U pools' test events pooled, 8 equal-count bins of y_min =
min_{i<j} |(p_i+p_j)^2| / s_hat (over every pair of external legs, s_hat = (p_1+p_2)^2) and of sqrt(s_hat), m per bin per
arm; a pool whose rows do not match its test pool file (raw truth against the stored V or V/B, rtol 1e-5) is left out
of the regions and listed.
"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from analysis.common.readers import find_pool  # noqa: E402

GROUPS = ("U", "U0", "loop", "const_vb")


def load(path):
    """{pool: (raw_truth, raw_pred, pool_row or None)} of one preds_test.npz"""
    z = np.load(path)
    names, pid = [str(n) for n in z["names"]], z["process_id"]
    rt, rp = z["raw_truth"].ravel().astype(np.float64), z["raw_pred"].ravel().astype(np.float64)
    row = z["pool_row"] if "pool_row" in z.files else None
    return {names[p]: (rt[pid == p], rp[pid == p], None if row is None else row[pid == p]) for p in np.unique(pid)}


def lnr(d):
    return np.log(np.abs(d[1]) / np.abs(d[0]))


def measures(d):
    r = lnr(d)
    return {"m": float(np.median(np.abs(r))), "mse_ln": float(np.mean(r ** 2)), "n": int(r.size)}


def groups(ready, names):
    bad = sorted(n for n, r in ready.items() if n in names and r["status"] not in ("U", "U0", "loop"))
    assert not bad, f"readiness record not complete (re-run cat_loop_ready.py after the sidecars): {bad[:5]} ({len(bad)})"
    g = {s: sorted(n for n, r in ready.items() if r["status"] == s and n in names) for s in ("U", "U0", "loop")}
    # cat_loop_ready.py --read's rule: V/B constant on every pool read (D375: those stay on R)
    g["const_vb"] = sorted(n for n, r in ready.items() if r["status"] in ("U", "U0") and r["pools"] and n in names
                           and max(v["vb_rel_spread"] for v in r["pools"].values()) < 1e-8)
    for s in ("U", "U0"):
        g[s] = [n for n in g[s] if n not in g["const_vb"]]
    g["tree"] = sorted(set(names) - set(ready))
    return g


def mean_se(x):
    x = np.asarray(x, float)
    return (float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))) if x.size > 1 else (None, None)


def verdict(x_u, band):
    mu, se = mean_se(x_u)
    nb, nw = int((np.asarray(x_u) < -band).sum()), int((np.asarray(x_u) > band).sum())
    v = ("Better" if nb > nw else "Mixed") if mu < -2 * se else "Worse" if mu > 2 * se else "Level"
    return {"mean_x": mu, "se": se, "n": len(x_u), "band": band, "n_better": nb, "n_worse": nw, "verdict": v}


def kin(name, d):
    """(y_min, sqrt(s_hat)) per event of pool `name` at d's pool rows, or None when the rows do not match its test pool"""
    p = find_pool(name, role="test", any_window=True)
    if p is None or d[2] is None:
        return None
    a = np.load(p, mmap_mode="r")
    if a.shape[0] <= int(d[2].max()):
        return None
    rows = np.asarray(a[np.asarray(d[2])], np.float64)
    v = rows[:, -1]
    bp = p[:-4] + ".born.npy"
    cands = [v] + ([v / np.load(bp, mmap_mode="r")[np.asarray(d[2])]] if os.path.exists(bp) else [])
    if not any(np.allclose(d[0], c, rtol=1e-5, atol=0) for c in cands):
        return None
    n = (rows.shape[1] - 1) // 5
    P = rows[:, :4 * n].reshape(-1, n, 4)
    sq = lambda u: u[..., 0] ** 2 - (u[..., 1:] ** 2).sum(-1)
    sh = sq(P[:, 0] + P[:, 1])
    y = np.min([np.abs(sq(P[:, i] + P[:, j])) for i in range(n) for j in range(i + 1, n)], axis=0) / sh
    return y, np.sqrt(sh)


def regions(A, B, pools):
    ks, ra, rb, skipped = [], [], [], []
    for n in pools:
        k = kin(n, A[n])
        if k is None or B[n][2] is None or not np.array_equal(A[n][2], B[n][2]):
            skipped.append(n)
            continue
        ks.append(np.stack(k, 1)); ra.append(lnr(A[n])); rb.append(lnr(B[n]))
    if not ks:
        return {"skipped": skipped}
    k, ra, rb = np.concatenate(ks), np.abs(np.concatenate(ra)), np.abs(np.concatenate(rb))
    out = {"skipped": skipped, "n_events": int(k.shape[0])}
    for j, key in enumerate(("y_min", "sqrt_shat")):
        e = np.quantile(k[:, j], np.linspace(0, 1, 9))
        b = np.clip(np.searchsorted(e, k[:, j], side="right") - 1, 0, 7)
        out[key] = {"edges": e.tolist(), "m_a": [float(np.median(ra[b == i])) for i in range(8)],
                    "m_b": [float(np.median(rb[b == i])) for i in range(8)]}
    return out


def _absedges(*rs, n=40):
    """log-spaced edges over every nonzero finite |Delta| of the arms (D42: |Delta| on a log axis)"""
    v = np.abs(np.concatenate(rs))
    v = v[(v > 0) & np.isfinite(v)]
    return np.logspace(np.log10(v.min()) - 1e-6, np.log10(v.max()) + 1e-6, n + 1)   # padded: rounding drops no end event


def _tp(ta, tb, pa, pb, n=40):
    """true-against-predicted counts of the raw target, each arm's prediction against its own truth rows, on one linear
    grid over every value of the four (Joaquin 2026-11-16: the range the largest of the two; nothing clipped)"""
    allv = np.concatenate([ta, tb, pa, pb])
    allv = allv[np.isfinite(allv)]
    e = np.linspace(allv.min(), allv.max(), n + 1)
    c = lambda x: np.histogram(x[np.isfinite(x)], e)[0].tolist()
    return {"edges": e.tolist(), "truth_a": c(ta), "truth_b": c(tb), "pred_a": c(pa), "pred_b": c(pb)}


def hists(A, B, pools):
    """the pair's |Delta| = |ln(|V_pred|/|V_true|)| histograms and true-against-predicted counts of the raw target
    (V/B on the U pools, both arms: arm B's U is added back by save_predictions), pooled over `pools` and per pool;
    a |Delta| of 0 or not finite is counted apart, never dropped"""
    def one(ns):
        ta, tb = (np.concatenate([X[n][0] for n in ns]) for X in (A, B))
        ra, rb = np.concatenate([lnr(A[n]) for n in ns]), np.concatenate([lnr(B[n]) for n in ns])
        pa, pb = np.concatenate([A[n][1] for n in ns]), np.concatenate([B[n][1] for n in ns])
        e = _absedges(ra, rb)
        o = {"n": int(ta.size), "abs_edges": e.tolist()}
        for k, r in (("a", ra), ("b", rb)):
            ok = np.isfinite(r) & (r != 0)
            o["abs_" + k] = np.histogram(np.abs(r[ok]), e)[0].tolist()
            o[f"n_zero_{k}"], o[f"n_nonfinite_{k}"] = int((r == 0).sum()), int((~np.isfinite(r)).sum())
            assert sum(o["abs_" + k]) + o[f"n_zero_{k}"] + o[f"n_nonfinite_{k}"] == r.size, "a row fell off the edges"
        o["tp"] = _tp(ta, tb, pa, pb)
        # the same test rows in both arms: their truths agree to float rounding (arm B's U added back)
        o["truth_max_rel_diff"] = float(np.max(np.abs(tb - ta) / np.maximum(np.abs(ta), 1e-300)))
        if len(ns) == 1:   # one pool's test rows as they are, so its true-against-predicted grid is chosen locally
            o["raw"] = {"truth_a": ta.tolist(), "pred_a": pa.tolist(), "truth_b": tb.tolist(), "pred_b": pb.tolist()}
        return o
    return {"pooled": one(pools), "per_pool": {n: one([n]) for n in pools}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b"); ap.add_argument("--ref")
    ap.add_argument("--ready", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hists", help="with --b: also write the pair's |Delta| and true-against-predicted histograms "
                    "of the U pools to this JSON and print it on one CAT_HISTS line")
    a = ap.parse_args(argv)
    A = load(a.a)
    g = groups(json.load(open(a.ready)), set(A))
    res = {"src": "analysis/loop_r/cat_read.py " + " ".join(sys.argv[1:] if argv is None else argv),
           "groups": {k: len(v) for k, v in g.items()}, "a": {n: measures(A[n]) for n in A}}
    if a.b:
        B = load(a.b)
        assert set(A) == set(B), f"the two runs read different pools: {sorted(set(A) ^ set(B))[:5]}"
        for n in A:
            assert A[n][0].size == B[n][0].size, f"{n}: {A[n][0].size} test rows in A, {B[n][0].size} in B"
        res["b"] = {n: measures(B[n]) for n in B}
        x = {n: float(np.log(res["b"][n]["m"] / res["a"][n]["m"])) for n in A}
        res["x"] = x
        # a pool whose read is not finite (a NaN or zero output) is listed apart, never folded into the verdict
        res["not_finite"] = sorted(n for n in x if not np.isfinite(x[n]))
        g = {k: [n for n in v if n not in res["not_finite"]] for k, v in g.items()}
        band = float(np.quantile(np.abs([x[n] for n in g["U0"]]), 0.95)) if g["U0"] else None
        assert band is None or np.isfinite(band), band
        res["primary"] = verdict([x[n] for n in g["U"]], band) if band is not None and len(g["U"]) > 1 else None
        res["trees"] = dict(zip(("mean_x", "se"), mean_se([x[n] for n in g["tree"]])), n=len(g["tree"]))
        res["regions"] = regions(A, B, g["U"])
        if a.hists:
            h = {"src": res["src"], "pools": g["U"], **hists(A, B, g["U"])}
            json.dump(h, open(a.hists, "w"))
            print("CAT_HISTS " + json.dumps(h))
    if a.ref:
        R = load(a.ref)
        res["ref"] = {n: measures(R[n]) for n in R}
    json.dump(res, open(a.out, "w"), indent=1)
    print("CAT_READ " + json.dumps({k: res.get(k) for k in ("groups", "primary", "trees", "not_finite")}))
    if not a.b:
        for s in ("U", "U0", "loop", "tree"):
            v = [res["a"][n]["m"] for n in g[s]]
            if v:
                print(f"CAT_READ_M {s} n={len(v)} median m={np.median(v):.4g} range {min(v):.3g}-{max(v):.3g}")
    print("CAT_READ_DONE")


if __name__ == "__main__":
    main()
