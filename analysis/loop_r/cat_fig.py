"""Figures of loop_r step 10's catalogue read (analysis/loop_r/data/cat_read_step10.json, cat_read.py on the pair's
eval_delta preds_test.npz, CC CPU job FA-ccin2p3-62c0c22a; pool groups from the readiness record
data/cat_loop_ready_cc.json): two catalogue pretrainings that differ only in the one-loop target, V/B against V/B - U.
    python analysis/loop_r/cat_fig.py     # figs/m10_pools.{png,pdf} and figs/m10_regions.{png,pdf} through tools/plot.py
    python analysis/loop_r/cat_fig.py summary   # the numbers the write-up quotes (JSON)
    python analysis/loop_r/cat_fig.py hists     # figs/m10_delta and figs/m10_tp_<pool> (see hists())
    python analysis/loop_r/cat_fig.py spread    # step 27 (C): the target spreads against x (JSON)
m10_pools: per one-loop pool trained on V/B in both arms, m = med|ln(|V_pred|/|V_true|)| of the V/B - U arm against the
V/B arm's (log-log, y = x), the U != 0 pools (the tested change) and the U = 0 pools (the same target in both arms: the
pair's noise). m10_regions: the U != 0 pools' test events pooled, m per equal-count bin of y_min and of sqrt(s_hat).
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from analysis.loop_r.cat_read import groups, mean_se  # noqa: E402

D = json.load(open(os.path.join(HERE, "data", "cat_read_step10.json")))
SPEC = os.path.join(HERE, "data", "curve_specs")
M = r"\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|"


def draw(name, spec):
    os.makedirs(SPEC, exist_ok=True)
    f = os.path.join(SPEC, name + ".json")
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def main():
    g = groups(json.load(open(os.path.join(HERE, "data", "cat_loop_ready_cc.json"))), set(D["a"]))
    recs = [{"panel": 0, "arm": grp, "x": D["a"][p]["m"], "y": D["b"][p]["m"]} for grp in ("U", "U0") for p in g[grp]]
    assert len([r for r in recs if r["arm"] == "U"]) == D["primary"]["n"], "U pools differ from the read's"
    draw("m10_pools", {
        "kind": "diag", "out": "analysis/loop_r/figs/m10_pools", "records": recs,
        "panels": [{"label": None}], "ncols": 1, "xscale": "log", "yscale": "log", "diag_label": "equal error",
        "xlabel": f"${M}$\n pretrained on $V/B$", "ylabel": f"${M}$\n pretrained on $V/B-U$",
        "arms": {"U": {"label": r"pool, $U\neq0$", "color": "black", "marker": "D"},
                 "U0": {"label": r"pool, $U=0$", "color": "grey", "marker": "^", "open": True}}})
    R = D["regions"]
    rr = []
    for i, key in enumerate(("y_min", "sqrt_shat")):
        e = R[key]["edges"]
        for arm, k in (("vb", "m_a"), ("vbu", "m_b")):
            rr += [{"panel": i, "arm": arm, "x": (e[j] * e[j + 1]) ** 0.5, "y": v} for j, v in enumerate(R[key][k])]
    draw("m10_regions", {
        "kind": "panels", "out": "analysis/loop_r/figs/m10_regions", "records": rr,
        "panels": [{"label": None, "xlabel": r"$y_{\min}=\min_{i<j}|(p_i+p_j)^2|/\hat s$", "xscale": "log"},
                   {"label": None, "xlabel": r"$\sqrt{\hat s}$ [GeV]", "xscale": "log"}],
        "ylabel": f"${M}$", "yscale": "log", "xscale": "log",
        "arms": {"vb": {"label": r"pretrained on $V/B$", "color": "red", "marker": "o"},
                 "vbu": {"label": r"pretrained on $V/B-U$", "color": "blue", "marker": "s"}}})


def _tail():
    """the pooled |Delta| figure (figs/m10_delta), per arm: the 50th and 90th percentiles of |Delta| over the U pools'
    test events (no cut of ours: the median is the headline measure, the 90th the q10-q90 band's upper end used in
    this study), interpolated in log|Delta| within the bin from the histogram's counts (an estimate: events assumed
    even in log|Delta| inside a bin)"""
    P = json.load(open(os.path.join(HERE, "data", "cat_hists_step10.json")))["pooled"]
    e = np.log(np.asarray(P["abs_edges"]))
    out = {}
    for k in "ab":
        c = np.cumsum(np.asarray(P["abs_" + k], float))
        c = np.concatenate([[0.0], c / c[-1]])
        out[k] = {f"q{q}": float(np.exp(np.interp(q / 100, c, e))) for q in (50, 90)}
    return out


def summary():
    """the U pools' x = ln(m_{V/B-U}/m_{V/B}) split at the median m_{V/B} (where V/B - U gains), the pools worse beyond
    the noise band, the region bins; every number the write-up quotes beyond cat_read.py's primary and trees"""
    from scipy.stats import spearmanr
    g = groups(json.load(open(os.path.join(HERE, "data", "cat_loop_ready_cc.json"))), set(D["a"]))
    U = [p for p in g["U"] if p not in D["not_finite"]]   # as cat_read.main: a non-finite pool is listed apart
    assert len(U) == D["primary"]["n"], "U pools differ from the read's"
    ma, x = np.array([D["a"][p]["m"] for p in U]), np.array([D["x"][p] for p in U])
    med = float(np.median(ma))
    half = {}
    for k, m in (("above", ma > med), ("below", ma <= med)):
        half[k] = {"n": int(m.sum()), "mean_x": float(x[m].mean()), "se": float(x[m].std(ddof=1) / np.sqrt(m.sum()))}
    band = D["primary"]["band"]
    out = {"groups": D["groups"], "not_finite": D["not_finite"], "primary": D["primary"], "trees": D["trees"], "median_m_vb": med, "halves": half,
           "spearman_m_vb_x": float(spearmanr(ma, x).statistic), "median_ratio": float(np.median(np.exp(x))),
           "worse": {p: [D["a"][p]["m"], D["b"][p]["m"]] for p in U if D["x"][p] > band},
           "regions": {k: {"edges": D["regions"][k]["edges"], "m_vb": D["regions"][k]["m_a"],
                           "m_vbu": D["regions"][k]["m_b"]} for k in ("y_min", "sqrt_shat")},
           "n_events": D["regions"]["n_events"], "skipped": D["regions"]["skipped"],
           "n_U0": len(g["U0"]),
           # beside m: x on MSE(ln|V|) per pool, and x on the pools on R in both arms (loop-induced, constant V/B)
           "mse_x": {k: dict(zip(("mean", "se"), mean_se([np.log(D["b"][p]["mse_ln"] / D["a"][p]["mse_ln"])
                                                          for p in g[k] if p not in D["not_finite"]])))
                     for k in ("U", "U0")},
           "R_x": {k: dict(zip(("mean", "se"), mean_se([D["x"][p] for p in g[k] if p not in D["not_finite"]])),
                           n=len(g[k])) for k in ("loop", "const_vb")}, "min_m_vb_U0": min(D["a"][p]["m"] for p in g["U0"]),
           # the true-against-predicted set (hists): per pool x, m_{V/B}, m_{V/B-U}; the U pools inside the band
           "tp": {p: [D["x"][p], D["a"][p]["m"], D["b"][p]["m"]] for p in TP},
           "n_within": int(sum(abs(D["x"][p]) <= band for p in U)),
           "tail": _tail()}
    print(json.dumps(out))   # one line: tools/verify_claims.py reads the last {...} line


# the pools the hists figures show: the 5 worse beyond the noise band and the 5 with the most negative x (hists() checks
# the choice against the read); labels by hand, the pool names carry no LaTeX
TP = {"v4_bbx_az_nlo": r"b\bar b\to\gamma Z", "v4_bbx_aa_nlo": r"b\bar b\to\gamma\gamma",
      "v4_udx_wpz_nlo": r"u\bar d\to W^+Z", "v4_ddx_wpwm_nlo": r"d\bar d\to W^+W^-",
      "v4_bbx_ccx_qcdborn_nlo": r"b\bar b\to c\bar c", "v4_ddx_bbxh_nlo": r"d\bar d\to b\bar bH",
      "v4_uux_abbx_nlo": r"u\bar u\to\gamma b\bar b", "v4_bg_abz_nlo": r"bg\to\gamma bZ",
      "v4_bg_bz_nlo": r"bg\to bZ", "v4_udx_gtapvt_nlo": r"u\bar d\to g\tau^+\nu_\tau"}
ARMS = {"a": {"label": r"pretrained on $V/B$", "color": "red"},
        "b": {"label": r"pretrained on $V/B-U$", "color": "blue"}}


def _tp_local(raw, n=40):
    """true-against-predicted counts of one pool on a grid chosen from its own rows (re-binning job FA-ccin2p3-54ab1c78,
    cat_read.py --hists @2d26772db): every value of both arms' truth and prediction inside (Joaquin 2026-11-16: the
    range the largest of the two; nothing clipped); log bins when all values share a sign, else bins equal in
    asinh(x/c), c = the median |truth| / 10, so the bulk is resolved and the outliers still binned. Returns (tp, the
    x-scale keys of the spec)"""
    v = {k: np.asarray(raw[k], float) for k in ("truth_a", "pred_a", "truth_b", "pred_b")}
    allv = np.concatenate(list(v.values()))
    assert np.isfinite(allv).all(), "a non-finite raw value"
    if (allv > 0).all():
        e = np.logspace(np.log10(allv.min()) - 1e-6, np.log10(allv.max()) + 1e-6, n + 1)
        xs = {"xscale": "log"}
    else:
        c = float(np.median(np.abs(v["truth_a"])) / 10)
        e = c * np.sinh(np.linspace(np.arcsinh(allv.min() / c) - 1e-6, np.arcsinh(allv.max() / c) + 1e-6, n + 1))
        xs = {"xscale": "asinh", "xscale_kw": {"linear_width": c}}
    cnt = lambda x: np.histogram(x, e)[0].tolist()
    t = {"edges": e.tolist(), **{k: cnt(x) for k, x in v.items()}}
    assert all(sum(t[k]) == len(v[k]) for k in v), "a row fell off the grid"
    return t, xs


def hists():
    """figs/m10_delta: |Delta| = |ln(|V_pred|/|V_true|)| of the two arms over the U pools' test events pooled (D42: log x,
    the fraction per unit log10|Delta|); figs/m10_tp_<pool>: true against predicted V/B per pool for the pools in TP
    (data/cat_hists_step10.json, cat_read.py --hists, CC CPU job FA-ccin2p3-aad8bd54)"""
    H = json.load(open(os.path.join(HERE, "data", "cat_hists_step10.json")))
    Hr = json.load(open(os.path.join(HERE, "data", "cat_hists_step10_rows.json")))["per_pool"]   # FA-ccin2p3-54ab1c78
    band = D["primary"]["band"]
    x = {p: D["x"][p] for p in H["pools"] if p not in D["not_finite"]}
    pick = [p for p in x if x[p] > band] + sorted(x, key=x.get)[:5]
    assert sorted(pick) == sorted(TP), "the worse / most-improved pools differ from TP"
    P = H["pooled"]
    assert all(P[f"n_{z}_{k}"] == 0 for z in ("zero", "nonfinite") for k in "ab"), "a |Delta| of 0 or non-finite"
    draw("m10_delta", {"kind": "delta", "abs": True, "out": "analysis/loop_r/figs/m10_delta",
                       "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)",
                       "records": [{"arm": k, "edges": P["abs_edges"], "counts": P["abs_" + k]} for k in "ab"], "arms": ARMS})
    # one ratio axis over the set (cold read 2026-12-18: per-figure ticks could not be compared)
    shared = []
    loc = {p: _tp_local(Hr[p]["raw"]) for p in pick}
    for p in pick:
        t = loc[p][0]
        for k in "ab":
            q, tr = np.asarray(t["pred_" + k], float), np.asarray(t["truth_" + k], float)
            shared.append(np.where(tr > 0, q / np.where(tr > 0, tr, 1), np.nan).tolist())
    for p in pick:
        o = H["per_pool"][p]
        assert all(o[f"n_{z}_{k}"] == 0 for z in ("zero", "nonfinite") for k in "ab"), (p, "a |Delta| of 0 or non-finite")
        draw("m10_delta_" + p, {"kind": "delta", "abs": True, "out": f"analysis/loop_r/figs/m10_delta_{p}",
                                "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)", "process": f"${TP[p]}$",
                                "records": [{"arm": k, "edges": o["abs_edges"], "counts": o["abs_" + k]} for k in "ab"],
                                "arms": ARMS})
        t, xs = loc[p]
        assert o["truth_max_rel_diff"] < 1e-12, "the arms' truths differ"
        draw("m10_tp_" + p, {"kind": "truepred", "out": f"analysis/loop_r/figs/m10_tp_{p}", "xlabel": r"$V/B$",
                             "process": f"${TP[p]}$", "shared_ratios": shared,
                             **xs,
                             "records": [{"arm": k, "edges": t["edges"], "pred": t["pred_" + k], "truth": t["truth_" + k]}
                                         for k in "ab"], "arms": ARMS})


def spread():
    """step 27 (C): per U pool of the step-10 read, IQR(V/B - U)/IQR(V/B) under U_run, 'channel' with and without the
    soft term, and median|U_run|/IQR(V/B) (test rows, data/cat_spread_step27.json: cat_loop_ready.py on the training
    recipe, CC CPU job FA-ccin2p3-7b8bd112), each against x by Spearman; pools without a spread listed"""
    from scipy.stats import spearmanr
    S = json.load(open(os.path.join(HERE, "data", "cat_spread_step27.json")))
    g = groups(json.load(open(os.path.join(HERE, "data", "cat_loop_ready_cc.json"))), set(D["a"]))
    rows, miss = [], []
    for p in g["U"]:
        e = S.get(p)
        if not e or e["status"] != "U":
            miss.append([p, e and e["status"]])
            continue
        v = [x for n, x in e["pools"].items() if "_test_" in n][0]
        rows.append([D["x"][p], v["vbu_iqr"] / v["vb_iqr"], v["vbuch_iqr"] / v["vb_iqr"], v["vbuchns_iqr"] / v["vb_iqr"],
                     v["absU_median"] / v["vb_iqr"]])
    A = np.array(rows)
    out = {"n": len(rows), "missing": miss}
    for j, n in enumerate(("iqr_ratio_run", "iqr_ratio_channel", "iqr_ratio_channel_nosoft", "absU_over_iqr"), 1):
        r = spearmanr(A[:, 0], A[:, j])
        out[n] = {"spearman_x": float(r.statistic), "p": float(r.pvalue), "median": float(np.median(A[:, j]))}
    print(json.dumps(out))


if __name__ == "__main__":
    {"summary": summary, "hists": hists, "spread": spread}.get((sys.argv[1:] or [""])[0], main)()
