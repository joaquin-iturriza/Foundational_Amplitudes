"""Figures of loop_r step 10's catalogue read (analysis/loop_r/data/cat_read_step10.json, cat_read.py on the pair's
eval_delta preds_test.npz, CC CPU job FA-ccin2p3-62c0c22a; pool groups from the readiness record
data/cat_loop_ready_cc.json): two catalogue pretrainings that differ only in the one-loop target, V/B against V/B - U.
    python analysis/loop_r/cat_fig.py     # figs/m10_pools.{png,pdf} and figs/m10_regions.{png,pdf} through tools/plot.py
    python analysis/loop_r/cat_fig.py summary   # the numbers the write-up quotes (JSON)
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
                           n=len(g[k])) for k in ("loop", "const_vb")}, "min_m_vb_U0": min(D["a"][p]["m"] for p in g["U0"])}
    print(json.dumps(out))   # one line: tools/verify_claims.py reads the last {...} line


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["summary"] else main()
