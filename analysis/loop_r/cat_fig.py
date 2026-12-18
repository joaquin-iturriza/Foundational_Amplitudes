"""Figures of loop_r step 10's catalogue read (analysis/loop_r/data/cat_read_step10.json, cat_read.py on the pair's
eval_delta preds_test.npz, CC CPU job FA-ccin2p3-62c0c22a; pool groups from the readiness record
data/cat_loop_ready_cc.json): two catalogue pretrainings that differ only in the one-loop target, V/B against V/B - U.
    python analysis/loop_r/cat_fig.py     # figs/m10_pools.{png,pdf} and figs/m10_regions.{png,pdf} through tools/plot.py
m10_pools: per one-loop pool trained on V/B in both arms, m = med|ln(|V_pred|/|V_true|)| of the V/B - U arm against the
V/B arm's (log-log, y = x), the U != 0 pools (the tested change) and the U = 0 pools (the same target in both arms: the
pair's noise). m10_regions: the U != 0 pools' test events pooled, m per equal-count bin of y_min and of sqrt(s_hat).
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from analysis.loop_r.cat_read import groups  # noqa: E402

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
        "arms": {"U": {"label": r"pool, $U\neq0$", "color": "blue", "marker": "o"},
                 "U0": {"label": r"pool, $U=0$", "color": "grey", "marker": "s", "open": True}}})
    R = D["regions"]
    rr = []
    for i, key in enumerate(("y_min", "sqrt_shat")):
        e = R[key]["edges"]
        for arm, k in (("vb", "m_a"), ("vbu", "m_b")):
            rr += [{"panel": i, "arm": arm, "x": (e[j] * e[j + 1]) ** 0.5, "y": v} for j, v in enumerate(R[key][k])]
    draw("m10_regions", {
        "kind": "panels", "out": "analysis/loop_r/figs/m10_regions", "records": rr,
        "panels": [{"label": None, "xlabel": r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$", "xscale": "log"},
                   {"label": None, "xlabel": r"$\sqrt{\hat s}$ [GeV]", "xscale": "log"}],
        "ylabel": f"${M}$", "yscale": "log", "xscale": "log",
        "arms": {"vb": {"label": r"trained on $V/B$", "color": "red", "marker": "o"},
                 "vbu": {"label": r"trained on $V/B-U$", "color": "blue", "marker": "s"}}})


if __name__ == "__main__":
    main()
