"""ft_edge step 20 figure (data/h20_read.json, s20_read): at the step-1 checkpoint of the fitted-head and the
parent's-head fine-tunes on the squared error (LPmu, Cmu), the curvature of the full-batch training L_MSE: the top five
eigenvalues of the Hessian H and of its Gauss-Newton part G (Lanczos), the top-5 span's group shares (as s20_read.tv),
the share of the gradient g and of the first update d_1 in that span, and the curvature along g and d_1 beside
lambda_1. Markers: geometric mean over the three seeds, bars the lowest and highest.
    python3 analysis/ft_edge/s20_fig.py   -> data/s20_fig_spec.json, figs/ft_edge_s20_curv.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s20_read as S  # noqa: E402
from s18_read import ARMS as A18  # noqa: E402

NETS = ("LPmu", "Cmu")   # the question's network, then its control on the same body
GROUPS = ("embedding_frames", "block0", "block1", "block2", "block3", "block4", "block5", "block6", "block7", "head_mu")
GLAB = ["e"] + [f"b{i}" for i in range(8)] + [r"$w_\mu$"]
pos = lambda i: 10.0 ** (i / 10)   # evenly spaced categories on the log x axis
gm = lambda v: float(np.exp(np.mean(np.log(v))))


def pt(panel, arm, x, v):
    m = gm(v)
    return {"panel": panel, "arm": arm, "x": x, "y": m, "yerr": [m - min(v), max(v) - m]}


def main():
    runs = json.load(open(os.path.join(HERE, "data", "h20_read.json")))["runs"]
    by = {}
    for r in runs:
        assert "error" not in r, r["run_dir"]
        by.setdefault(S.ARM[os.path.basename(r["run_dir"].rstrip("/"))[6:10]], []).append(r)
    assert set(by) == set(NETS) and all(len(v) == 3 for v in by.values()), {a: len(v) for a, v in by.items()}
    arms, rec = {}, []
    for n in NETS:
        lab, c, m, _ = A18[n]
        lab = lab.replace("; MSE", "").replace("fine-tuned, ", "fine-tuned,\n")
        arms[n] = {"label": lab + r"; $G$", "color": c, "marker": m, "ms": 4}
        arms[n + "H"] = {"label": lab + r"; $H$", "color": c, "marker": m, "ms": 4, "open": True, "line": "--"}
        arms[n + "c"] = dict(arms[n], label=None, line="")   # categories: no connecting line
        arms[n + "Hc"] = dict(arms[n + "H"], label=None, line="")
    dx = {"LPmu": 0.96, "Cmu": 1.04}   # dodge on the log x axis
    for n in NETS:
        rs = by[n]
        for j in range(5):
            rec.append(pt(0, n, pos(j) * dx[n], [r["G"]["lambda"][j] for r in rs]))
            rec.append(pt(0, n + "H", pos(j) * dx[n] ** 2, [r["H"]["lambda"][j] for r in rs]))
        sh = [S.shares(r["G"]) for r in rs]
        for i, k in enumerate(GROUPS):
            rec.append(pt(1, n + "c", pos(i) * dx[n], [s[k] for s in sh]))
        for i, v in enumerate(("g", "d1")):
            rec.append(pt(2, n + "c", pos(3 * i) * dx[n], [r["G"]["top_share"][v] for r in rs]))
            rec.append(pt(3, n + "Hc", pos(3 * i) * dx[n], [r["rq"][v]["rq_H"] for r in rs]))
        rec.append(pt(3, n + "Hc", pos(6) * dx[n], [r["H"]["lambda"][0] for r in rs]))
    # the cold read's item: the prediction the caption rejects, Cmu's lambda_1(G) x (|w_mu| fitted / parent's)^2
    wn = json.load(open(os.path.join(HERE, "data", "s20_read.json")))["summary"]
    pred = [l * (w / wn["Cmu"]["w_mu"][0]) ** 2 for l in [r["G"]["lambda"][0] for r in by["Cmu"]] for w in wn["LPmu"]["w_mu"]]
    arms["pred"] = {"label": "parent's-head $\\lambda_1(G)$\n$\\times(|w_\\mu|/|w_\\mu^{\\rm parent}|)^2$", "color": "black",
                    "marker": "_", "ms": 8, "line": ""}
    rec.append(pt(0, "pred", pos(0), pred))
    cat = lambda labs, step=1: {"xticks": [pos(step * i) for i in range(len(labs))], "xticklabels": labs}
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s20_curv", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "xscale": "log", "xlabel": " ",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": r"eigenvalue $\lambda_j$ of $L_{\rm MSE}$ at $\theta_1$", "yscale": "log",
                        "xlabel": r"index $j$", **cat(["1", "2", "3", "4", "5"])},
                       {"label": "", "ylabel": r"share $s_{\rm group}$ of top-5 span of $G$",
                        "yscale": "log", "yticks": [0.02, 0.05, 0.1, 0.2, 0.5], "xlabel": "parameter group", **cat(GLAB)},
                       {"label": "", "ylabel": r"$|P_5 v|^2/|v|^2$, top-5 span of $G$", "yscale": "log",
                        "xlabel": r"vector $v$", **cat(["$g$", "$d_1$"], 3)},
                       {"label": "", "ylabel": r"$v^{\rm T}Hv/|v|^2$", "yscale": "log", "xlabel": r"vector $v$",
                        **cat(["$g$", "$d_1$", r"$v_1$ of $H$"], 3)}]}
    p = os.path.join(HERE, "data", "s20_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
