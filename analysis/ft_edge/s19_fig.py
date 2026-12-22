"""ft_edge step 19 figure (data/h19_read.json, s19_read.curv): at the step-1 checkpoint of the fitted-head fine-tune on
the squared error (LPmu), on the NLL (LP), the parent's-head fine-tune (Cmu) and from scratch (Smu), the training
squared error of the standardized mean along theta_1 + alpha d over its value at theta_1 for six directions d (the run's
first update d_1; the replays of the step on fresh mini-batches, on the full-batch gradient, on the full batch at
steps 0 and 1; the steepest descent -g; random directions; all but d_1 rescaled per optimizer kind to |d_1|), then
the squared-error arms' exact |g_full| and the curvature of the MSE line along the per-kind-rescaled -g and d_1 (s19_read.curv).
Lines: geometric mean over the three seeds (mini-batch and random directions: over all seeds and draws), bars the
lowest and highest.
    python3 analysis/ft_edge/s19_fig.py   -> data/s19_fig_spec.json, figs/ft_edge_s19_dirs.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s19_read as S  # noqa: E402
from s18_read import ARMS as A18  # noqa: E402

NETS = ("LPmu", "LP", "Cmu", "Smu")   # the question's network first, then its NLL twin and the two controls
# direction: (legend, colour, marker, keys in h19_read dirs); ordered from the steepest rise to none
DIRS = {"negg": (r"steepest descent $-g$, at $|d_1|$", "vermillion", "v", ("neg_g_scaled",)),
        "both": ("full-batch steps 0 and 1, at $|d_1|$", "purple", "D", ("full_both_scaled",)),
        "full": ("full-batch step 1, at $|d_1|$", "green", "s", ("full_scaled",)),
        "mini": ("fresh mini-batch steps, at $|d_1|$ (8)", "orange", "^", tuple(f"mini{i}_scaled" for i in range(8))),
        "d1": ("the run's own first update $d_1$", "black", "o", ("d1",)),
        "rand": (r"random directions, at $|d_1|$ (4)", "blue", "X", tuple(f"rand{i}_scaled" for i in range(4)))}
SHORT = {"LPmu": "fitted head", "Cmu": "parent's head", "Smu": "from scratch"}
tk = lambda t: {"yticks": t, "yticklabels": ["$%g$" % x for x in t]}
# each label where its lines are not: the descending panels' upper left holds the lines at 1
PAN = {"LPmu": {"loc": "upper left", **tk([1, 3, 10, 30, 100])}, "LP": {"loc": "upper left", **tk([1, 2, 4])},
       "Cmu": {"loc": "lower left", **tk([0.94, 0.96, 0.98, 1.0])}, "Smu": {"loc": "lower left", **tk([0.94, 0.96, 0.98, 1.0])}}
gm = lambda v: float(np.exp(np.mean(np.log(v))))


def main():
    runs = json.load(open(os.path.join(HERE, "data", "h19_read.json")))["runs"]
    by = {}
    for r in runs:
        assert "error" not in r, r["run_dir"]
        by.setdefault(S.ARM[os.path.basename(r["run_dir"].rstrip("/"))[6:10]], []).append(r)
    assert set(by) == set(NETS) and all(len(v) == 3 for v in by.values()), {a: len(v) for a, v in by.items()}
    arms = {d: {"label": lab, "color": c, "marker": m, "ms": 3} for d, (lab, c, m, _) in DIRS.items()}
    off = {d: 1.035 ** (i - (len(DIRS) - 1) / 2) for i, d in enumerate(DIRS)}   # dodge in alpha on the log axis
    rec = []
    for p, net in enumerate(NETS):
        for d, (_, _, _, keys) in DIRS.items():
            for al in (0.25, 0.5, 1.0, 2.0):
                v = [S.ratio(r, k, al) for r in by[net] for k in keys]
                m = gm(v)
                rec.append({"panel": p, "arm": d, "x": al * off[d], "y": m, "yerr": [m - min(v), max(v) - m]})
    # the squared-error networks' |g_full| and curvatures, one category each (LP's g is the NLL's: left out)
    G = S.gnorms()   # the exact |g_full| (the slope along the per-kind-rescaled -g is not |g|: repo-review FIX 2026-12-22)
    cs = {n: [S.curv(r, G[os.path.basename(r["run_dir"].rstrip("/"))]) for r in by[n]] for n in SHORT}
    arms["gnorm"] = {"label": None, "color": "vermillion", "marker": "v", "ms": 3, "line": ""}
    arms["cg"] = {"label": None, "color": "vermillion", "marker": "v", "ms": 3, "line": ""}
    arms["cd1"] = {"label": None, "color": "black", "marker": "o", "ms": 3, "line": ""}
    for j, n in enumerate(SHORT):
        x = 10.0 ** j
        for arm, p, key, dx in (("gnorm", 4, "grad", 1.0), ("cg", 5, "curv_u", 0.8), ("cd1", 5, "curv_d1", 1.25)):
            v = [c[key] for c in cs[n]]
            if p == 5 and n == "Smu":   # unresolved: from scratch the line is linear to the reads' precision (along d_1 the
                continue                # fitted c changes sign over seeds, along -g a cubic term flips it; notes-editor 2026-12-22)
            m = gm(v)
            rec.append({"panel": p, "arm": arm, "x": x * dx, "y": m, "yerr": [m - min(v), max(v) - m]})
    cat = {"xticks": [1, 10, 100], "xticklabels": [SHORT[n] for n in SHORT], "xlabel": " "}   # categories named by their ticks (a blank label keeps their row inside the canvas)
    al = {"xticks": [0.25, 0.5, 1, 2], "xticklabels": ["0.25", "0.5", "1", "2"]}
    yl = r"$L_{\rm MSE}(\theta_1+\alpha d)/L_{\rm MSE}(\theta_1)$"
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s19_dirs", "arms": arms, "records": rec,
            "sharey": False, "ncols": 4, "legend_spare": True, "xscale": "log", "xlabel": r"$\alpha$ in $\theta_1+\alpha d$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower right",
            "panels": [{"label": A18[n][0].replace("; ", ";\n").replace("fine-tuned, head", "fine-tuned,\nhead"), "ylabel": yl, "yscale": "log", **al, **PAN[n]} for n in NETS]
                      + [{"label": "", "ylabel": r"$|g|$ of $L_{\rm MSE}$ at $\theta_1$", "yscale": "log", **cat},
                         {"label": "", "ylabel": r"curvature $\hat u^{\rm T}H\hat u$ of $L_{\rm MSE}$", "yscale": "log", **cat}]}
    p = os.path.join(HERE, "data", "s19_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
