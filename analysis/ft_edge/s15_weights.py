"""ft_edge (D631, "what the weights do across the training"): where in the network the step-15 arms move their weights,
and what lies between the start and the selected weights, on e+e- -> t t~ one loop (V/B), from data/step15r_traj.json.

Panels: the relative distance ||theta_{k,g} - theta_{0,g}|| / ||theta_{0,g}|| of each parameter group g (frame
embedding, blocks 0-7, head) at the end of the warmup (k = 885) and at the last step (k = 8500); the val median along
the straight line theta(alpha) = theta_0 + alpha (theta_best - theta_0) from the start to the checkpoint of lowest
validation loss (trajectory.py interp). Per arm the 3-seed geometric mean with a min-max bar (D254), over the seeds
present (the search pick's seed 42 blew up at step 879: absent from k = 885 on and from the line).
    python3 analysis/ft_edge/s15_weights.py [--claims]  -> data/s15_weights_spec.json, figs/ft_edge_s15_weights
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s15_traj import ARMS, g   # noqa: E402   the same arms, names, colours and markers as fig:ftedge_s15_traj

GROUPS = ["embedding_frames"] + [f"block{i}" for i in range(8)] + ["head"]
GLAB = ["emb."] + [str(i) for i in range(8)] + ["head"]
STEPS = (885, 8500)


def runs_of(d, a):
    pre, idx = ARMS[a][:2]
    return [next(v for k, v in d.items() if k.endswith(pre + i)) for i in idx]


def stat(x):
    x = [v for v in x if v is not None and v > 0]
    return (g(x), min(x), max(x)) if x else None


def main():
    d = json.load(open(os.path.join(HERE, "data", "step15r_traj.json")))
    rec, out = [], {}
    for a in ARMS:
        rs = runs_of(d, a)
        for p, k in enumerate(STEPS):
            for j, grp in enumerate(GROUPS):
                v = stat([s["dist_rel"][grp] for r in rs for s in r["steps"] if s["step"] == k and "dist_rel" in s])
                if v:
                    rec.append({"panel": p, "arm": a, "x": j, "y": v[0], "yerr": [v[0] - v[1], v[2] - v[0]]})
                    out.setdefault(a, {})[f"dist_{grp}_{k}"] = float("%.3g" % v[0])
        rs = [r for r in rs if r["steps"][-1]["step"] == STEPS[-1]]   # the line of a run that blew up is left out
        al = sorted({p["alpha"] for r in rs for p in r.get("interp") or []})
        for x in al:
            v = stat([p["val_med_r"] for r in rs for p in r.get("interp") or [] if p["alpha"] == x])
            if v:
                rec.append({"panel": 2, "arm": a, "x": x, "y": v[0], "yerr": [v[0] - v[1], v[2] - v[0]]})
        line = {x: stat([p["val_med_r"] for r in rs for p in r.get("interp") or [] if p["alpha"] == x]) for x in al}
        line = {x: v[0] for x, v in line.items() if v}
        out.setdefault(a, {})["line_max"] = float("%.3g" % max(line.values()))
        out[a]["line_argmax"] = float("%.2g" % max(line, key=line.get))
        out[a]["line_end"] = float("%.3g" % line[max(line)])
        out[a]["line_start"] = float("%.3g" % line[min(line)])
        out[a]["line_09"] = float("%.3g" % next(v for x, v in line.items() if abs(x - 0.9) < 1e-9))
        out[a]["line_09_over_end"] = float("%.3g" % (out[a]["line_09"] / out[a]["line_end"]))
        out[a]["line_rise"] = float("%.3g" % (max(line.values()) / line[min(line)]))
        rise = [max(p["val_med_r"] for p in r["interp"]) / min(r["interp"], key=lambda p: p["alpha"])["val_med_r"]
                for r in rs if r.get("interp")]   # per seed: the line's highest point over its start
        out[a]["line_rise_seed_max"] = float("%.3g" % max(rise))
        out[a]["line_rise_seed_min"] = float("%.3g" % min(rise))
        out[a]["n_line"] = len(rise)
        for k in STEPS:   # every group's distance, to state ranges
            v = [out[a].get(f"dist_{grp}_{k}") for grp in GROUPS]
            v = [x for x in v if x]
            if v:
                out[a][f"dist_min_{k}"], out[a][f"dist_max_{k}"] = min(v), max(v)
    arms = {a: {"label": lab, "color": c, "marker": m, "ms": 3} for a, (_, _, lab, c, m) in ARMS.items()}
    xt = {"xticks": list(range(len(GROUPS))), "xticklabels": GLAB}
    dl = r"$\|\theta_{k,g}-\theta_{0,g}\|/\|\theta_{0,g}\|$"
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s15_weights", "arms": arms, "records": rec,
            "sharey": False, "ncols": 4, "legend_spare": True,   # one row: the legend's box beside the panels, no blank row
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower right",
            "panels": [{"label": f"$k={STEPS[0]}$ (after the warmup)", "ylabel": dl, "yscale": "log", "xscale": "linear",
                        "ylim": [2e-2, 2e1],   # room above the search pick's line for the panel's label
                        "xlabel": "parameter group $g$ (embedding, block, head)", **xt},
                       {"label": f"$k={STEPS[1]}$ (last step)", "ylabel": dl, "yscale": "log", "xscale": "linear",
                        "ylim": [2e-2, 2e1],   # the same range as k = 885, so the two snapshots compare by eye
                        "xlabel": "parameter group $g$ (embedding, block, head)", **xt},
                       {"label": "", "yscale": "log", "xscale": "linear",
                        "ylabel": r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",   # at theta(alpha): in the caption
                        "xlabel": r"$\alpha$, $\theta(\alpha)=\theta_0+\alpha(\theta_{\rm best}-\theta_0)$"}]}
    if "--claims" not in sys.argv:
        p = os.path.join(HERE, "data", "s15_weights_spec.json")
        json.dump(spec, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
