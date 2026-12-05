#!/usr/bin/env python3
"""Read the catalog_case lr searches at the production length (sweeps catcase_<cell>_fullT, plan step 10).

For every observed trial: its lr, the validation curve val_loss_no_reg (the DyHPO objective and checkpoint
selection, CLAUDE.md), the best reading and its step, the last reading, and the isolated upward jumps (spikes: a
reading above both neighbours by more than SPIKE). Trials from sweeps_local/catcase_<cell>_fullT/driver_state.json,
curves from site fetch's tier-0 mirror (plots_0/per_process_metrics.json of the trial, not its sigma stage).

    python3 analysis/catalog_case/lr_search_read.py
writes data/lr_search_read.json and the plot specs data/lr_search_{best,curves}.spec.json (tools/plot.py)."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MIRROR = os.path.expanduser("~/.local/share/ccorch/artifacts/FA")   # site fetch's tier-0 mirror, <run id>/...
CELLS = {"v4_qn": "ours, QN", "v4_pid": "ours, pID", "dan_qn": "Daniel's, QN", "dan_pid": "Daniel's, pID"}
COLORS = {"v4_qn": "blue", "v4_pid": "lightblue", "dan_qn": "red", "dan_pid": "orange"}
SPIKE = 0.05   # in val_loss_no_reg units (NLL); the cells' start-up spread is 0.15-0.21


def window():
    """The searched lr window, read from the cells' sweep configs (training.lr low/high; widened to [c, 27c] by
    0ac86b7a8), the widest over the four cells."""
    import yaml
    lr = [next(s for s in yaml.safe_load(open(f"{ROOT}/sweep/sweep_config_catcase_{c}.yaml"))["search_space"]
               if s["name"] == "training.lr") for c in CELLS]
    return min(float(s["low"]) for s in lr), max(float(s["high"]) for s in lr)


def curve(rid):
    hits = [p for p in glob.glob(f"{MIRROR}/{rid}/**/plots_0/per_process_metrics.json", recursive=True)
            if "sigma_stage" not in p]
    if not hits:
        return None, None
    d = json.load(open(hits[0]))
    return np.asarray(d["val_loss_no_reg"], float), int(d["validate_every_n_steps"])


def read():
    out = []
    for cell in CELLS:
        st = json.load(open(f"{ROOT}/sweeps_local/catcase_{cell}_fullT/driver_state.json"))
        for t in (st["trials"].values() if isinstance(st["trials"], dict) else st["trials"]):
            r = {"cell": cell, "rid": t["rid"], "hp_idx": t["hp_idx"], "lr": t["hp"]["training.lr"],
                 "status": t["status"], "objective": t.get("objective_value")}
            y, every = curve(t["rid"]) if t["status"] == "observed" else (None, None)
            if y is not None:
                i = int(np.argmin(y))
                mid = y[1:-1]
                spikes = np.where((mid - y[:-2] > SPIKE) & (mid - y[2:] > SPIKE))[0] + 1
                r.update(every=every, n_val=len(y), best=float(y[i]), best_step=min((i + 1) * every, t["t_steps"]),
                         last=float(y[-1]), last_minus_best=float(y[-1] - y[i]),
                         spikes=[{"step": int((k + 1) * every), "y": float(y[k]), "jump": float(y[k] - y[k - 1])}
                                 for k in spikes],
                         curve=[float(v) for v in y])
            out.append(r)
    return out


def specs(rows):
    obs = [r for r in rows if "best" in r]
    best = {"kind": "metric", "out": "analysis/catalog_case/figs/lr_search_best",
            "records": [{"arm": r["cell"], "x": r["lr"], "y": r["best"]} for r in obs],
            # a cell with one point is a marker alone (a line in its legend entry would join nothing)
            "arms": {c: dict(label=CELLS[c], color=COLORS[c], **({"line": ""} if n == 1 else {}))
                     for c in CELLS for n in [sum(r["cell"] == c for r in obs)] if n},
            "xlabel": r"$\eta$", "ylabel": r"$\min_t L_{\rm val}(t)$", "xscale": "log",
            # no window band: most of the searched window holds no trial yet (the window goes in the caption)
            "ylim": [min(r["best"] for r in obs) - 0.1, max(r["best"] for r in obs) + 0.1], "legend": "lower right",
            "xticks": [1e-3, 3e-3, 1e-2]}
    lrs = sorted({round(r["lr"], 6) for r in obs})
    shade = ["lightblue", "blue", "darkblue", "purple"]
    cur = {"kind": "panels", "out": "analysis/catalog_case/figs/lr_search_curves", "records": [],
           "panels": [], "xlabel": r"$t$", "ylabel": r"$L_{\rm val}(t)$", "legend_each": True, "sharey": False,
           "legend": "upper right", "panel_loc": "lower left"}
    for c in CELLS:
        rc = [r for r in obs if r["cell"] == c]
        if not rc:
            continue
        cur["panels"].append({"label": CELLS[c], "ylabel": r"$L_{\rm val}(t)$"})
        for r in rc:
            arm = f"$\\eta={r['lr']:.5f}$"
            cur["records"] += [{"panel": len(cur["panels"]) - 1, "arm": arm, "x": (k + 1) * r["every"], "y": v}
                               for k, v in enumerate(r["curve"])]
    cur["arms"] = {f"$\\eta={lr:.5f}$": {"label": f"$\\eta={lr:.5f}$", "color": shade[k % len(shade)], "marker": None}
                   for k, lr in enumerate(lrs)}
    return best, cur


def main():
    rows = read()
    print("searched lr window [%.6g, %.6g] (the caption's; not drawn)" % window())
    os.makedirs(f"{HERE}/data", exist_ok=True)
    json.dump(rows, open(f"{HERE}/data/lr_search_read.json", "w"), indent=1)
    for name, s in zip(("best", "curves"), specs(rows)):
        json.dump(s, open(f"{HERE}/data/lr_search_{name}.spec.json", "w"), indent=1)
    for r in rows:
        extra = (f"best {r['best']:.4f} at step {r['best_step']}, last-best "
                 f"{r['last_minus_best']:+.4f}, spikes {[(s['step'], round(s['jump'], 3)) for s in r['spikes']]}"
                 if "best" in r else "")
        print(f"{r['cell']:8s} lr {r['lr']:.5f} {r['status']:9s} {r['rid']} {extra}")


if __name__ == "__main__":
    main()
