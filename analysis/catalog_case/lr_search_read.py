#!/usr/bin/env python3
"""Read the catalog_case lr searches at the production length (sweeps catcase_<cell>_fullT, plan step 10).

For every observed trial: its lr, the validation curve val_loss_no_reg (the DyHPO objective and checkpoint
selection, CLAUDE.md), the best reading and its step, the last reading, and the isolated upward jumps (spikes: a
reading above both neighbours by more than SPIKE). Trials from sweeps_local/catcase_<cell>_fullT/driver_state.json,
curves from site fetch's tier-0 mirror (plots_0/per_process_metrics.json of the trial, not its sigma stage).

    python3 analysis/catalog_case/lr_search_read.py
writes data/lr_search_read.json and the plot specs data/lr_search_{best,curves}.spec.json (tools/plot.py).

    python3 analysis/catalog_case/lr_search_read.py --production
reads the four large-width pretrainings of step 8 instead (PRODUCTION: run id -> run dir; curves of the run and of its
sigma stage, the same spike test), writes data/production_curves.json and the spec data/production_curves.spec.json."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MIRROR = os.path.expanduser("~/.local/share/ccorch/artifacts/FA")   # site fetch's tier-0 mirror, <run id>/...
CELLS = {"v4_qn": "ours, QN", "v4_pid": "ours, pID", "dan_qn": "Daniel's, QN", "dan_pid": "Daniel's, pID"}
COLORS = {"v4_qn": "blue", "v4_pid": "lightblue", "dan_qn": "red", "dan_pid": "orange"}
PRODUCTION = {"v4_qn": ("FA-ccin2p3-a74f53c1", "catcase_v4_qn_large_s42"),   # seed_batch_<job>.out of each run
              "v4_pid": ("FA-ccin2p3-7f8f1b0d", "catcase_v4_pid_large_s42"),
              "dan_qn": ("FA-ccin2p3-ad538b04", "catcase_dan_qn_large_s42"),
              "dan_pid": ("FA-ccin2p3-140fbec9", "catcase_dan_pid_large_s42")}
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


def health(y, every):
    """Best, its step, last minus best, spikes (a reading above both neighbours by more than SPIKE) and the
    largest rise of a reading over the lowest reading before it."""
    i = int(np.argmin(y))
    mid = y[1:-1]
    spikes = np.where((mid - y[:-2] > SPIKE) & (mid - y[2:] > SPIKE))[0] + 1
    rise = y[1:] - np.minimum.accumulate(y)[:-1]
    return dict(best=float(y[i]), best_step=(i + 1) * every, last_minus_best=float(y[-1] - y[i]),
                spikes=[[int((k + 1) * every), float(y[k] - y[k - 1])] for k in spikes],
                max_rise=float(rise.max()), max_rise_step=int((int(rise.argmax()) + 2) * every))


def production():
    from interp_read import ARMS
    rows, spec = [], {"kind": "metric", "out": "analysis/catalog_case/figs/production_curves", "records": [],
                      "arms": {c: dict(ARMS[c], marker=None) for c in PRODUCTION},   # step 11's arm names and colours
                      "xlabel": r"$t$", "ylabel": r"$L_{\rm val}(t)$", "legend": "upper right", "legend_pt": "min"}
    for c, (rid, name) in PRODUCTION.items():
        base = glob.glob(f"{MIRROR}/{rid}/**/runs/{name}", recursive=True)[0]
        r = {"cell": c, "rid": rid, "run": name}
        for stage, sub in (("run", ""), ("sigma", "/sigma_stage")):
            d = json.load(open(f"{base}{sub}/plots_0/per_process_metrics.json"))
            y, every = np.asarray(d["val_loss_no_reg"], float), int(d["validate_every_n_steps"])
            r[stage] = dict(health(y, every), n_val=len(y), every=every, first=float(y[0]), last=float(y[-1]))
            if stage == "run":
                spec["records"] += [{"arm": c, "x": (k + 1) * every, "y": v} for k, v in enumerate(y.tolist())]
        rows.append(r)
        print(f"{c:8s} {rid} run: first {r['run']['first']:.3f} best {r['run']['best']:.4f} at {r['run']['best_step']}"
              f" of {r['run']['n_val'] * r['run']['every']}, last-best {r['run']['last_minus_best']:+.4f}, max rise"
              f" {r['run']['max_rise']:+.4f} at {r['run']['max_rise_step']}, spikes {r['run']['spikes']}; sigma stage:"
              f" {r['sigma']['first']:.4f} -> {r['sigma']['last']:.4f}, spikes {r['sigma']['spikes']}")
    json.dump(rows, open(f"{HERE}/data/production_curves.json", "w"), indent=1)
    json.dump(spec, open(f"{HERE}/data/production_curves.spec.json", "w"), indent=1)


def main():
    import sys
    if "--production" in sys.argv:
        return production()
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
