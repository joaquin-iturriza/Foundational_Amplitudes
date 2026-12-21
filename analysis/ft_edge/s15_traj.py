"""ft_edge step 15 (design 2026-12-21): the training trajectories of the fine-tunes and the from-scratch networks on
e+e- -> t t~ one loop (V/B), D_train 3162, from data/step15r_traj.json (trajectory.py, 24 log-spaced checkpoints).

Per arm and checkpoint: the geometric mean over its seeds with a min-max bar (D254), of the val median
|ln((V/B)_pred/(V/B)_true)|, the val median of a ridge head refit on the frozen representation, the CKA of each block's
representation against the start (averaged over the blocks) and the relative distance of the weights from the start
(quadrature sum over parameter groups). A seed that blew up (F seed 42, step 879) is drawn up to its last checkpoint.
    python3 analysis/ft_edge/s15_traj.py   -> data/s15_traj_spec.json, figs/ft_edge_s15_traj, drawn by tools/plot.py
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# arm: (run dir prefix, trial indices, legend, colour, marker): from scratch first, then the fine-tunes by learning rate
ARMS = {"S": ("ftedge_s11_scr_ee_ttbar_nlo/trial_103", ("00", "01", "02"), r"from scratch, target's own $\mu$, $\sigma$", "blue", "o"),
        "SP": ("ftedge_s13_spsrch_ee_ttbar_nlo/trial_105", ("50", "51", "52"), r"from scratch, parent's $\mu$, $\sigma$", "vermillion", "s"),
        "FatS": ("ftedge_s11_ft_ee_ttbar_nlo/trial_103", ("30", "31", "32"), "fine-tuned, batch 385, lr 0.0018", "green", "D"),
        "F655": ("ftedge_s15_ft_ee_ttbar_nlo/trial_109", ("00", "01", "02"), "fine-tuned, batch 285, lr 0.012", "purple", "v"),
        "F": ("ftedge_s11_ft_ee_ttbar_nlo/trial_103", ("10", "11", "12"), "fine-tuned, batch 1339, lr 0.055", "black", "^")}
Q = {"val": lambda s: s["val"]["med_r"], "refit": lambda s: s["refit_val"]["med_r"],
     "cka": lambda s: float(np.mean(list(s["cka"].values()))),
     "dist": lambda s: float(np.sqrt(sum(v ** 2 for v in s["dist_rel"].values())))}
MED = r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"
YL = {"val": MED, "refit": r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm ridge}/(V/B)_{\rm true})|$",
      "cka": r"$\frac{1}{8}\sum_b \mathrm{CKA}(h_b^{(k)}, h_b^{(0)})$",
      "dist": r"$\left(\sum_g \|\theta_{k,g}-\theta_{0,g}\|^2/\|\theta_{0,g}\|^2\right)^{1/2}$"}
g = lambda x: float(np.exp(np.mean(np.log(x))))


def series(d, arms=ARMS):
    """{arm: {quantity: [(step, gmean, min, max)]}} over the seeds present at each step (step 0 left out of the log x)"""
    out = {}
    for a, (pre, idx, *_) in arms.items():
        runs = [next(v for k, v in d.items() if k.endswith(pre + i)) for i in idx]
        steps = sorted({s["step"] for r in runs for s in r["steps"] if s["step"] > 0})
        for q, f in Q.items():
            rows = []
            for k in steps:
                x = [f(s) for r in runs for s in r["steps"] if s["step"] == k]
                x = [v for v in x if v > 0] if q != "cka" else x
                if x:
                    m = g(x) if q != "cka" else float(np.mean(x))
                    rows.append((k, m, min(x), max(x)))
            out.setdefault(a, {})[q] = rows
    return out


def main():
    d = json.load(open(os.path.join(HERE, "data", "step15r_traj.json")))
    s = series(d)
    arms = {a: {"label": lab, "color": c, "marker": m, "ms": 3} for a, (_, _, lab, c, m) in ARMS.items()}
    rec = [{"panel": p, "arm": a, "x": k, "y": m, "yerr": [m - lo, hi - m]}
           for p, q in enumerate(Q) for a in ARMS for k, m, lo, hi in s[a][q]]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s15_traj", "arms": arms, "records": rec,
            "sharey": False, "ncols": 3, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": YL[q], "yscale": "linear" if q == "cka" else "log"} for q in Q]}
    if "--claims" not in sys.argv:
        p = os.path.join(HERE, "data", "s15_traj_spec.json")
        json.dump(spec, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    r = lambda x: float("%.3g" % x)
    out = {a: {f"{q}_{k}": r(m) for q, v in s[a].items() for k, m, *_ in v if k in (92, 885, 1882, 5830, 8500)}
           for a in ARMS}
    for a in ARMS:   # the paragraph's bounds over every plotted checkpoint, not only the five above
        v = {k: m for k, m, *_ in s[a]["val"]}
        out[a]["val_max_after92"] = r(max(m for k, m in v.items() if k > 92))
        out[a]["val_gain_5830_8500"] = r(v[5830] / v[8500])
        rf = [m for k, m, *_ in s[a]["refit"] if k in (885, 1882)]
        out[a]["refit_885_1882_min"], out[a]["refit_885_1882_max"] = r(min(rf)), r(max(rf))
    # F's refit rise: per surviving seed, the first checkpoint whose refit exceeds every plotted run's step-0 refit,
    # and the checkpoint before it
    runs = {a: [next(v for k, v in d.items() if k.endswith(p + i)) for i in idx] for a, (p, idx, *_) in ARMS.items()}
    top0 = max(st["refit_val"]["med_r"] for rr in runs.values() for x in rr for st in x["steps"] if st["step"] == 0)
    out["F"]["refit_top_start"] = r(top0)
    for seed, x in enumerate(runs["F"], start=42):
        st = [(t["step"], t["refit_val"]["med_r"]) for t in x["steps"]]
        j = next((n for n, (_, v) in enumerate(st) if v > top0), None)
        if j is not None and st[-1][0] == 8500:   # a seed that ran to the end
            out["F"][f"refit_rise_from_s{seed}"], out["F"][f"refit_rise_to_s{seed}"] = st[j - 1][0], st[j][0]
    # the test median at the best checkpoint (step2_read, data/step15r_read.json) and the final weights' val median
    rd = json.load(open(os.path.join(HERE, "data", "step15r_read.json")))["ee_ttbar_nlo"]["arms"]
    for a in ARMS:
        out[a]["test_gmean"] = r(rd["arm"][a]["all"]["gmean"])
        out[a]["test_spread"] = r(rd["arm"][a]["all"]["spread"])
        out[a]["mse_gmean"] = r(rd["arm"][a]["mse_gmean"])
    # seed 42 against the search trial it repeats (trial 655): the recorded val loss (cells.json, from each run's
    # RESULT_JSON) and the test median (search_read_s7.json for the trial, step15r_read.json for the rerun)
    cj = json.load(open(os.path.join(HERE, "data", "cells.json")))
    val = lambda st, arm: next(c["recorded"]["val_mse_std"] for c in cj if c["set"] == st and c["arm"] == arm and c["seed"] == 42)
    t655 = json.load(open(os.path.join(HERE, "data", "search_read_s7.json")))["s7|ee_ttbar_nlo"]["trials"]["s7|ee_ttbar_nlo|3162|ft_t655|s42"]
    rerun = next(v["all"] for t, v in rd["per_run"].items() if "|F655_t10900|" in t)
    out["T655"] = {"val": r(val("s7", "ft_t655")), "test": r(t655["test"]["all"]), "rerun_val": r(val("s15r", "F655_t10900")),
                   "rerun_test": r(rerun), "rerun_over_trial": r(rerun / t655["test"]["all"])}
    out["F655"]["test_seeds"] =[r(v["all"]) for t, v in sorted(rd["per_run"].items()) if "|F655_" in t]
    bf = {x["run"].split("/")[-1]: x for x in json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))["15r"]}
    out["F655"]["best_over_final_s43"] = r(bf["trial_10901"]["best_over_final"])
    out["F655"]["final_val_seeds"] = [r(bf[f"trial_1090{i}"]["final_val_med"]) for i in range(3)]
    print(json.dumps(out))

if __name__ == "__main__":
    main()
