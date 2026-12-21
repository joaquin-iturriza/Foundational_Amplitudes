"""ft_edge step 14 (design 2026-12-15): the training trajectories of the width dose on e+e- -> t t~ one loop (V/B),
D_train 3162, from data/step14r_traj.json (trajectory.py, 24 log-spaced checkpoints; readout.py traj, CPU job
FA-ccin2p3-3f2a5ed5). All arms train from scratch: the target y = (ln(V/B) - mu)/sigma at its own mean with sigma in
{0.146 (its own), 0.361, 0.894, 2.21, 5.474}, and at the parent's mean and sigma (0.220, 5.474), each at its search's
pick, seeds 42-44.

Figure 1 (ft_edge_s14_traj): as s15_traj, per arm the 3-seed geometric mean with a min-max bar (D254) of the val median,
the ridge refit's val median, the mean CKA to the initialization and the relative weight distance from it.
Figure 2 (ft_edge_s14_s43): sigma 0.894, the one arm whose seeds part: per seed the val median and the val MSE(ln V/B)
at each checkpoint, and at the checkpoint of lowest validation loss (the straight line's alpha = 1 point for the
median; the job log's `MSE (prepd) val` times sigma^2 for the MSE), drawn on its own tick "sel." right of the step axis.
    python3 analysis/ft_edge/s14_traj.py [--claims]
"""
import glob, json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s15_traj import Q, YL, series   # noqa: E402

# arm: (run dir prefix, trial indices, legend, colour, marker), ordered by the standardized width; the widths a violet
# ramp, light to dark with sigma (a dose; no categorical colour of the s15r/s16 figures, cold read 2026-12-21)
ARMS = {"S": ("ftedge_s11_scr_ee_ttbar_nlo/trial_103", ("00", "01", "02"), r"from scratch, own $\mu$, $\sigma=0.146$", "blue", "o"),
        "sd0p3611": ("ftedge_s14_wsd0p3611_ee_ttbar_nlo/trial_107", ("00", "01", "02"), r"from scratch, own $\mu$, $\sigma=0.361$", "#a29dd1", "D"),
        "sd0p8938": ("ftedge_s14_wsd0p8938_ee_ttbar_nlo/trial_107", ("10", "11", "12"), r"from scratch, own $\mu$, $\sigma=0.894$", "#7f72bd", "v"),
        "sd2p212": ("ftedge_s14_wsd2p212_ee_ttbar_nlo/trial_107", ("20", "21", "22"), r"from scratch, own $\mu$, $\sigma=2.21$", "#5b3a9e", "^"),
        "sd5p474": ("ftedge_s14_wsd5p474_ee_ttbar_nlo/trial_107", ("30", "31", "32"), r"from scratch, own $\mu$, $\sigma=5.474$", "#3b0f70", "<"),
        "SP": ("ftedge_s13_spsrch_ee_ttbar_nlo/trial_105", ("50", "51", "52"), r"from scratch, parent's $\mu=0.220$, $\sigma=5.474$", "vermillion", "s")}
sys.path.insert(0, ROOT)
from tools.cache_guard import ARTIFACTS   # noqa: E402   site fetch's store
_RUNS = [r for r in json.load(open(os.path.join(HERE, "data", "step14r_runs.json"))) if r["arm"] == "sd0p8938"]
RIDS = {r["seed"]: (r["rid"], os.path.basename(r["run_dir"])) for r in _RUNS}   # sigma 0.894's runs
SIG = json.load(open(os.path.join(HERE, "data", "step14r_traj.json")))[_RUNS[0]["run_dir"]]["prepd_std"]


def LOG(sd):
    f = glob.glob(os.path.join(ARTIFACTS, RIDS[sd][0], "**", RIDS[sd][1], "out_0.log"), recursive=True)
    if not f:
        sys.exit(f"no job log for seed {sd}: run `site fetch {RIDS[sd][0]}` first")
    return f[0]


r3 = lambda x: float("%.3g" % x)


def best_val_mse(log, std=False):
    """MSE(ln V/B) on val at the checkpoint of lowest validation loss: the job log's first `MSE (prepd) val` (the
    mean stage's best model; it equals the run's RESULT_JSON val_loss, the selection loss) times sigma^2"""
    m = float(re.search(r"MSE \(prepd\) val \S+: ([0-9.e+-]+)", open(log).read()).group(1))
    return m if std else m * SIG ** 2


def main():
    d = json.load(open(os.path.join(HERE, "data", "step14r_traj.json")))
    s = series(d, ARMS)
    # six arms on the same checkpoints: each dodged in x by a factor (well inside the 1.46x checkpoint spacing) so
    # their seed bars do not cover each other
    dx = dict(zip(ARMS, np.exp(np.linspace(-0.16, 0.16, len(ARMS)))))
    arms = {a: {"label": lab, "color": c, "marker": m, "ms": 3, "dx": float(dx[a])} for a, (_, _, lab, c, m) in ARMS.items()}
    # refit and CKA: six arms' seed ranges lie on each other there, so the range is a faint band behind each arm's line
    # (D254: a band on a curve), not bars; the val median and the distance keep their bars
    BANDED = ("refit", "cka")
    rec = [{"panel": p, "arm": a, "x": k, "y": m, **({} if q in BANDED else {"yerr": [m - lo, hi - m]})}
           for p, q in enumerate(Q) for a in ARMS for k, m, lo, hi in s[a][q]]
    rec += [{"panel": p, "arm": a + "_b", "x": k * dx[a], "lo": lo, "hi": hi}
            for p, q in enumerate(Q) if q in BANDED for a in ARMS for k, m, lo, hi in s[a][q]]
    arms.update({a + "_b": {"label": None, "color": c, "band": True} for a, (_, _, _, c, _) in ARMS.items()})
    # one row, the legend in a fifth box (a 2x3 grid left a blank box; inside a panel it covered the data)
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s14_traj", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": YL[q], "yscale": "linear" if q == "cka" else "log",
                        **({"ylim": [0.3, 1.03]} if q == "cka" else {})} for q in Q]}   # every seed range inside
    # figure 2: sigma 0.894 per seed
    pre, idx = ARMS["sd0p8938"][:2]
    seeds = {42 + n: next(v for k, v in d.items() if k.endswith(pre + i)) for n, i in enumerate(idx)}
    xb = 4e4   # the selected checkpoint, set apart from the step axis on its own tick
    cols = {42: "blue", 43: "vermillion", 44: "green"}
    arms2, rec2 = {}, []
    for sd, x in seeds.items():
        arms2[f"s{sd}"] = {"label": f"seed {sd}", "color": cols[sd], "marker": "o", "ms": 3}
        arms2[f"b{sd}"] = {"label": None, "color": cols[sd],
                           "marker": "*", "line": "", "ms": 8}
        for st in x["steps"]:
            if st["step"] > 0:
                rec2 += [{"panel": 0, "arm": f"s{sd}", "x": st["step"], "y": st["val"]["med_r"]},
                         {"panel": 1, "arm": f"s{sd}", "x": st["step"], "y": st["val"]["mse"]}]
        b = next(p["val_med_r"] for p in x["interp"] if abs(p["alpha"] - 1) < 1e-9)
        rec2 += [{"panel": 0, "arm": f"b{sd}", "x": xb, "y": b},
                 {"panel": 1, "arm": f"b{sd}", "x": xb, "y": best_val_mse(LOG(sd))}]
    XT = {"xticks": [1, 10, 100, 1000, 8500, xb], "xticklabels": ["$1$", "$10$", "$10^2$", "$10^3$", "$8500$", "sel."]}
    spec2 = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s14_s43", "arms": arms2, "records": rec2,
             "sharey": False, "ncols": 3, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
             "process": r"$e^{+}e^{-}\to t\bar t$, one loop, $\sigma=0.894$", "process_loc": "lower left",
             "panels": [{"label": "", "ylabel": YL["val"], "yscale": "log", **XT},
                        {"label": "", "ylabel": r"$\mathrm{MSE}_{\rm val}(\ln V/B)$", "yscale": "log", **XT}]}
    if "--claims" not in sys.argv:
        for sp, name in ((spec, "s14_traj_spec.json"), (spec2, "s14_s43_spec.json")):
            p = os.path.join(HERE, "data", name)
            json.dump(sp, open(p, "w"), indent=1)
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    out = {a: {f"{q}_{k}": r3(m) for q, v in s[a].items() for k, m, *_ in v if k in (92, 885, 1882, 5830, 8500)}
           for a in ARMS}
    for a in ARMS:
        v = {k: m for k, m, *_ in s[a]["val"]}
        out[a]["val_gain_5830_8500"] = r3(v[5830] / v[8500])
    # the early refit: the last step up to which, at every checkpoint, all arms' seed ranges share a common band,
    # and the largest ratio of the arms' means up to it
    rf = {k: [(m, lo, hi) for a in ARMS for kk, m, lo, hi in s[a]["refit"] if kk == k] for k, *_ in s["S"]["refit"]}
    last, ratio = None, 1.0
    for k in sorted(rf):
        if len(rf[k]) < len(ARMS) or max(lo for _, lo, _ in rf[k]) > min(hi for *_, hi in rf[k]):
            break
        last, ratio = k, max(ratio, max(m for m, *_ in rf[k]) / min(m for m, *_ in rf[k]))
    out["refit_common_last"], out["refit_common_ratio"] = last, r3(ratio)
    for sd, x in seeds.items():
        fin = x["steps"][-1]["val"]
        b = next(p["val_med_r"] for p in x["interp"] if abs(p["alpha"] - 1) < 1e-9)
        out[f"s{sd}"] = {"final_med": r3(fin["med_r"]), "best_med": r3(b), "final_mse": r3(fin["mse"]),
                         "min_mse_ckpt": r3(min(st["val"]["mse"] for st in x["steps"])),
                         "best_over_final": r3(b / fin["med_r"])}
        out[f"s{sd}"]["best_mse"] = r3(best_val_mse(LOG(sd)))
        out[f"s{sd}"]["best_val_loss"] = r3(best_val_mse(LOG(sd), std=True))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
