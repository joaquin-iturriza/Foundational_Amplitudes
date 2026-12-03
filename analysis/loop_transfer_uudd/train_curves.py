"""Training curves of the loop-transfer study (plan entry loop_transfer_uudd), for Joaquin's 2026-12-02 ask: "can you
send me the training curves of the loop results? And tell me if they were trained in the setup we agreed on".

    python analysis/loop_transfer_uudd/train_curves.py collect   # CC CPU job (call again to read): data/train_curves.json
    python analysis/loop_transfer_uudd/train_curves.py           # figs/ltr_trainpre, figs/ltr_train_<target>; prints
                                                                 # per-run curve checks and the config differences

Runs: the 5 pretrainings and, per target, arm and D_train, the search's best trial among its first 8 (seed 42,
transfer_read.best). Each run's validation curve from runs/<run>/plots_0/per_process_metrics.json (per-process
val_loss_no_reg at every validation) and its config.yaml.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME, best, sweep_of   # noqa: E402

OUT = os.path.join(HERE, "data", "train_curves.json")
PRE = {"T s42": "ltu_pre_slim_T/trial_0000", "T s43": "ltu_pre_slim_T/trial_0001", "TL1": "ltu_pre_slim_TL1/trial_0000",
       "TL2": "ltu_pre_slim_TL2/trial_0000", "TL3": "ltu_pre_slim_TL3/trial_0000"}

REMOTE = r'''
import json, os, sys
out = {}
for a in sys.argv[1:]:
    d, res = (a.split("@") + [""])[:2]
    if not res:   # a detached pretraining (trial_000k = hp idx k): its full-length result file, no run_dir inside
        import glob
        sw, tr = d.split("/")
        res = max(glob.glob(f"sweeps/{sw}/results/hp{tr[-4:]}_t*.json"), default="",
                  key=lambda f: int(f.split("_t")[-1].split("_")[0]))
    f = f"runs/{d}/plots_0/per_process_metrics.json"
    m = json.load(open(f)) if os.path.exists(f) else {}
    if res and os.path.exists(res):
        # the curves of the trial's result file (a single-process run writes no per_process_metrics.json)
        r = json.load(open(res))
        m.update({k: v for k, v in r.items() if k.endswith("_curve") or k in ("validate_every", "best_step", "val_loss_step0")})
    if not m:
        out[d] = None
        continue
    rec = {"keys": sorted(m)}
    for k in ("validate_every", "best_step", "val_loss_step0"):
        if k in m:
            rec[k] = m[k]
    for k, v in m.items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            rec[k] = v
        elif isinstance(v, dict):
            rec[k] = {p: x for p, x in v.items() if isinstance(x, list)}
    c = f"runs/{d}/config.yaml"
    rec["config"] = open(c).read() if os.path.exists(c) else None
    out[d] = rec
print("LTCURVES " + json.dumps(out, default=float))
'''


def result_path(sweep, trial):
    """the trial's result file on the site (sweeps_local/<sweep>/results/*.json, by its run_dir)."""
    for f in glob.glob(os.path.join(ROOT, "sweeps_local", sweep, "results", "*.json")):
        r = json.load(open(f))
        if r["run_dir"].rstrip("/").endswith("/" + trial):
            return r["result_path"]
    return ""


def runs():
    r = dict(PRE)
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                s = sweep_of(FAM, a, p, k)   # d7/d8: the 16000-step search only
                b = best(s)
                if b:
                    r[f"{p}/{a}/d{k}"] = f"{s}/{b[0]}"
    return r


def collect():
    from analysis.common.readers import site_python
    want = runs()
    args = [f"{run}@{result_path(*run.split('/'))}" if run not in PRE.values() else run for run in sorted(set(want.values()))]
    got = site_python(REMOTE, args, "LTCURVES", timeout=1800)
    json.dump({"runs": want, "data": got}, open(OUT, "w"))
    print(f"{sum(v is not None for v in got.values())} of {len(got)} runs with curves")


YL = r"$\langle (y_{\rm pred}-y_{\rm true})^2\rangle_{\rm val}$"
PRE_STEPS = 64000
PRE_NAME = {"T s42": "tree level, seed 42", "T s43": "tree level, seed 43",
            "TL1": r"tree + 1-loop, no $u\bar u\to d\bar d$", "TL2": r"tree + 1-loop, no $u\bar u\to ZZ$",
            "TL3": r"tree + 1-loop, no $gg\to t\bar t$"}


def steps(r, n):
    return (r.get("validate_every") or PRE_STEPS / n) * np.arange(1, n + 1)


def draw_pre(D, ps):
    """the pretrainings' validation mu-MSE (each run's own processes pooled; per process it is logged only at the end):
    left the tree-level one at two seeds, right the three tree + one-loop ones, same y range."""
    fig, axs = ps.figure(ncols=2, sharey=True)
    col = dict(zip(PRE_NAME, (ps.C.blue, ps.C.sky, ps.C.vermillion, ps.C.green, ps.C.orange)))
    for ax, keys in zip(axs, (("T s42", "T s43"), ("TL1", "TL2", "TL3"))):
        for k in keys:
            r = D["data"][D["runs"][k]]
            v = r["val_mse_curve"]
            ax.plot(steps(r, len(v)), v, color=col[k], label=PRE_NAME[k])
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(YL)
        ax.set_ylim(top=10.0)   # one decade above the curves' start (1): the legend sits where they are below 0.03
        ps.legend(ax, "upper right")
    ps.save(fig, os.path.join(HERE, "figs", "ltr_trainpre"))


def draw_targets(D, ps):
    """per target, one panel per network: the validation mu-MSE of the best run at each D_train, colour = D_train."""
    import matplotlib as mpl
    cmap = mpl.colors.ListedColormap(ps.sequence(len(KS)))
    norm = mpl.colors.BoundaryNorm(np.arange(len(KS) + 1) * 0.5 + KS[0] / 2 - 0.25, cmap.N)
    for p in PROBES:
        fig, axs = ps.figure(ncols=2, nrows=2)
        for ax, a in zip(np.ravel(axs), ARMS):
            for i, k in enumerate(KS):
                r = D["data"].get(D["runs"].get(f"{p}/{a}/d{k}"))
                if r is not None:
                    v = r["val_mse_curve"]
                    ax.plot(steps(r, len(v)), v, color=cmap(i))
            ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(YL)
            ax.plot([], [], color=ps.C.grey, label=NAME[a])   # the panel's network; the colour bar gives D_train
            ps.legend(ax, "upper right")
            ps.process_label(ax, LAB[p], loc="lower left")
            cb = ps.colorbar(ax, mpl.cm.ScalarMappable(norm=norm, cmap=cmap), r"$D_{\rm train}$", ticks=[k / 2 for k in KS])
            cb.set_ticklabels([f"$10^{{{k / 2:g}}}$" for k in KS])
        ps.save(fig, os.path.join(HERE, "figs", f"ltr_train_{p}"))


def report(D):
    """per run, on the plotted validation mu-MSE: its minimum and step, the end over the minimum, and the fall over the
    last fifth of the run (the curve's lowest value in steps 60-80% over its lowest in the last 20%): ~1 = converged."""
    for key, run in D["runs"].items():
        r = D["data"][run]
        v = np.array(r["val_mse_curve"], float)
        st = steps(r, len(v))
        i = int(np.nanargmin(v)); n = len(v)
        fall = np.nanmin(v[int(0.6 * n):int(0.8 * n)]) / np.nanmin(v[int(0.8 * n):])
        print(f"{key:34s} min {v[i]:9.3g} at {int(st[i]):6d}/{int(st[-1]):6d}  end/min {v[-1] / v[i]:6.3g}  "
              f"fall last fifth {fall:6.3g}")


COST = r'''
import glob, json, re
out = {}
for f in glob.glob("sweeps/ltumk_slim_*/results/*.json") + glob.glob("sweeps/ltu_pre_slim_*/results/*.json"):
    r = json.load(open(f))
    if r.get("traintime_hours") is not None:
        out[f] = r["traintime_hours"]
print("LTCOST " + json.dumps(out))
'''


def cost():
    """measured training hours of the study's runs (result files' traintime_hours: training only, no start-up, sigma
    stage or eval), per family (pretraining; cell arm and D_train), for the D737 rerun's GPU-h estimate."""
    from analysis.common.readers import site_python
    import re
    got = site_python(COST, [], "LTCOST", timeout=900)
    fam = {}
    for f, h in got.items():
        m = re.search(r"sweeps/(ltu_pre_slim_\w+|ltumk_slim_(\w+?)_(\w+)_d(\d))/results/hp\d+_t(\d+)_", f)
        if not m or int(m.group(5)) < 1000:   # the pretrainings' 50-step smokes
            continue
        key = "pre" if m.group(1).startswith("ltu_pre") else f"{m.group(2)}/d{m.group(4)}"
        fam.setdefault(key, []).append(h)
    for k in sorted(fam):
        v = np.array(fam[k])
        print(f"{k:12s} n {len(v):3d}  median {np.median(v):.3f} h  max {v.max():.3f} h")
    json.dump({k: list(map(float, v)) for k, v in fam.items()}, open(os.path.join(HERE, "data", "train_cost.json"), "w"))
    # the rerun's GPU-h at the measured medians: 5 pretrainings; per target, arm and D_train 8 trials + 2 seed reruns,
    # and 3 tree-level-seed-43 control runs per ftT cell; plus a per-job overhead (start-up, sigma stage, eval) of
    # CELL_OVERHEAD_MIN = 5 min (sweep/gen_transfer_pilot.py; an estimate, not measured here)
    med = {k: float(np.median(v)) for k, v in fam.items()}
    pre = 5 * med["pre"]
    runs = {a: 3 * (10 + (3 if a == "ftT" else 0)) for a in ARMS}   # per D_train, over the 3 targets
    cell = sum(runs[a] * med[f"{a}/d{k}"] for a in ARMS for k in KS)
    jobs = 5 + sum(runs.values()) * len(KS)
    over = jobs * 5 / 60
    print(f"rerun: pretrainings {pre:.1f} GPU-h, cells {cell:.1f} GPU-h ({jobs - 5} runs), training total {pre + cell:.1f}; "
          f"+ overhead {over:.1f} (5 min x {jobs} jobs, estimate) = {pre + cell + over:.1f} GPU-h")


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect(); sys.exit()
    if sys.argv[1:] == ["cost"]:
        cost(); sys.exit()
    D = json.load(open(OUT))
    report(D)
    import plot_style as ps
    draw_pre(D, ps)
    draw_targets(D, ps)
