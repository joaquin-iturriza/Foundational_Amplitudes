"""Training curves of the loop-transfer study (plan entry loop_transfer_uudd), for Joaquin's 2026-12-02 ask: "can you
send me the training curves of the loop results? And tell me if they were trained in the setup we agreed on".

    python analysis/loop_transfer_uudd/train_curves.py collect   # CC CPU job (call again to read): data/train_curves.json
    python analysis/loop_transfer_uudd/train_curves.py           # figs/ltr_trainpre, figs/ltr_train_<target>; prints
                                                                 # per-run curve checks and the config differences
    python analysis/loop_transfer_uudd/train_curves.py cells <site>   # data/train_curves_cells.json, read on <site>
    python analysis/loop_transfer_uudd/train_curves.py cells-draw     # figs_shstd/ltr_curve_<target>_<arm>

cells / cells-draw (Joaquin 2026-12-04 'the training curves for the runs of the one loop study'): val_loss_no_reg
against step of each cell's best run, the shared-standardization rerun (ltumk_shstd_, every arm) and the Maitre
target (ltumk_maitre_, scr/ftT/ftTL): the search's first-8 best (seed 42) and its reruns s43/s44, a cell shown once
every first-8 trial of its search has a result; at D_train 10^3.5, 10^4 the 16000-step search, else the 8000-step one
(transfer_read.cell_sweeps). Runs live on CC, lxplus or Jean Zay: every site is read and the files found are merged.

Runs: the 5 pretrainings and, per target, arm and D_train, the search's best trial among its first 8 (seed 42,
transfer_read.best). Each run's validation curve from runs/<run>/plots_0/per_process_metrics.json (per-process
val_loss_no_reg at every validation) and its config.yaml.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME, best, sweep_of, cell_sweeps, steps_of, finished, SHORTS, SSEEDS, short_better   # noqa: E402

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


CELLS = os.path.join(HERE, "data", "train_curves_cells.json")
FAMS = {"ltumk_shstd_": ARMS, "ltumk_maitre_": ("scr", "ftT", "ftTL")}   # Maitre arms: D761
RES = r'''
import json, os, sys
out = {}
for f in sys.argv[1:]:
    if os.path.exists(f):
        r = json.load(open(f))
        out[f] = {k: r.get(k) for k in ("val_curve", "val_mse_curve", "validate_every", "val_steps", "t_steps")}   # mse: the sigma-collapse check (step 28)
print("LTCELLS " + json.dumps(out))
'''


def cells():
    """{<fam><arm>/<probe>: {k: {sweep, steps, runs: {seed: result file, checkout-relative}}}} of the finished cells."""
    out = {}
    for fam, arms in FAMS.items():
        for p in PROBES:
            for a in arms:
                for k in KS:
                    st = [(s, *finished(s)) for s in cell_sweeps(fam, a, p, k)]
                    s = next((s for s, ok, _ in st if ok), None)
                    for s2, ok, why in st:
                        if why and (ok or s is None):   # a failed or lost trial is listed apart, never dropped silently
                            print(f"cell {s2}: {'drawn; ' if ok else 'left out: '}{why}")
                    if s is None or best(s) is None:
                        continue
                    tr = best(s)[0]
                    res = "sweeps/" + result_path(s, tr).split("/sweeps/")[-1]
                    runs = {42: res, 43: f"runs/{s}/{tr}_reruns43/result.json", 44: f"runs/{s}/{tr}_reruns44/result.json"}
                    out.setdefault(f"{fam}{a}/{p}", {})[k] = {"sweep": s, "steps": steps_of(s), "runs": runs}
                    if f"{s}__{tr}" in SHORTS:   # D774's short reruns: always fetched (short_better chooses on their curves)
                        out[f"{fam}{a}/{p}"][k].update(short={sd: f"runs/{s}/{tr}{x}/result.json" for sd, x in SSEEDS.items()},
                                                       short_steps=SHORTS[f"{s}__{tr}"]["n"])
    return out


def collect_cells(site):
    """read every cell run's result file on `site` (Jean Zay 20 per call: its ssh path corrupts long commands) and merge
    the ones found into CELLS (a later site's copy of the same file overwrites: identical)."""
    from analysis.common.readers import site_python
    want = sorted({f for c in cells().values() for v in c.values() for f in [*v["runs"].values(), *v.get("short", {}).values()]})
    have = json.load(open(CELLS)) if os.path.exists(CELLS) else {}
    n = 0
    w = 10 if site == "jeanzay" else len(want)   # Jean Zay 10: 20 paths cut the command (E16099); CC: one CPU job (its login nodes take no scripts, D544), read on a 2nd call
    for i in range(0, len(want), w):
        got = site_python(RES, want[i:i + w], "LTCELLS", site=site, job=site == "ccin2p3")
        for f, r in got.items():
            if r.get("val_curve"):
                have[f] = dict(r, site=site); n += 1
    json.dump(have, open(CELLS, "w"))
    print(f"{site}: {n} of {len(want)} result files with a curve; {sum(f in have for f in want)} found on any site")


def draw_cells():
    """one figure per target and arm: val_loss_no_reg against step, colour = D_train (its N_steps in the legend), line
    style = seed; the spec goes to data/curve_specs/ and tools/plot.py draws it."""
    flagged = []   # (target, arm, k, seed, min, end, argmin validation, validations): curves not well trained
    import subprocess
    import matplotlib.colors as mc
    import plot_style as ps
    have = json.load(open(CELLS))
    better = short_better()   # chosen on validation loss, the same set transfer_read.sofar draws
    col = [mc.to_hex(c) for c in ps.sequence(len(KS))]
    sty = {42: "-", 43: "--", 44: ":"}
    os.makedirs(os.path.join(HERE, "data", "curve_specs"), exist_ok=True)
    for key, cell in sorted(cells().items()):
        fam, p = key.split("/")
        arm = fam[len("ltumk_"):].replace("shstd_", "")   # scr, ftT, ..., maitre_scr
        a = arm.split("_")[-1]
        recs, arms = [], {}   # the arm is named in the caption and the file: a 7-row legend covered the curves
        shown = []
        for k, c in sorted(cell.items()):
            if c.get("short") and f"{c['sweep']}__{best(c['sweep'])[0]}" in better:   # D774: only in cells whose reruns won on validation (short_better)
                c.update(runs=c["short"], steps=c["short_steps"])
            got = [(sd, have[f]) for sd, f in sorted(c["runs"].items(), key=lambda x: int(x[0])) if f in have]
            if not got:
                continue
            shown.append((k, c, [sd for sd, _ in got]))
            for sd, r in got:
                v = r["val_curve"]
                st = r.get("val_steps") or [(r["validate_every"] or c["steps"] / len(v)) * (i + 1) for i in range(len(v))]
                arms[f"D{k}s{sd}"] = {"label": None, "color": col[KS.index(k)], "marker": None, "line": sty[int(sd)]}
                # every validation drawn as it is (no ceiling): the y axis is symlog, linear on |y| < 10
                recs += [{"arm": f"D{k}s{sd}", "x": float(x), "y": float(y)} for x, y in zip(st, v) if np.isfinite(y)]
        if not shown:
            continue
        for sd, ls in sty.items():
            if not any(sd in sds for _, _, sds in shown):
                continue
            arms[f"seed{sd}"] = {"label": f"seed {sd}", "key": True, "color": "grey", "marker": None, "line": ls}
        hi = [c["steps"] for k, c, _ in shown if k >= 7]   # d4-d6 always run 2816/4576/8000 steps; d7/d8 8000 or 16000
        if len(set(hi)) > 1:   # a 16000-step search and an 8000-step stand-in side by side: each named in the caption
            print(f"{p} {arm}: steps at D_train > 10^3: " + ", ".join(f"d{k} {c['steps']}" for k, c, _ in shown if k >= 7))
        ks = [k for k, _, _ in shown]
        spec = {"kind": "metric", "out": os.path.join(HERE, "figs_shstd", f"ltr_curve_{p}_{arm}"), "records": recs,
                "arms": arms, "process": LAB[p], "xlabel": "training step",
                "ylabel": r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}$", "yscale": "symlog", "ylinthresh": 10,
                "legend": "upper right", "process_loc": "lower left",
                "cbar": {"label": r"$D_{\rm train}$", "colors": [col[KS.index(k)] for k in ks],
                         "ticklabels": [f"$10^{{{k / 2:g}}}$" for k in ks]}}
        f = os.path.join(HERE, "data", "curve_specs", f"ltr_curve_{p}_{arm}.spec.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)
        print(f"{p} {arm}: " + "; ".join(f"d{k} {c['sweep']} seeds {sds}" for k, c, sds in shown))
        # per D_train: the median over seeds of each curve's minimum, its last value (the run's end) and their gap (how far
        # the curve rose after its minimum, where the best checkpoint is read)
        for k, c, sds in shown:
            v = [np.asarray(have[c["runs"][sd]]["val_curve"], float) for sd in sds]
            print(f"    d{k}: min {np.median([np.nanmin(x) for x in v]):.2f} end {np.median([x[-1] for x in v]):.2f} "
                  f"end - min {np.median([x[-1] - np.nanmin(x) for x in v]):.2f}")
            # a run is well trained only if its validation falls through the run (CLAUDE.md): flag a curve that ends
            # above its minimum by more than its own validation-to-validation noise (median |step|)
            for sd, x in zip(sds, v):
                x = x[np.isfinite(x)]
                rise, noise = x[-1] - x.min(), float(np.median(np.abs(np.diff(x)))) if len(x) > 2 else 0.0
                if rise > noise:
                    flagged.append((p, arm, k, sd, float(x.min()), float(x[-1]), int(np.argmin(x)) + 1, len(x)))
                    print(f"  !! not well trained: {p} {arm} D_train 10^{k / 2:g} seed {sd}: validation ends at "
                          f"{x[-1]:.3g}, {rise:.3g} above its minimum {x.min():.3g} (validation {int(np.argmin(x)) + 1} "
                          f"of {len(x)}; noise {noise:.3g})")
    json.dump(flagged, open(os.path.join(HERE, "data", "not_well_trained.json"), "w"), indent=0)
    print(f"{len(flagged)} curves end above their minimum beyond their noise: data/not_well_trained.json")


def sigcheck():
    """Step 28: does the late validation-NLL rise come from sigma collapsing while the mean's error stays flat? Per
    run of data/train_curves_cells.json: from the step of its minimum validation NLL (val_loss_no_reg, the HETEROSC
    Gaussian NLL mean of (r^2/(2 sigma^2) + ln sigma), losses.py) to the end, the NLL rise dNLL and the part a mean-error
    change explains with sigma calibrated, dMU = 0.5 ln(MSE_end / MSE_at_min) (at sigma^2 = MSE the NLL is
    0.5 + 0.5 ln MSE); the rest, dNLL - dMU, is sigma's miscalibration. Also MSE_end / min MSE (does the mean still
    improve?). Prints the shares and writes data/sigma_check.json."""
    have = json.load(open(os.path.join(HERE, "data", "train_curves_cells.json")))
    rec = {}
    for f, r in have.items():
        v, m = np.asarray(r.get("val_curve") or [], float), np.asarray(r.get("val_mse_curve") or [], float)
        if len(v) < 5 or len(m) != len(v) or not (np.all(np.isfinite(v)) and np.all(m > 0)):
            continue
        i = int(np.argmin(v))
        rec[f] = {"i_min": i, "n": len(v), "dNLL": float(v[-1] - v[i]), "dMU": float(0.5 * np.log(m[-1] / m[i])),
                  "mse_end_over_min": float(m[-1] / m.min()), "mse_end_over_at_nll_min": float(m[-1] / m[i]),
                  "i_mse_min": int(np.argmin(m))}
    rise = {f: x for f, x in rec.items() if x["dNLL"] > 0.1}   # 0.1 nats: above validation noise (shortcut: one bar)
    sig = [f for f, x in rise.items() if x["dNLL"] - x["dMU"] > 0.5 * x["dNLL"]]
    mu_better = [f for f, x in rise.items() if x["mse_end_over_at_nll_min"] < 1]
    print(f"{len(rec)} runs read; {len(rise)} end > 0.1 nats above their NLL minimum")
    print(f"  of those, sigma miscalibration (dNLL - dMU) is over half the rise in {len(sig)}; the mean's validation MSE "
          f"is lower at the end than at the NLL minimum in {len(mu_better)}")
    for q in (10, 50, 90):
        print(f"  q{q}: dNLL {np.percentile([x['dNLL'] for x in rise.values()], q):.3g}, dMU "
              f"{np.percentile([x['dMU'] for x in rise.values()], q):.3g}, MSE_end/MSE_at_min "
              f"{np.percentile([x['mse_end_over_at_nll_min'] for x in rise.values()], q):.3g}")
    # the largest gain mu-MSE selection could give, as an RMS residual ratio (med|ln| scales with it at a fixed residual
    # shape): kept checkpoint over the final model (both on disk in a seed rerun) and over the curve's mu-MSE minimum
    # (not saved: retraining); to set beside the searched cells' 3-seed max/min of med|ln| (short_verdict.json)
    for nm, g in (("kept/final", [x["mse_end_over_at_nll_min"] ** -0.5 for x in rise.values()]),
                  ("kept/min", [(x["mse_end_over_min"] / x["mse_end_over_at_nll_min"]) ** 0.5 for x in rise.values()])):
        print(f"  RMS residual {nm}: q10/q50/q90 {np.percentile(g, 10):.3g}/{np.percentile(g, 50):.3g}/"
              f"{np.percentile(g, 90):.3g}; > 1.1 in {sum(x > 1.1 for x in g)}, > 1.3 in {sum(x > 1.3 for x in g)} of {len(g)}")
    json.dump({"src": "analysis/loop_transfer_uudd/train_curves.py sigcheck", "runs": rec},
              open(os.path.join(HERE, "data", "sigma_check.json"), "w"), indent=0)


def draw_short():
    """D774's reruns beside the searched runs (Joaquin 2026-12-04 'it would be nice to see the training curves
    again'): one figure per target and arm holding a rerun cell, val_loss_no_reg against step, colour = D_train, solid =
    the searched run (first-8 best and its seed reruns 43/44), dashed = the rerun at the lr law's lr for 1.05 N_min
    steps, seeds 42-44 each; figs_shstd/ltr_short_curve_<target>_<arm>."""
    import subprocess
    import matplotlib.colors as mc
    import plot_style as ps
    have = json.load(open(CELLS))
    col = [mc.to_hex(c) for c in ps.sequence(len(KS))]
    for key, cell in sorted(cells().items()):
        fam, p = key.split("/")
        arm = fam[len("ltumk_"):].replace("shstd_", "")
        recs, arms, ks = [], {}, []
        for k, c in sorted(cell.items()):
            if not c.get("short"):
                continue
            n = 0
            for what, runs in (("searched", c["runs"]), ("short", c["short"])):
                for sd, f in sorted(runs.items(), key=lambda x: int(x[0])):
                    if f not in have:
                        continue
                    r, n = have[f], n + 1
                    v = r["val_curve"]
                    st = r.get("val_steps") or [(r["validate_every"] or 1) * (i + 1) for i in range(len(v))]
                    a = f"D{k}{what}{sd}"
                    arms[a] = {"label": None, "color": col[KS.index(k)], "marker": None,
                               "line": "-" if what == "searched" else "--"}
                    recs += [{"arm": a, "x": float(x), "y": float(y)} for x, y in zip(st, v) if np.isfinite(y)]
            if n:
                ks.append(k)
        if not ks:
            continue
        arms["key_s"] = {"label": "searched lr,\ndesign's steps", "key": True, "color": "grey", "marker": None, "line": "-"}
        arms["key_r"] = {"label": "lr law,\n$1.05\\,N_{\\min}$ steps", "key": True, "color": "grey", "marker": None,
                         "line": "--"}
        spec = {"kind": "metric", "out": os.path.join(HERE, "figs_shstd", f"ltr_short_curve_{p}_{arm}"), "records": recs,
                "arms": arms, "process": LAB[p], "xlabel": "training step",
                "ylabel": r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}$", "yscale": "symlog",
                "ylinthresh": 1, "legend": "upper right", "process_loc": "lower left",   # linear only on |y| < 1: the minima (-1 to -8) show (cold read 2026-12-04)
                "cbar": {"label": r"$D_{\rm train}$", "colors": [col[KS.index(k)] for k in ks],
                         "ticklabels": [f"$10^{{{k / 2:g}}}$" for k in ks]}}
        f = os.path.join(HERE, "data", "curve_specs", f"ltr_short_curve_{p}_{arm}.spec.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)
        print(f"{p} {arm}: D_train 10^" + ", 10^".join(f"{k / 2:g}" for k in ks))


UG = os.path.join(HERE, "data", "uuddg_curves.json")
UG_P = "uubar_ddbarg_qcdborn_nlo"
UG_UP = """
import glob, json, os, sys
import numpy as np
out = {}
for a in sys.argv[1:]:
    sw, tr = a.split("/")
    f = f"runs/{sw}/{tr}/result.json"   # a seed rerun (job_rerun_trial.sh) writes its own; a driven trial's is in sweeps/
    f = f if os.path.exists(f) else max(glob.glob(f"sweeps/{sw}/results/hp{tr.split('_')[1]}_t*.json"), default="")
    if not f or not os.path.exists(f"runs/{sw}/{tr}/train_steps.npz"):   # a rerun not yet run
        continue
    r = json.load(open(f))
    z = np.load(f"runs/{sw}/{tr}/train_steps.npz")
    out[a] = {"val": r["val_curve"], "mse": r.get("val_mse_curve"), "steps": r["val_steps"], "tstep": z["step"].tolist(), "tloss": z["loss"].tolist(),
              "mse": r.get("val_mse_curve"), "best_step": r.get("best_step")}   # mu-MSE on validation beside the NLL
print("UGCURVES " + json.dumps(out))
"""


def ug_tag(a, k, s):
    """sweep/trial of a u u~ -> d d~ g run: fixed-lr arms trial_<seed>, D820 searched arms (scrvbsrch, ftLvbsrch) the
    search's best trial and its reruns (uuddg_read.tag); None before the search has a result."""
    from uuddg_read import tag
    t = tag(a, k, s)
    return t and t.replace("__", "/")


UG_ARMS = ("scrvb", "ftLvb", "scrvbsrch", "ftLvbsrch", "scrvbmse", "ftLvbmse", "scrvbpropsrch", "ftLvbpropsrch")   # propsrch: step 33 repair (masks 1/1)


def collect_uuddg():
    """val_loss_no_reg (result file's val_curve) and the training loss of the u u~ -> d d~ g runs on Jean Zay (LTR_SITE=ccin2p3: the 10^4 fine-tune reruns run there)."""
    from analysis.common.readers import site_python
    want = [t for a in UG_ARMS for k in range(4, 9) for s in (42, 43, 44) if (t := ug_tag(a, k, s))]
    got = json.load(open(UG)) if os.path.exists(UG) else {}   # kept: a run read once does not change
    want = [t for t in want if t not in got]
    for i in range(0, len(want), 10):   # Jean Zay: 10 paths per call (long commands are cut)
        got.update(site_python(UG_UP, want[i:i + 10], "UGCURVES", site=os.environ.get("LTR_SITE", "jeanzay"), job=False))
    json.dump(got, open(UG, "w"))
    print(f"{len(got)} runs with curves; {sum(t not in got for t in want)} of the {len(want)} asked now have none")


SH = 9   # loss shift: every plotted loss (min -7.6) stays above 1 on the log axis


def draw_uuddg():
    """Joaquin 2026-12-05 'show me the training curves for ddg 1 loop': one figure per D_train, two panels against step:
    left val_loss_no_reg (solid) and the training loss (dashed scratch, dotted pretrained; mean over each validation
    interval), symlog; right the validation mu-MSE, log. Arm = colour, seed = line."""
    import subprocess
    have = json.load(open(UG))
    nm = {"scrvb": r"scratch, $V/B$", "ftLvb": "one-loop $2\\to2$\npretrained, $V/B$"}
    col = {"scrvb": "orange", "ftLvb": "purple"}
    tls = {"scrvb": "--", "ftLvb": ":"}
    for k in range(4, 9):
        recs, arms = [], {}
        for a in nm:
            for s in (42, 43, 44):
                r = have.get(ug_tag(a, k, s))
                if r is None:
                    continue
                st, v = np.array(r["steps"], float), np.array(r["val"], float)
                ts, tl = np.array(r["tstep"], float), np.array(r["tloss"], float)
                edges = np.concatenate([[0], st])
                tb = [np.nanmean(tl[(ts > lo) & (ts <= hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
                for kind, y, ls, pn in (("v", v + SH, "-", 0), ("t", np.array(tb) + SH, tls[a], 0), ("m", r["mse"], "-", 1)):
                    n = f"{a}{kind}{s}"
                    arms[n] = {"label": nm[a] if kind == "m" and s == 42 else None, "color": col[a], "marker": None,
                               "line": ls, "lw": 1.2}
                    recs += [{"arm": n, "panel": pn, "x": float(x), "y": float(t)} for x, t in zip(st, y) if np.isfinite(t)]
        arms["key_sc"] = {"label": "train, scratch", "key": True, "color": "orange", "marker": None, "line": "--"}
        arms["key_ft"] = {"label": "train, pretrained", "key": True, "color": "purple", "marker": None, "line": ":"}
        spec = {"kind": "panels", "out": os.path.join(HERE, "figs_uuddg", f"uuddg_train_curves_d{k}"), "records": recs,
                "arms": arms, "xlabel": "training step", "sharey": False, "panel_loc": "lower left", "legend_panel": 1, "legend": "upper right",
                "panels": [{"label": r"$u\bar u\to d\bar d g$, one loop", "ylabel": r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle+9$",
                            "yscale": "log", "ylim": [1, 2e6]},
                           {"label": r"$u\bar u\to d\bar d g$, one loop", "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$",
                            "yscale": "log"}]}
        f = os.path.join(HERE, "data", "uuddg_specs", f"uuddg_train_curves_d{k}.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)
        for a in nm:   # numbers read from the plotted curves
            v = [np.array(have[ug_tag(a, k, s)]["val"], float) for s in (42, 43, 44)]
            m = [np.array(have[ug_tag(a, k, s)]["mse"], float) for s in (42, 43, 44)]
            print(f"d{k} {a}: val min {[round(float(x.min()), 2) for x in v]} end {[round(float(x[-1])) for x in v]}; "
                  f"mu-MSE min {[float('%.3g' % x.min()) for x in m]} end/min {[round(float(x[-1] / x.min()), 2) for x in m]} "
                  f"argmin step {[int(have[ug_tag(a, k, s)]['steps'][int(x.argmin())]) for s, x in zip((42, 43, 44), m)]}")


def draw_uuddg_mse():
    """Validation mu-MSE of the 30 u u~ -> d d~ g runs against step, one panel per D_train, with the checkpoint the
    selection kept (lowest validation NLL, best_step) marked: whether the NLL's rise is sigma or mu."""
    import subprocess
    have = json.load(open(UG))
    nm = {"scrvb": r"scratch, $V/B$", "ftLvb": "one-loop $2\\to2$\npretrained, $V/B$"}
    col = {"scrvb": "orange", "ftLvb": "purple"}
    recs, arms = [], {}
    for i, k in enumerate(range(4, 9)):
        for a in nm:
            for s in (42, 43, 44):
                r = have[ug_tag(a, k, s)]
                st, m = np.array(r["steps"], float), np.array(r["mse"], float)
                arms[f"{a}{s}"] = {"label": nm[a] if s == 42 else None, "color": col[a], "marker": None, "line": "-", "lw": 1}
                recs += [{"panel": i, "arm": f"{a}{s}", "x": float(x), "y": float(y)} for x, y in zip(st, m) if np.isfinite(y)]
                j = int(np.flatnonzero(st == r["best_step"])[0])
                arms[f"sel_{a}"] = {"label": None, "color": col[a], "marker": "o", "line": ""}
                recs.append({"panel": i, "arm": f"sel_{a}", "x": float(st[j]), "y": float(m[j])})
    arms["key_sel"] = {"label": "kept checkpoint", "key": True, "color": "grey", "marker": "o", "line": ""}
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs_uuddg", "uuddg_val_mse"), "records": recs, "arms": arms,
            "panels": [{"label": f"$D_{{\\rm train}}=10^{{{k / 2:g}}}$"} for k in range(4, 9)], "ncols": 3,
            "xlabel": "training step", "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$", "yscale": "log",
            "legend": "upper right", "panel_loc": "upper right"}
    f = os.path.join(HERE, "data", "uuddg_specs", "uuddg_val_mse.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def draw_uuddg_msefit():   # dup-ok: per-arm figures of two trainings (NLL against MSE), not the 30-run D_train panels
    """D831 (Joaquin 2026-12-05 'could you then try once training on mse fully, then doing the sigma refit at the
    end?'): per arm one figure, one panel per D_train, validation mu-MSE against step of the searched NLL cell (best
    trial and its seed reruns, solid) and of its MSE rerun (seed 42, dashed), each run's kept checkpoint marked."""
    import subprocess
    have = json.load(open(UG))
    import glob, shutil   # step 34: the sent version (old search bests) kept as _v1
    for f in glob.glob(os.path.join(HERE, "figs_uuddg", "uuddg_msefit_curves_*")):
        bn, e = os.path.basename(f).split(".", 1)
        if not bn.endswith("_v1") and not os.path.exists(os.path.join(HERE, "figs_uuddg", f"{bn}_v1.{e}")):
            shutil.copy2(f, os.path.join(HERE, "figs_uuddg", f"{bn}_v1.{e}"))
    # every D_train of D831 (repo-reviewer 2026-12-05: the 10^3.5/10^4-only cut dropped cells D831 covers), one file
    # per arm and D_train
    for a, lab, col, mcol in (("scrvb", "scratch", "orange", "blue"), ("ftLvb", "pretrained", "purple", "green")):
      for k in range(4, 9):
        recs, arms = [], {}
        for b, ls, sds, c in ((a + "propsrch", "-", (42, 43, 44), col), (a + "mse", "--", (42,), mcol)):   # step 34: the repaired cells
                for s in sds:
                    t = ug_tag(b, k, s)
                    r = have.get(t) if t else None
                    if not r:
                        continue
                    st, m = np.array(r["steps"], float), np.array(r["mse"], float)
                    arms[f"{b}{s}"] = {"label": None, "color": c, "marker": None, "line": ls, "lw": 1}
                    recs += [{"panel": 0, "arm": f"{b}{s}", "x": float(x), "y": float(y)} for x, y in zip(st, m) if np.isfinite(y)]
                    j = int(np.flatnonzero(st == r["best_step"])[0])
                    arms[f"sel_{b}"] = {"label": None, "color": c, "marker": "o" if ls == "-" else "s", "line": ""}
                    recs.append({"panel": 0, "arm": f"sel_{b}", "x": float(st[j]), "y": float(m[j])})
        arms["key_nll"] = {"label": f"{lab}, NLL$(\\mu,\\sigma)$", "key": True, "color": col, "marker": None, "line": "-"}
        arms["key_mse"] = {"label": f"{lab}, MSE, then $\\sigma$", "key": True, "color": mcol, "marker": None, "line": "--"}
        arms["key_seln"] = {"label": "kept, NLL", "key": True, "color": col, "marker": "o", "line": ""}
        arms["key_selm"] = {"label": "kept, MSE", "key": True, "color": mcol, "marker": "s", "line": ""}
        spec = {"kind": "panels", "out": os.path.join(HERE, "figs_uuddg", f"uuddg_msefit_curves_{a}_d{k}"), "records": recs,
                "arms": arms, "panels": [{"label": f"$D_{{\\rm train}}=10^{{{k / 2:g}}}$"}],
                "ncols": 1, "xlabel": "training step", "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$",
                "yscale": "log", "legend": "upper right", "panel_loc": "lower left"}
        f = os.path.join(HERE, "data", "uuddg_specs", f"uuddg_msefit_curves_{a}_d{k}.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def uuddg_collapse():
    """D820 outcome (d): per u u~ -> d d~ g run, where the NLL selection kept its checkpoint (best_step/T), the
    validation mu-MSE there over the run's own mu-MSE minimum (kept/min) and the NLL rise after its minimum
    (end - min, nats); collapsed = best_step/T < 0.43 and kept/min > 1.77 (q10 and q90 of the 411 2->2 runs,
    sigma_check.json). Writes data/uuddg_collapse.json, prints per cell."""
    have = json.load(open(UG))
    out = {}
    for a in UG_ARMS:
        for k in range(4, 9):
            for s in (42, 43, 44):
                t = ug_tag(a, k, s)
                r = have.get(t) if t else None
                if not r:
                    continue
                st, v, m = (np.array(r[x], float) for x in ("steps", "val", "mse"))
                j = int(np.flatnonzero(st == r["best_step"])[0])
                out[t] = {"arm": a, "k": k, "seed": s, "best_step": r["best_step"], "T": float(st[-1]),
                          "frac": float(st[j] / st[-1]), "kept_over_min": float(m[j] / np.nanmin(m)),
                          "nll_rise": float(v[-1] - np.nanmin(v))}
                out[t]["collapsed"] = out[t]["frac"] < 0.43 and out[t]["kept_over_min"] > 1.77
    json.dump({"src": "analysis/loop_transfer_uudd/train_curves.py uuddg-collapse", "runs": out},
              open(os.path.join(HERE, "data", "uuddg_collapse.json"), "w"), indent=0)
    for a in UG_ARMS:
        for k in range(4, 9):
            c = [x for x in out.values() if x["arm"] == a and x["k"] == k]
            if c:
                print(f"{a} d{k}: best_step/T {[round(x['frac'], 2) for x in c]}, kept/min mu-MSE "
                      f"{[round(x['kept_over_min'], 2) for x in c]}, NLL end-min {[round(x['nll_rise'], 1) for x in c]}, "
                      f"collapsed {sum(x['collapsed'] for x in c)} of {len(c)}")


def draw_uuddg_srch():
    """D820 (Joaquin 2026-12-05 'they meed optimizing', after 'Please show me the training curves for ddg 1 loop'):
    per D_train one figure, 2 x 2 panels against step: validation NLL (val_loss_no_reg + 9, log) and validation mu-MSE
    (log), scratch on top, pretrained below; the searched cell (best trial and its two seed reruns, solid) beside the
    fixed-lr cell (seeds 42-44, dashed grey); the kept checkpoint (NLL minimum) marked."""
    import subprocess
    have = json.load(open(UG))
    lab = {"scrvb": "$\\eta$ from law", "scrvbsrch": "$\\eta$, $B$ searched"}
    for k in range(4, 9):
        recs, arms = [], {}
        for row, (fx, sr, col) in enumerate((("scrvb", "scrvbsrch", "orange"), ("ftLvb", "ftLvbsrch", "purple"))):
            for a, c, ls in ((fx, "grey", "--"), (sr, col, "-")):
                for s in (42, 43, 44):
                    t = ug_tag(a, k, s)
                    r = have.get(t) if t else None
                    if not r:
                        continue
                    st, v, m = (np.array(r[x], float) for x in ("steps", "val", "mse"))
                    j = int(np.flatnonzero(st == r["best_step"])[0])
                    for q, y in ((0, v + SH), (1, m)):
                        pn = 2 * row + q
                        n = f"{a}{s}"
                        arms[n] = {"label": None, "color": c, "marker": None, "line": ls, "lw": 1}
                        recs += [{"arm": n, "panel": pn, "x": float(x), "y": float(w)} for x, w in zip(st, y) if np.isfinite(w)]
                        arms[f"sel_{a}"] = {"label": None, "color": c, "marker": "o", "line": ""}
                        recs.append({"arm": f"sel_{a}", "panel": pn, "x": float(st[j]), "y": float(y[j])})
        arms["key_fx"] = {"label": lab["scrvb"], "key": True, "color": "grey", "marker": None, "line": "--"}
        arms["key_sc"] = {"label": "scratch, " + lab["scrvbsrch"], "key": True, "color": "orange", "marker": None, "line": "-"}
        arms["key_ft"] = {"label": "pretrained, " + lab["scrvbsrch"], "key": True, "color": "purple", "marker": None, "line": "-"}
        arms["key_sel"] = {"label": "kept checkpoint", "key": True, "color": "grey", "marker": "o", "line": ""}
        nll, mse = r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle+9$", r"$\langle(\mu-y)^2\rangle_{\rm val}$"
        spec = {"kind": "panels", "out": os.path.join(HERE, "figs_uuddg", f"uuddg_srch_train_curves_d{k}"),
                "records": recs, "arms": arms, "xlabel": "training step", "sharey": False, "ncols": 2,
                "panel_loc": "lower left", "legend_panel": 1, "legend": "upper right",
                "panels": [{"label": "scratch", "ylabel": nll, "yscale": "log"},
                           {"label": "scratch", "ylabel": mse, "yscale": "log"},
                           {"label": "pretrained", "ylabel": nll, "yscale": "log"},
                           {"label": "pretrained", "ylabel": mse, "yscale": "log"}]}
        f = os.path.join(HERE, "data", "uuddg_specs", f"uuddg_srch_train_curves_d{k}.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["uuddg-collapse"]:
        uuddg_collapse(); sys.exit()
    if sys.argv[1:] == ["uuddg-srch-draw"]:
        draw_uuddg_srch(); sys.exit()
    if sys.argv[1:] == ["uuddg-msefit"]:
        draw_uuddg_msefit(); sys.exit()
    if sys.argv[1:] == ["uuddg-mse"]:
        draw_uuddg_mse(); sys.exit()
    if sys.argv[1:] == ["uuddg-collect"]:
        collect_uuddg(); sys.exit()
    if sys.argv[1:] == ["uuddg-draw"]:
        draw_uuddg(); sys.exit()
    if sys.argv[1:] == ["short-draw"]:
        draw_short(); sys.exit()
    if sys.argv[1:] == ["sigcheck"]:
        sigcheck(); sys.exit()
    if sys.argv[1:2] == ["cells"]:
        collect_cells(sys.argv[2]); sys.exit()
    if sys.argv[1:] == ["cells-draw"]:
        draw_cells(); sys.exit()
    if sys.argv[1:] == ["collect"]:
        collect(); sys.exit()
    if sys.argv[1:] == ["cost"]:
        cost(); sys.exit()
    D = json.load(open(OUT))
    report(D)
    import plot_style as ps
    draw_pre(D, ps)
    draw_targets(D, ps)
