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
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME, best   # noqa: E402

OUT = os.path.join(HERE, "data", "train_curves.json")
PRE = {"T s42": "ltu_pre_slim_T/trial_0000", "T s43": "ltu_pre_slim_T/trial_0001", "TL1": "ltu_pre_slim_TL1/trial_0000",
       "TL2": "ltu_pre_slim_TL2/trial_0000", "TL3": "ltu_pre_slim_TL3/trial_0000"}

REMOTE = r'''
import json, os, sys
out = {}
for a in sys.argv[1:]:
    d, res = (a.split("@") + [""])[:2]
    if not res:   # a detached pretraining: its result file is the one whose run_dir is d
        import glob
        res = next((f for f in glob.glob(f"sweeps/{d.split('/')[0]}/results/*.json")
                    if json.load(open(f)).get("run_dir", "").rstrip("/").endswith(d)), "")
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
                s = f"{FAM}{a}_{p}_d{k}"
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


YL = r"$\langle (y_{\rm pred}-y_{\rm true})^2/2\sigma^2+\ln\sigma\rangle_{\rm val}$"
LOOP = {"ee_uu_nlo": r"$e^+e^-\to u\bar u$, one loop", "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$, one loop",
        "uubar_ZZ_nlo": r"$u\bar u\to ZZ$, one loop", "uubar_ttbar_qcdborn_nlo": r"$u\bar u\to t\bar t$, one loop"}
PRE_STEPS = 64000


def draw_pre(D, ps):
    """per-process validation NLL against step: tree-level processes grey, each one-loop process its colour."""
    col = dict(zip(LOOP, (ps.C.vermillion, ps.C.blue, ps.C.green, ps.C.orange)))
    for base, keys in (("ltr_trainpre_T", ("T s42", "T s43")), ("ltr_trainpre_TL", ("TL1", "TL2", "TL3"))):
        fig, axs = ps.figure(ncols=len(keys)) if len(keys) == 2 else ps.figure(nrows=3)
        for ax, k in zip(np.ravel(axs), keys):
            pv = D["data"][D["runs"][k]]["proc_val_losses_no_reg"]
            if k.startswith("T s"):   # the two seeds of the tree-level pretraining, told apart
                ax.plot([], [], color="none", label=f"tree-level pretraining, seed {k[3:]}")
            tree = [p for p in pv if p not in LOOP]
            for i, p in enumerate(tree):
                c = pv[p]
                ax.plot(PRE_STEPS / len(c) * np.arange(1, len(c) + 1), c, color=ps.C.grey, alpha=0.6,
                        label=f"{len(tree)} tree-level processes" if i == 0 else None)
            for p in LOOP:
                if p in pv:
                    c = pv[p]
                    ax.plot(PRE_STEPS / len(c) * np.arange(1, len(c) + 1), c, color=col[p], label=LOOP[p])
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xlabel("training step"); ax.set_ylabel(YL)
            ps.legend(ax, "upper right")
        ps.save(fig, os.path.join(HERE, "figs", base))


def draw_targets(D, ps):
    """per target, one panel per network: the validation NLL of the best run at each D_train, colour = log10 D_train."""
    import matplotlib as mpl
    cmap = mpl.colors.ListedColormap(ps.sequence(len(KS)))
    norm = mpl.colors.BoundaryNorm(np.arange(len(KS) + 1) * 0.5 + KS[0] / 2 - 0.25, cmap.N)
    for p in PROBES:
        fig, axs = ps.figure(ncols=2, nrows=2)
        for ax, a in zip(np.ravel(axs), ARMS):
            for i, k in enumerate(KS):
                r = D["data"].get(D["runs"].get(f"{p}/{a}/d{k}"))
                if r is None:
                    continue
                c = r["val_curve"]
                ax.plot(r["validate_every"] * np.arange(1, len(c) + 1), c, color=cmap(i))
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xlabel("training step"); ax.set_ylabel(YL)
            ax.plot([], [], color=ps.C.grey, label=NAME[a])   # the panel's network; the colour bar gives D_train
            # ps.make_room does not grow a symlog axis: three more decades on top and two below keep the legend and the process label off the curves
            y = np.concatenate([l.get_ydata() for l in ax.lines if len(l.get_ydata())])
            ax.set_ylim(-10 ** (np.ceil(np.log10(max(-np.nanmin(y), 1.0))) + 2), 10 ** (np.ceil(np.log10(max(np.nanmax(y), 1.0))) + 3))
            ps.legend(ax, "upper right")
            ps.process_label(ax, LAB[p], loc="lower left")
            ps.colorbar(ax, mpl.cm.ScalarMappable(norm=norm, cmap=cmap), r"$\log_{10} D_{\rm train}$", ticks=[k / 2 for k in KS])
        ps.save(fig, os.path.join(HERE, "figs", f"ltr_train_{p}"))


def report(D):
    """per run: where its validation NLL is lowest and how far it ends above that (the read is at the lowest)."""
    for key, run in D["runs"].items():
        r = D["data"][run]
        v = np.array(r["val_curve"] if "val_curve" in r else r["val_loss_no_reg"])
        ve = r.get("validate_every") or PRE_STEPS / len(v)
        i = int(np.argmin(v))
        print(f"{key:36s} min {v[i]:9.3g} at step {int((i + 1) * ve):6d} of {int(len(v) * ve):6d}, "
              f"end {v[-1]:9.3g} (+{v[-1] - v[i]:.3g})")


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect(); sys.exit()
    D = json.load(open(OUT))
    report(D)
    import plot_style as ps
    draw_pre(D, ps)
    draw_targets(D, ps)
