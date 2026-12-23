#!/usr/bin/env python3
"""Does a KIT run's validation fall together with its training (kit_benchmark step 15, D421: "Good HPs, in particular
lr, behave like the first ones")? analysis/data_saving/curve_quality.py's measure, read on the KIT runs.

The KIT runs are HETEROSC: the curves they kept are the validation NLL (the log's "Val loss: x | step n" lines, EMA-free)
and the per-batch training NLL (train_steps.npz `loss`, live weights), both of NLL = r^2/(2 sigma^2) + ln sigma. Their
val mu-MSE curve was never written (no training.result_path in job_kit.sh). curve_quality's ratios of MSEs become
differences of NLLs: with sigma tracking the residuals (sigma^2 = MSE) NLL = 1/2 + 1/2 ln MSE, so a factor F in MSE is
1/2 ln F nats. Per run, on running-median-3 curves (the training NLL first reduced to its median over each validation
interval, the first interval dropped):
  separation  (v - t at the end) - min (v - t), good <= 1/2 ln 3 = 0.55 nats (curve_quality's factor 3);
  end_up      v_end - min v,                   good <= 1/2 ln 2 = 0.35 nats (factor 2).
An estimate: it assumes sigma tracks the residuals; a sigma collapse (sigma far below the residuals) raises the NLL
without the mu-MSE, so a failing NLL curve can still hide a sound mu-MSE curve (the best checkpoint is chosen on it).

    python tools/kit_curves.py collect --out analysis/kit_benchmark/data/kit_curves.json [--site lxplus]   (reads CC)
    python tools/kit_curves.py read analysis/kit_benchmark/data/kit_curves.json [--figs analysis/kit_benchmark/figs]
    python tools/kit_curves.py sweep kit_hpo_uug_plain kit_hpo_ttvirt_thr --out analysis/kit_benchmark/data/kit_hpo.json
        (step 15's searches, driven by sweep/drive.py: the trials in sweeps_local/<name>/results, their curves read on CC: per trial its HPs, best val mu-MSE and curve_quality on the mu-MSE curves
         val_mse_curve / train_eval_mse_curve; chosen = the lowest best val among the good trials;
         a name <site>:<name> is a sweep_manager search, its results and checkpoint_index.json read on that site)
    python tools/kit_curves.py runs <run dir> ... [--control NAME=<sweep json>#<search>#<trial file>] --out <json>
        (curve_quality on KIT runs' mu-MSE curves, result.json on CC; controls from a `sweep` output); runsfig <json> <names> --out <base>
    python tools/kit_curves.py raw '<run glob>' --out <json>; rawread <json>; rawfig <json> <run>=<label> ... --out <base>
        (per-step training loss as logged, the log's validations, result.json's val_curve and train_eval curve; the
         curve test on val_curve against train_eval_loss_no_reg_curve: same EMA weights, no L2, every point)
    python tools/kit_curves.py sweepfig analysis/kit_benchmark/data/kit_hpo.json --out analysis/kit_benchmark/figs/kit_hpo
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BAR = {"separation": 0.5 * np.log(3.0), "end_up": 0.5 * np.log(2.0)}

SITE = r'''
import glob, json, os, re
import numpy as np, yaml
out = {}
for d in sorted(glob.glob("runs/kit/kit_A*")):
    log = os.path.join(d, "out_0.log")
    if not (os.path.exists(log) and os.path.exists(d + "/train_steps.npz") and os.path.exists(d + "/config.yaml")):
        continue
    vs, vv, every = [], [], None
    for l in open(log, errors="replace"):
        if "Finished training" in l or "Creating new experiment" in l and vs:
            break
        m = re.search(r"Val loss: (\S+) \| step (\d+)", l)
        if m:
            vs.append(int(m.group(2))); vv.append(float(m.group(1)))
        m = re.search(r"validating every (\d+) steps", l)
        if m:
            every = int(m.group(1))
        # a multi-dataset run (the joint Z+ng parents n<=2, n<=3) logs "Val loss (combined): .. | val_loss_no_reg: x |"
        # with no step: its validations fall every `every` steps
        m = re.search(r"Val loss \(combined\): \S+ \| val_loss_no_reg: (\S+)", l)
        if m:
            vs.append((len(vs) + 1) * every); vv.append(float(m.group(1)))
    it = (yaml.safe_load(open(d + "/config.yaml")).get("training") or {}).get("iterations")
    vs = [min(s, it) for s in vs] if it else vs   # the counted multi-dataset steps: the last validation is the last step
    z = np.load(d + "/train_steps.npz")
    st, lo = z["step"], z["loss"]
    tr, prev = [], 0
    for s in vs:                      # median training NLL over the validation interval (prev, s]
        sel = lo[(st > prev) & (st <= s) & np.isfinite(lo)]
        tr.append(float(np.median(sel)) if len(sel) else None); prev = s
    c = yaml.safe_load(open(d + "/config.yaml"))
    t, f = c.get("training", {}), c.get("fine_tune", {}) or {}
    out[os.path.basename(d)] = {"lr": t.get("lr"), "lr_scale": f.get("lr_scale"), "warmup_frac": t.get("cosanneal_warmup_frac"),
                                "iterations": t.get("iterations"), "select": t.get("heterosc_select"),
                                "steps": vs, "val": vv, "train": tr}
print("KITCURVES " + json.dumps(out))
'''

# the runs step 15 names, by their run directory (registry id in the comment)
NAMED = {"c15b3337": "kit_A_ee_uug_me2_n100000_t8000_softpair",
         "c364a7ae": "kit_A_ee_uugg_me2_n100000_t8000_softpair",
         "f21fa163": "kit_A_ee_tt_virt_finite_n100000_t8000_softpair",
         "3fc1016a": "kit_A_ee_tt_virt_finite_n100000_t8000_softpairthr",
         "203a274f": "kit_A_ee_uug_me2_n100000_t8000_softpair_plain",
         "7b891d10": "kit_A_ee_uug_me2_n100000_t8000_softpair_plain_logskip",
         "eb870ad4": "kit_A_ee_tt_virt_finite_n100000_t8000_softpairthr_logskip",
         "95be8db2": "kit_A_ee_uug_me2_n100000_t8000_softpair_gmax4",
         "88b9334a": "kit_A_ee_uugg_me2_n100000_t8000_softpair_gmax4",
         "c4fc1d6f": "kit_A_ee_uug_me2_n100000_t8000_softpair_plain_logskiplin",
         "6bc05a40": "kit_A_ee_tt_virt_finite_n100000_t8000_softpairthr_logskiplin",
         # step 18: asymptotic-factor arms (A1 on the control's inputs, A2 no log inputs + gamma <= 4) and the uugg control
         "d5fb3d78": "kit_A_ee_uug_me2_n100000_t8000_softpair_asym",
         "3bbda50a": "kit_A_ee_uug_me2_n100000_t8000_asym_cont",
         "fec28926": "kit_A_ee_uugg_me2_n100000_t8000_softpair_plain",
         "1ad20d13": "kit_A_ee_uugg_me2_n100000_t8000_softpair_plain_asym",
         "602ce14f": "kit_A_ee_uugg_me2_n100000_t8000_asym_cont",
         "09576b49": "kit_A_ee_tt_virt_finite_n100000_t8000_softpairthr_asym_plainlog",
         "5ce19348": "kit_A_ee_tt_virt_finite_n100000_t8000_asym_cont_plainlog"}


def smooth(x):
    x = np.asarray(x, float)
    return np.array([np.nanmedian(x[max(i - 1, 0):i + 2]) for i in range(len(x))])


def quality(v, t, drop_first=True, settled=False):
    """separation and end_up in nats on running-median-3 NLL curves; None entries (no training step: an empty
    interval, a fine-tune's step-0 validation) dropped, and the first interval with a training median too: that
    median spans the run's steepest fall (a fine-tune's from the parent's unmapped head, e.g. pre_catft_A4_r3 u ubar
    g: training median 238.9 nats over steps 1-36 against validation 18.6 at step 36) against validation at its end,
    so its gap is no measure of separation (preproc_settle step 13)."""
    ok = [i for i in range(len(v)) if t[i] is not None and np.isfinite(v[i])][1 if drop_first else 0:]
    lv, lt = smooth([v[i] for i in ok]), smooth([t[i] for i in ok])
    g = lv - lt
    # settled (the like-for-like pair): the gap's minimum only from where the training-event loss is within the
    # separation bar of its end; before that both losses fall from the parent's unmapped head (pre_zngft1_A0_d1000:
    # 8.5e9 nats at step 1, the two 2e8 apart) and their gap measures the transient, not an overfit
    s = int(np.flatnonzero(lt <= lt[-1] + BAR["separation"])[0]) if settled else 0
    q = {"separation": float(g[-1] - g[s:].min()), "end_up": float(lv[-1] - lv.min()), "gap_min_i": ok[s + int(np.argmin(g[s:]))],
         "v_min": float(lv.min()), "v_min_step": None, "v_end": float(lv[-1])}
    q["well"] = bool(q["separation"] <= BAR["separation"] and q["end_up"] <= BAR["end_up"])
    return q


def read(path, figs=None):
    d = json.load(open(path))
    rows = []
    for run, e in sorted(d.items()):
        if len(e["val"]) < 4:
            continue
        q = quality(e["val"], e["train"])
        q["v_min_step"] = e["steps"][int(np.argmin(smooth(e["val"])))]
        rid = next((k for k, v in NAMED.items() if v == run), "")
        rows.append(dict(run=run, id=rid, lr=e["lr"], lr_scale=e["lr_scale"], **q))
    print(f"good = separation <= {BAR['separation']:.2f} and end_up <= {BAR['end_up']:.2f} nats (NLL)")
    for r in rows:
        print(f"{r['id']:8s} {r['run']:62s} lr {r['lr']} x{r['lr_scale']}  sep {r['separation']:7.2f}  "
              f"end_up {r['end_up']:8.2f}  vmin {r['v_min']:6.2f}@{r['v_min_step']}  " + ("good" if r["well"] else "BAD"))
    lrs = sorted({(r["lr"], r["lr_scale"]) for r in rows}, key=str)
    for lr in lrs:
        g = [r for r in rows if (r["lr"], r["lr_scale"]) == lr]
        print(f"lr {lr[0]} x{lr[1]}: {sum(r['well'] for r in g)} of {len(g)} good")
    json.dump({"bars_nats": BAR, "rows": rows}, open(path.replace(".json", "_read.json"), "w"), indent=1)
    if figs:
        plot(d, figs)
    return rows


def curve_panel(ax, e):
    """one run's validation and training NLL against step (running median of 3), each minus the lowest point of the two,
    on a symlog axis (linear below 1 nat, logarithmic above) so every point shows, the early 1e3-nat intervals included"""
    import plot_style as ps
    st = np.array(e["steps"])
    tr = smooth(np.array([np.nan if x is None else x for x in e["train"]], float))
    va = smooth(e["val"])
    lo = np.nanmin(np.r_[va, tr])
    ax.plot(st, va - lo, color=ps.C.vermillion, label="validation")
    ax.plot(st, tr - lo, color=ps.C.blue, linestyle="--", label="training")
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.0)
    ax.set_ylim(0, None)
    ax.set_xlabel("training step"); ax.set_ylabel("het. loss above its lowest")


def plot(d, figs):
    """kit_curves_nll: the four KIT controls' validation and training NLL against step (running median of 3), curve_panel's
    symlog axis above the lowest point (the late rises, up to +2800 nats on u u~ g g, included)."""
    import plot_style as ps
    four = ("c15b3337", "203a274f", "c364a7ae", "3fc1016a")
    lab = {"c15b3337": r"$e^+e^-\to u\bar u g$, $T$", "203a274f": r"$e^+e^-\to u\bar u g$, $|\mathcal{M}|^2$",
           "c364a7ae": r"$e^+e^-\to u\bar u gg$, $T$", "3fc1016a": r"$e^+e^-\to t\bar t$, $V$"}
    fig, axs = ps.figure(ncols=2, nrows=2)
    for ax, rid in zip(axs.ravel(), four):
        e = d[NAMED[rid]]
        curve_panel(ax, e)
        ps.process_label(ax, lab[rid])
    ps.legend(axs[1, 1], "lower left")
    ps.save(fig, os.path.join(figs, "kit_curves_nll"))


def plot_runs(d, runs, base):
    """one figure <base>, one panel per run in the order given (two columns): its validation and training NLL against
    step (running median of 3) on curve_panel's symlog axis; one legend, in the spare
    cell when the count is odd, else in the first panel's lower left; a run given as <run>=<label> gets that panel label"""
    import plot_style as ps
    fig, axes = ps.figure(min(2, len(runs)), (len(runs) + 1) // 2, squeeze=False)
    for ax, run in zip(axes.flat, runs):
        run, _, lab = run.partition("=")
        curve_panel(ax, d[run])
        if lab:
            ps.process_label(ax, lab)
    if len(runs) % 2:
        ps.legend_cell(axes.flat[len(runs)], [axes.flat[0]])
    else:
        ps.legend(axes.flat[0], "lower left")   # the process label holds the upper right
    print(ps.save(fig, base))


RAW_SITE = r'''
import glob, json, os, re, sys
import numpy as np, yaml
out = {}
for d in sorted(glob.glob(sys.argv[1])):
    # a drive.py trial (runs/<sweep>/trial_<hp>) keeps its result json in sweeps/<sweep>/results/hp<hp>_t<T>_<ts>.json
    rj = [d + "/result.json"] if os.path.exists(d + "/result.json") else sorted(glob.glob(
        "sweeps/%s/results/hp%s_t*.json" % (os.path.basename(os.path.dirname(d)), os.path.basename(d)[6:])))
    if not rj:
        continue
    j = json.load(open(rj[-1]))
    z = np.load(d + "/train_steps.npz")
    vs, vv = [], []
    for l in open(d + "/out_0.log", errors="replace"):
        if "Finished training" in l:
            break
        m = re.search(r"Val loss: (\S+) \| step (\d+)", l)
        if m:
            vs.append(int(m.group(2))); vv.append(float(m.group(1)))
    c = yaml.safe_load(open(d + "/config.yaml")); t = c["training"]; m = c.get("model", {})
    out[os.path.basename(d)] = {
        "step": z["step"].tolist(), "loss": z["loss"].tolist(), "npz_keys": list(z.files),
        "log_steps": vs, "log_val": vv, "val_curve": j.get("val_curve"),
        "train_eval": j.get("train_eval_loss_no_reg_curve"),
        "every": t.get("validate_every_n_steps"), "reg": t.get("regularization_lambda"), "ema": c.get("ema"),
        "track_train_eval": t.get("track_train_eval"), "train_eval_n": c.get("evaluation", {}).get("train_subsample"),
        "context_dim": m.get("context_dim"), "dropout": (m.get("net") or {}).get("dropout", m.get("dropout")),
        "context_dropout": m.get("context_dropout"), "loss_type": t.get("loss"),
        "loss_agg": t.get("loss_aggregation", "geometric_mean"), "val_agg": t.get("val_aggregation", "geometric_mean")}
print("KITRAW " + json.dumps(out))
'''


def raw_collect(pattern, out, site="ccin2p3"):
    """per run matching `pattern` on the site: the per-step training loss as logged (train_steps.npz loss: live
    weights, L2 term included), the log's validation loss (EMA weights, no L2), result.json's val_curve and
    train_eval_loss_no_reg_curve (the same EMA weights, no L2, evaluation.train_subsample fixed training events)"""
    from analysis.common.readers import site_python
    json.dump(site_python(RAW_SITE, [f"'{pattern}'"], "KITRAW", site=site), open(out, "w"))
    print(f"-> {out}")


def eval_steps(e):
    """the steps of result.json's curves: the log's last validation steps when there are enough, else every-th steps"""
    n = len(e["val_curve"])
    return e["log_steps"][-n:] if len(e["log_steps"]) >= n else [(i + 1) * e["every"] for i in range(n)]


def train_pair(e):
    """the training curve paired with val_curve: train_eval, or, in a run whose per-batch training loss has
    validation's weights and loss (no EMA, no L2, no dropout, no context, and the same aggregation over processes:
    HETEROSC, or loss_aggregation = val_aggregation), the per-batch loss's median over each validation interval
    (preproc_settle step 4, FA-lxplus-e27bd191, a joint run whose result.json kept no train_eval curve); a field the
    collector did not record refuses"""
    if e.get("train_eval"):
        return e["train_eval"], "train_eval"
    same = (e.get("ema") is False and not e.get("reg") and not e.get("dropout") and "context_dropout" in e
            and not (e.get("context_dim") and e["context_dropout"])
            and (e.get("loss_type") == "HETEROSC" or (e.get("loss_agg") and e.get("loss_agg") == e.get("val_agg"))))
    if not same or not e.get("loss"):
        return None, None
    st, L, prev, t = np.asarray(e["step"]), np.asarray(e["loss"], float), 0, []
    for s in eval_steps(e)[-len(e["val_curve"]):]:   # the interval (prev, s] by step, as the site collector reads it
        sel = L[(st > prev) & (st <= s) & np.isfinite(L)]
        t.append(float(np.median(sel)) if len(sel) else None); prev = s
    return t, "batch median"


def raw_read(data):
    """the curve test on the like-for-like pair (val_curve against train_eval_loss_no_reg_curve: both EMA weights,
    no L2), every point kept (no interval median, hence no first interval to drop)"""
    d = json.load(open(data))
    rows = {}
    for run, e in sorted(d.items()):
        t, src = train_pair(e)
        if not t:
            print(f"{run}: no train_eval curve")
            continue
        v = np.asarray(e["val_curve"], float)
        q = quality(v, t, drop_first=False, settled=True)
        g = smooth(v) - smooth(t)
        # the gap's own course (an overfit widens it steadily; a spiky run moves it both ways) and the validation
        # rises above the separation bar between two evaluations
        q.update(train_curve=src, gap_min_step=int(eval_steps(e)[q.pop("gap_min_i")]),
                 gap_median_second_half=float(np.median(g[len(g) // 2:])),
                 val_rises_over_bar=int(np.sum(np.diff(v) > BAR["separation"])))
        rows[run] = q
        print(f"{run:70s} sep {q['separation']:6.2f}  end_up {q['end_up']:6.2f}  " + ("good" if q["well"] else "BAD")
              + f"  ({src}; gap min at step {q['gap_min_step']}, median gap 2nd half {q['gap_median_second_half']:.2f},"
              f" {q['val_rises_over_bar']} val rises > {BAR['separation']:.2f})")
    print(f"{sum(q['well'] for q in rows.values())} of {len(rows)} good")
    json.dump({"bars_nats": BAR, "rows": rows}, open(data.replace(".json", "_read.json"), "w"), indent=1)


def raw_fig(data, runs, base):
    """one panel per run (two columns): the training loss as logged at every step, the validation loss and the
    training-event loss at the validation's weights at each validation, against step, raw, on a symlog y axis when a value passes 30"""
    import plot_style as ps
    d = {k: v for f in data.split(",") for k, v in json.load(open(f)).items()}   # several collections, comma-separated
    fig, axes = ps.figure(min(2, len(runs)), (len(runs) + 1) // 2, squeeze=False)
    for ax, run in zip(axes.flat, runs):
        run, _, lab = run.partition("=")
        e = d[run]
        es = eval_steps(e)
        ax.plot(e["step"], e["loss"], color=ps.C.blue, lw=0.5, label="training, per batch")
        # the log's validations, step 0 (the parent before any fine-tune step) included
        if e["log_steps"]:
            ax.plot(e["log_steps"], e["log_val"], color=ps.C.vermillion, marker="o", ms=2.5, label="validation")
        else:
            ax.plot(es, e["val_curve"], color=ps.C.vermillion, marker="o", ms=2.5, label="validation")
        t, src = train_pair({**e, "reg": 0})   # an L2 term stays in the per-batch loss, as raw_jumps keeps it
        ax.plot(es, t, color=ps.C.green, marker="s", ms=2, ls="--",
                label="training, as validation" if src == "train_eval" else "training, interval median")
        if max(np.nanmax(e["loss"]), np.nanmax(e["log_val"] or [0])) > 30:   # a curve within 30 reads on a plain axis
            # linear within 10 of zero, where the curves end; logarithmic above, where the first steps sit
            ax.set_yscale("symlog", linthresh=10.0, linscale=3.0)
        ax.set_xlabel("training step"); ax.set_ylabel(r"$\langle r^2/2\sigma^2+\log\sigma\rangle$")
        if lab:
            ps.process_label(ax, lab, loc="lower left")   # make_room moves the curves' tail above it
    ps.legend(axes.flat[0], "upper right")
    print(ps.save(fig, base))


SWEEP_SITE = r'''
import base64, json, os, sys
out = {}
# the trials drive.py observed: [name, file, result_path, run_dir] each, from sweeps_local/<name>/results (local)
for name, fname, f, rd in json.loads(base64.b64decode(sys.argv[1])):
    rows = out.setdefault(name, [])
    try:
        j = json.load(open(f))
    except Exception:
        continue
    hp = {}
    if os.path.exists(rd + "/config.yaml"):
        import yaml
        c = yaml.safe_load(open(rd + "/config.yaml")); t = c.get("training", {})
        hp = {f"training.{k}": t.get(k) for k in ("lr", "batchsize", "muon_weight_decay", "regularization_lambda",
                                                  "cosanneal_warmup_frac", "cosanneal_eta_min", "ema_decay", "scheduler")}
        hp["ema"] = c.get("ema")
    rows.append({"file": fname, "hp": hp,
                 "val_loss": j.get("val_loss"), "best_step": j.get("best_step"), "run_dir": rd,
                 "val": j.get("val_mse_curve"), "train": j.get("train_eval_mse_curve"), "steps": j.get("val_steps")})
print("KITHPO " + json.dumps(out))
'''


SWEEP_LIST = r'''
import glob, json, os, sys, yaml
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "sweep"))
import siteconf
from run_trial import _sweep_dirs
# a sweep_manager search: results/hp<idx>_t<T>_<ts>.json in its sweep dir, the run dir from checkpoint_index.json
rows = []
for name in sys.argv[1:]:
    cfg = siteconf.resolve(yaml.safe_load(open(f"sweep/sweep_config_{name}.yaml")))
    afs, eos = _sweep_dirs(cfg, name)
    ci = os.path.join(afs, "checkpoint_index.json")
    idx = json.load(open(ci)) if os.path.exists(ci) else None   # None: detached trials (trial_job.sh --detached), no index
    for f in sorted(glob.glob(os.path.join(eos, "results", "*.json"))):
        h = str(int(os.path.basename(f)[2:6]))
        if idx is None:
            rows.append([name, os.path.basename(f), f, os.path.join(os.getcwd(), "runs", name, "trial_%04d" % int(h))])
        elif h in idx:   # a result without its index entry is a trial that did not finish its observe
            rows.append([name, os.path.basename(f), f, idx[h]["run_dir"]])
print("SWEEPLIST " + json.dumps(rows))
'''
# one site read lists the named searches (argv[2:]) and reads their trials with the driven rows (argv[1]): a CC read is
# a CPU job whose output a later call reads once, so two reads per site in one call never both finish
SWEEP_ALL = (SWEEP_LIST.replace("sys.argv[1:]", "sys.argv[2:]").replace('print("SWEEPLIST " + json.dumps(rows))', "")
             + SWEEP_SITE.replace("json.loads(base64.b64decode(sys.argv[1]))", "json.loads(base64.b64decode(sys.argv[1])) + rows"))


def sweep_read(names, out):
    """Per search: each trial's curve_quality (separation, end_up on the mu-MSE curves) and best val; the chosen trial."""
    sys.path.insert(0, os.path.join(ROOT, "analysis", "data_saving"))
    from curve_quality import quality as q_mse
    from analysis.common.readers import site_python
    import base64, glob
    # drive.py keeps each observed trial's RESULT_JSON locally; its result_path (the curves) and run_dir are on the
    # site that ran it (driver_state.json's trial "site")
    todo = {}
    by = {}   # <site>:<name>, a sweep_manager search: its state and results on that site, one read per site
    for n in [n for n in names if ":" in n]:
        by.setdefault(n.split(":", 1)[0], []).append(n.split(":", 1)[1])
    for n in [n.split(":", 1)[1] if ":" in n else n for n in names]:
        if not os.path.exists(os.path.join(ROOT, "sweeps_local", n, "driver_state.json")):
            continue
        st = json.load(open(os.path.join(ROOT, "sweeps_local", n, "driver_state.json")))["trials"].values()
        where = {(t["hp_idx"], t["t_steps"]): t["site"] for t in st if t["status"] == "observed"}
        for f in sorted(glob.glob(os.path.join(ROOT, "sweeps_local", n, "results", "*.json"))):
            j = json.load(open(f))
            todo.setdefault(where[(j["hp_idx"], j["t_steps"])], []).append(
                [n, os.path.basename(f), j["result_path"], j["run_dir"]])
    d = {n.split(":", 1)[-1]: [] for n in names}
    for site in set(todo) | set(by):
        try:
            got = site_python(SWEEP_ALL, [base64.b64encode(json.dumps(todo.get(site, [])).encode()).decode()]
                              + by.get(site, []), "KITHPO", site=site)
        except SystemExit as e:
            if "runs as a CPU job" in str(e):   # CC's job not ended yet: the caller calls again
                raise
            # a site that cannot be read (down, token expired) costs only its own trials, named here, never the read
            print(f"{site}: NOT READ, its trials are missing: " + ", ".join(f"{x[0]}/{x[1]}" for x in todo.get(site, []))
                  + f" ({str(e)[-160:]})")
            continue
        for n, r in got.items():
            d[n] += [dict(x, site=site) for x in r]
        # a result json the site no longer holds (e.g. moved to an archive) is named, never dropped silently
        seen = {(n, x["file"]) for n, r in got.items() for x in r}
        lost = [f"{x[0]}/{x[1]}" for x in todo.get(site, []) if (x[0], x[1]) not in seen]
        if lost:
            print(f"{site}: MISSING result json (curves not read): " + ", ".join(lost))
    for name, rows in d.items():
        for r in rows:
            if r["val"] and r["train"]:
                r.update(q_mse(r["val"], r["train"]))
        good = [r for r in rows if r.get("well") and r["val_loss"] is not None]
        ch = min(good, key=lambda r: r["val_loss"]) if good else None
        print(f"{name}: {len(rows)} trials, {len(good)} good; chosen {ch and ch['file']}")
        for r in sorted(rows, key=lambda r: r["val_loss"] if r["val_loss"] is not None else 1e99):
            lr, bs = (r["hp"] or {}).get("training.lr"), (r["hp"] or {}).get("training.batchsize")
            print(f"  {r['file']:28s} lr {lr} batch {bs}  best val {r['val_loss']}  sep {r.get('separation', float('nan')):.3g}  "
                  f"end_up {r.get('end_up', float('nan')):.3g}  " + ("good" if r.get("well") else "BAD")
                  + ("  <- chosen" if r is ch else ""))
        d[name] = {"trials": rows, "chosen": ch and ch["file"]}
    json.dump(d, open(out, "w"), indent=1)


SWEEP_LAB = {"kit_hpo_uug_plain": r"$u\bar u g$, $|\mathcal{M}|^2$", "kit_hpo_uug_T": r"$u\bar u g$, $T$",
             "kit_hpo_uugg_T": r"$u\bar u gg$, $T$", "kit_hpo_ttvirt_thr": r"$t\bar t$, $V$"}
OLD_LR = 0.0118605  # the KIT controls' lr (8000 cosine steps)


def sweep_fig(data, base):
    """<base>_lr: per search (2x2) each trial's best validation mu-MSE against its lr, good/bad by curve_quality, the
    lowest marked; <base>_curves: per search the validation and training mu-MSE curves of the lowest trial and of the
    chosen one (lowest among the good) when it differs."""
    import plot_style as ps
    import matplotlib.pyplot as plt
    d = json.load(open(data))
    names = [n for n in SWEEP_LAB if n in d]
    fig, axs = ps.figure(ncols=2, nrows=2)
    for ax, n in zip(axs.ravel(), names):
        rows = [r for r in d[n]["trials"] if r["val_loss"] is not None]
        best = min(rows, key=lambda r: r["val_loss"])
        for well, c, lab in ((True, ps.C.blue, "good"), (False, ps.C.vermillion, "bad")):
            g = [r for r in rows if bool(r.get("well")) == well]
            ax.scatter([r["hp"]["training.lr"] for r in g], [r["val_loss"] for r in g], color=c, label=lab)
        ax.scatter([best["hp"]["training.lr"]], [best["val_loss"]], marker="*", s=160, facecolor="none",
                   edgecolor="k", label="lowest")  # s: the star must enclose the trial's dot
        ax.axvline(OLD_LR, color=ps.C.grey, linestyle=":", label="old lr")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())  # minor labels collide across the 1-decade window
        ax.set_xlabel(r"lr"); ax.set_ylabel(r"best val MSE$(\mu)$")
        ps.process_label(ax, SWEEP_LAB[n])
    ps.legend(axs[0, 0], "upper left")
    ps.save(fig, base + "_lr")
    fig, axs = ps.figure(ncols=2, nrows=2)
    for ax, n in zip(axs.ravel(), names):
        rows = [r for r in d[n]["trials"] if r["val_loss"] is not None and r["val"]]
        best = min(rows, key=lambda r: r["val_loss"])
        ch = next((r for r in rows if r["file"] == d[n]["chosen"]), None)
        for r, c, tag in ((best, ps.C.vermillion, "lowest"), (ch, ps.C.blue, "chosen")):
            if r is None or (tag == "lowest" and r is ch):
                continue
            x = np.arange(1, len(r["val"]) + 1) * 1831 / len(r["val"])  # evaluations spread evenly over 1831 steps
            ax.plot(x, smooth(r["val"]), color=c, label=f"{tag} val")
            ax.plot(x, smooth(r["train"]), color=c, linestyle="--", label=f"{tag} train")
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(r"MSE$(\mu)$")
        ps.process_label(ax, SWEEP_LAB[n])
    ps.legend(axs[0, 1], "lower left")
    ps.save(fig, base + "_curves")


def ft_fig(search, arms, base):
    """a fine-tune search against its scratch controls (kit_benchmark step 21): (a) each trial's best validation
    mu-MSE against its fine_tune.lr_scale, good/bad by curve_quality, the controls' best as lines and the unsearched
    fine-tune (lr_scale 1) as a star; (b) validation and training mu-MSE curves of the chosen trial and the controls.
    search: a `sweep` output; arms: a `runs` output holding the controls (scratch, scratch+beta) and the lr_scale-1 FT"""
    import plot_style as ps
    import matplotlib.pyplot as plt
    (name, d), = json.load(open(search)).items()
    a = json.load(open(arms))
    ref = {"scratch": a["kit_A_ee_tt_virt_finite_n100000_t1831_hpo_softpair"],
           r"scratch+$\beta$": json.load(open(os.path.join(os.path.dirname(arms), "kit_hpo.json")))["kit_hpo_ttvirt_thr"]}
    ref[r"scratch+$\beta$"] = next(r for r in ref[r"scratch+$\beta$"]["trials"] if r["file"] == "hp0131_t1831.json")
    ft1 = a["kit_A_ft_ee_tt_virt_finite_n100000_t1831_hpo_ftr5own"]
    rows = [r for r in d["trials"] if r["val_loss"] is not None]
    ch = next(r for r in rows if r["file"] == d["chosen"])
    # the sweep read keeps the training.* HPs only; lr_scale from the driver's trial records
    st = json.load(open(os.path.join(ROOT, "sweeps_local", name, "driver_state.json")))["trials"]
    scale = {f"hp{t['hp_idx']:04d}_t{t['t_steps']}.json": t["hp"]["fine_tune.lr_scale"]
             for t in (st if isinstance(st, list) else st.values())}
    fig, (ax, bx) = ps.figure(ncols=2)
    for well, c, lab in ((True, ps.C.blue, "FT good"), (False, ps.C.vermillion, "FT bad")):
        g = [r for r in rows if bool(r.get("well")) == well]
        if g:
            ax.scatter([scale[r["file"]] for r in g], [r["val_loss"] for r in g], color=c, label=lab)
    ax.scatter([1.0], [ft1["val_loss"]], marker="*", color="k", label="FT, no search")
    for (lab, r), c in zip(ref.items(), (ps.C.orange, ps.C.green)):
        ax.axhline(r["val_loss"], color=c, linestyle="--", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"fine-tune lr scale"); ax.set_ylabel(r"best val MSE$(\mu)$")
    ps.process_label(ax, r"$t\bar t$ virtual")
    ps.legend(ax, "upper left"); ps.make_room(ax)
    for r, c, lab in ((ch, ps.C.blue, "FT"), (ref["scratch"], ps.C.orange, "scratch"),
                      (ref[r"scratch+$\beta$"], ps.C.green, r"scratch+$\beta$")):
        x = np.arange(1, len(r["val"]) + 1) * 1831 / len(r["val"])  # evaluations spread evenly over 1831 steps
        bx.plot(x, smooth(r["val"]), color=c, label=lab)
        bx.plot(x, smooth(r["train"]), color=c, linestyle="--")
    bx.plot([], [], color=ps.C.grey, linestyle="--", label="train")   # line style key: solid val, dashed train
    bx.set_yscale("log"); bx.set_xlabel("training step"); bx.set_ylabel(r"MSE$(\mu)$")
    ps.process_label(bx, r"$t\bar t$ virtual")
    ps.legend(bx, "lower left"); ps.make_room(bx)
    ps.save(fig, base)


def runs_read(dirs, controls, out, site="ccin2p3"):
    """curve_quality on the val/train mu-MSE curves of KIT runs (their result.json, written by job_kit.sh, read on CC)
    and of the searched trials used as their controls (rows of a `sweep` output: NAME=<json>#<search>#<trial file>)."""
    sys.path.insert(0, os.path.join(ROOT, "analysis", "data_saving"))
    from curve_quality import quality as q_mse
    from analysis.common.readers import site_python
    import base64
    rows = [["arms", os.path.basename(d.rstrip("/")), d.rstrip("/") + "/result.json", d] for d in dirs]
    d = {r["file"]: r for r in site_python(SWEEP_SITE, [base64.b64encode(json.dumps(rows).encode()).decode()],
                                           "KITHPO", site=site).get("arms", [])}
    for c in controls:
        name, _, src = c.partition("=")
        f, search, trial = src.split("#")
        d[name] = next(t for t in json.load(open(f))[search]["trials"] if t["file"] == trial)
    json.dump(d, open(out, "w"), indent=1)   # the curves as read, before the curve test
    for name, r in d.items():
        if not isinstance(r.get("train"), list) or not isinstance(r.get("val"), list):
            print(f"{name:66s} no val/train mu-MSE curves in result.json (train: {type(r.get('train')).__name__})")
            continue
        r.update(q_mse(r["val"], r["train"]))
        print(f"{name:66s} best val {r['val_loss']:.3g}  sep {r['separation']:.3g}  end_up {r['end_up']:.3g}  "
              + ("good" if r["well"] else "BAD"))
    json.dump(d, open(out, "w"), indent=1)


# panel labels of the runs read by `runs` (tags hpo_<arm> of the steps 14/17/19/21 batch)
RUN_LAB = {"softpair_plain": "control", "softpairthr": "control", "softpair": "scratch, no $\\log\\beta^2$",
           "softpair_plain_divform": "div-form inputs", "softpairthr_divform": "div-form inputs",
           "softpair_plain_rezero": "ReZero", "softpairthr_rezero": "ReZero", "asym_cont": "asymptotic factor",
           "asym_cont_sud1": "factor + single log", "ftr5own": "pretrained", "ftr5thrown": "pretrained + LO tops",
           "ftr5thrbetaown": "pretrained + LO tops, $\\log\\beta^2$",
           "ftr5thrloopown": "pretrained + LO, 1-loop tops",
           "ftr5thrloopbetaown": "pretrained + LO, 1-loop tops,\n$\\log\\beta^2$"}


def runs_fig(data, runs, base):
    """one figure <base>, one panel per run in the order given (two columns): its validation and training mu-MSE
    against step"""
    import plot_style as ps
    d = json.load(open(data))
    nr = (len(runs) + 1) // 2
    fig, axes = ps.figure(2, nr, squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.remove()
    for ax, run in zip(axes.flat, runs):
        r = d[run]
        steps = int(re.search(r"_t(\d+)", run).group(1))
        x = np.arange(1, len(r["val"]) + 1) * steps / len(r["val"])  # evaluations spread evenly over the run's steps
        ax.plot(x, smooth(r["val"]), color=ps.C.vermillion, label="validation")
        ax.plot(x, smooth(r["train"]), color=ps.C.blue, linestyle="--", label="training")
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(r"MSE$(\mu)$")
        proc = SWEEP_LAB["kit_hpo_uug_plain" if "_uug_" in run else "kit_hpo_uugg_T" if "_uugg_" in run
                         else "kit_hpo_ttvirt_thr"].split(",")[0]
        lab = RUN_LAB[run.split("_hpo_")[1]] if "_hpo_" in run else "+bulk" if "_B_bulk_" in run else "+hard"  # protocol B continuations, kit_figures' names
        ps.process_label(ax, proc + ", " + lab, loc="lower left")
        ps.legend(ax, "upper right")
    print(ps.save(fig, base))


def fairnlo_fig(data, base):
    """The fair one-loop arms' curves (kit_benchmark step 24; `runs` output): one panel per D_train, validation mu-MSE
    against step of fine-tuned, from scratch and V/B (kit_figures' MODELS FT/SCR/VB), running median of 3; the legend
    in the sixth cell."""
    import plot_style as ps
    from tools.kit_figures import model_style
    d = json.load(open(data))
    arms = {"ftfix": "FT", "scra2": "SCR", "vb": "VB"}  # ftfix: after the asym_sd fix ff4f2e0cf (the void _ft runs not drawn)
    Ds = sorted({int(re.search(r"_d(\d+)$", k).group(1)) for k in d if re.search(r"fairnlo_\w+_d\d+$", k)})
    fig, axes = ps.figure(2, 3)
    for ax, D in zip(axes.flat, Ds):
        for tag, key in arms.items():
            run = next(k for k in d if k.endswith(f"fairnlo_{tag}_d{D}"))
            v = d[run]["val"]
            steps = int(re.search(r"_t(\d+)", run).group(1))
            x = np.arange(1, len(v) + 1) * steps / len(v)     # evaluations spread evenly over the run's steps
            name, c, _, ls = model_style(key)
            ax.plot(x, smooth(v), color=c, ls=ls, label=name)
        for run in (k for k in d if k.endswith(f"fairnlo_ftfix_d{D}_lsmed")):   # the fine-tune's named rerun
            v = d[run]["val"]
            x = np.arange(1, len(v) + 1) * int(re.search(r"_t(\d+)", run).group(1)) / len(v)
            name, c, _, _ = model_style("FT")
            ax.plot(x, smooth(v), color=c, ls=":", label=name + r", lr scale $0.126$")
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(r"validation MSE$(\mu)$")
        ps.process_label(ax, r"$t\bar t$ virtual")   # the panel's D_train goes in the caption
    ps.legend_cell(axes.flat[len(Ds)], list(axes.flat[:len(Ds)]))
    print(ps.save(fig, base))


JUMP = 5.0   # a jump: a curve above 5x its running minimum (the step-26 design, measured seed noise)


def blowup(val, train, jump=None):
    """The KIT designs' blow-up rule (Joaquin 2026-12-04, on the final-setup protocol-A curves flagged on validation
    jumps alone: "I don't understand why these be flagged without looking at the train loss too, but to me they look
    perfectly fine"). A run blew up only when, at one evaluation, the validation AND the training mu-MSE both sit above
    JUMP x their running minimum (the optimisation broke, not the validation noise), and the run did not come back: its
    best validation after the jump stays above the minimum before it ("recovered" as in docs/results.tex, the best
    checkpoint after the spike). A validation-only jump is reported, never flagged.
    Returns {verdict: 'blew up' | 'clean' | 'no train curve', val_jump, joint (evaluations), recovered}."""
    v = np.asarray(val, float)
    # a ratio to the running minimum means nothing once a curve reaches zero or below (a signed NLL: repo review
    # 2026-12-19, extrap_explain's HETEROSC curves read 'clean' by construction): refused, never read
    for name, c in (("validation", v), ("training", None if train is None else np.asarray(train, float))):
        if c is not None and (c[np.isfinite(c)] <= 0).any():
            raise ValueError(f"blowup: the {name} curve has values <= 0 (a signed loss?): pass an MSE (e.g. exp(2 NLL))")
    qv = v / np.fmin.accumulate(v)
    out = {"val_jump": float(np.nanmax(qv)), "val_jump_at": int(np.nanargmax(qv)), "joint": [], "recovered": True}
    if train is None or len(train) != len(v):
        out["verdict"] = "no train curve"
        return out
    t = np.asarray(train, float)
    qt = t / np.fmin.accumulate(t)
    j = JUMP if jump is None else jump   # another threshold only for a stated sensitivity read
    joint = np.flatnonzero((qv > j) & (qt > j))
    out["joint"] = [int(i) for i in joint]
    out["recovered"] = bool(not joint.size or np.nanmin(v[joint[0]:]) <= np.nanmin(v[:joint[0]]))
    out["verdict"] = "blew up" if joint.size and not out["recovered"] else "clean"
    return out


def jumps(data, runs):
    """Per run: the largest validation jump over its running minimum and where, the best evaluation, the first and
    last value, and the blow-up verdict of `blowup` (validation read with the training curve)."""
    d, out = json.load(open(data)), {}
    for run in runs:
        v = np.asarray(d[run]["val"], float)
        b = blowup(v, d[run].get("train"))
        out[run] = {"val_jump": b["val_jump"], "val_over": int(np.sum(v / np.fmin.accumulate(v) > JUMP)), "best_mse_step": d[run]["steps"][int(np.nanargmin(v))] if d[run].get("steps") else None}
        print(f"{run}: largest val jump {b['val_jump']:.2f}x over its running min at eval {b['val_jump_at']}/{len(v)}, "
              f"best {np.nanmin(v):.3g} at eval {int(np.nanargmin(v))}/{len(v)}, val and train both > {JUMP:g}x at "
              f"evals {b['joint']}, recovered {b['recovered']}: {b['verdict'].upper()}; first and last val {v[0]:.3g} {v[-1]:.3g}")
    print(json.dumps(out))


def raw_jumps(data, runs):
    """`blowup` on the curves a run without mu-MSE training curves keeps (the final-setup KIT runs: result.json has
    val_mse_curve but no train curve): validation NLL (val_curve) and the per-batch training NLL's median over each
    validation interval, both turned into MSE-equivalents exp(2 NLL) (NLL = 1/2 + 1/2 ln MSE with sigma tracking the
    residuals, the module's estimate). The per-batch loss carries the L2 term (regularization_lambda 1e-8 here), which
    train_pair refuses for the curve test; for a 5x jump it is kept and stated."""
    d = json.load(open(data))
    for run in runs:
        e = dict(d[run]); e["reg"] = 0   # shortcut: the L2 term (lambda 1e-8) is kept in the training NLL, see docstring
        t, src = train_pair(e)
        # the validation mu-MSE where the run kept it (the rule's own quantity), else exp(2 NLL) (repo review 2026-12-19)
        v = (np.asarray([np.nan if x is None else x for x in e["val_mse_curve"]], float) if e.get("val_mse_curve")
             else np.exp(2 * np.asarray(e["val_curve"], float)))
        tt = None if t is None else np.exp(2 * np.asarray([np.nan if x is None else x for x in t], float))
        b = blowup(v, tt)
        print(f"{run}: ({src}) largest val jump {b['val_jump']:.2f}x over its running min at eval {b['val_jump_at']}/"
              f"{len(v)}, val and train both > {JUMP:g}x at evals {b['joint']}, recovered {b['recovered']}: "
              f"{b['verdict'].upper()}; best val at eval {int(np.nanargmin(v))}/{len(v)}")


def main():  # dup-ok: argparse boilerplate (collect/read), no shared logic
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--out", required=True); c.add_argument("--site", default="ccin2p3")
    r = sub.add_parser("read"); r.add_argument("data"); r.add_argument("--figs")
    w = sub.add_parser("sweep"); w.add_argument("names", nargs="+"); w.add_argument("--out", required=True)
    f = sub.add_parser("sweepfig"); f.add_argument("data"); f.add_argument("--out", required=True)
    p = sub.add_parser("curves"); p.add_argument("data"); p.add_argument("runs", nargs="+"); p.add_argument("--out", required=True)
    u = sub.add_parser("runs"); u.add_argument("dirs", nargs="+"); u.add_argument("--control", action="append", default=[])
    u.add_argument("--out", required=True); u.add_argument("--site", default="ccin2p3")
    v = sub.add_parser("runsfig"); v.add_argument("data"); v.add_argument("runs", nargs="+"); v.add_argument("--out", required=True)
    g = sub.add_parser("ftfig"); g.add_argument("search"); g.add_argument("arms"); g.add_argument("--out", required=True)
    q = sub.add_parser("fairnlofig"); q.add_argument("data"); q.add_argument("--out", required=True)
    x = sub.add_parser("raw"); x.add_argument("pattern"); x.add_argument("--out", required=True)
    x.add_argument("--site", default="ccin2p3")
    y = sub.add_parser("rawread"); y.add_argument("data")
    z = sub.add_parser("rawfig"); z.add_argument("data"); z.add_argument("runs", nargs="+")
    z.add_argument("--out", required=True)
    j = sub.add_parser("jumps"); j.add_argument("data"); j.add_argument("runs", nargs="+")
    k = sub.add_parser("rawjumps"); k.add_argument("data"); k.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "raw":
        raw_collect(a.pattern, a.out, a.site)
    elif a.cmd == "rawread":
        raw_read(a.data)
    elif a.cmd == "rawfig":
        raw_fig(a.data, a.runs, a.out)
    elif a.cmd == "jumps":
        jumps(a.data, a.runs)
    elif a.cmd == "rawjumps":
        raw_jumps(a.data, a.runs)
    elif a.cmd == "fairnlofig":
        fairnlo_fig(a.data, a.out)
    elif a.cmd == "ftfig":
        ft_fig(a.search, a.arms, a.out)
    elif a.cmd == "collect":
        from analysis.common.readers import site_python
        json.dump(site_python(SITE, [], "KITCURVES", site=a.site), open(a.out, "w"))
        print(f"-> {a.out}")
    elif a.cmd == "curves":
        plot_runs(json.load(open(a.data)), a.runs, a.out)
    elif a.cmd == "runs":
        runs_read(a.dirs, a.control, a.out, a.site)
    elif a.cmd == "runsfig":
        runs_fig(a.data, a.runs, a.out)
    elif a.cmd == "sweepfig":
        sweep_fig(a.data, a.out)
    elif a.cmd == "sweep":
        sweep_read(a.names, a.out)
    else:
        read(a.data, a.figs)


if __name__ == "__main__":
    main()
