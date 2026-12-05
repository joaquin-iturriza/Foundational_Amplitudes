"""Training curves and train-set errors of loop_r's step-2 runs (V/B against V/(BK), lr_m2_<arm>_<proc>_d<k>_s<s>),
for Joaquin 2026-12-05: "I find the 1 loop results you show strange given that for kit we saw a very noticeable
improvement not only at extrapolation but also in the training set, so something doesn't seem right, could it be the
same effect as for the ddg runs?" (the ddg effect: HETEROSC sigma collapse, val_loss_no_reg keeps an early checkpoint,
loop_transfer_uudd train_curves.py uuddg-collapse).

    python analysis/loop_r/curves.py collect [--step 2]   # Jean Zay login read: data/curves_step2.json
    python analysis/loop_r/curves.py read [--step 2]      # per run best_step/T, kept/min mu-MSE, train/test med|ln|
    python analysis/loop_r/curves.py plot [--step 2] [--k 8]   # figs/m2_curves_d<k>, figs/m2_beststep
    python analysis/loop_r/curves.py kittrain             # KIT step-12 runs' train-set error (Jean Zay job: call again)
    python analysis/loop_r/curves.py kitladder            # step 12's KIT ladder: r, s per setting, figs/m12_kitladder
    python analysis/loop_r/curves.py pairs --step 2d --k 8  # step 12's float64 pairs, KIT ladder layout: figs/m2d_pairs_d8
    python analysis/loop_r/curves.py spread [--step 2]    # the target's log spread with and without K (CC job: call again)

Per run: the result file's val_loss_no_reg (val_curve) and validation mu-MSE (val_mse_curve, the arm's own
standardized target) per validation, best_step (lowest val_loss_no_reg), the training loss averaged over each
validation interval (train_steps.npz); from tools/eval_delta.py's outputs ($SCRATCH/zz_delta/runs__<run>), on the
2000 train events (evaluation.train_subsample) and the 5000 test events, med|ln(|V_pred|/|V_true|)| from raw_pred and
raw_truth (both V/B for either arm: the K arm's prediction is multiplied back by K), and from sigma_<split>.npz the
median sigma and the median |mu - y|/sigma of the final model (after the sigma stage). raw_truth is the sign head's
abslog floor on ~1% of events (transfer_read.same); the median is read over all events, the same for both arms.
Collapse flag as uuddg-collapse: best_step/T < 0.43 and kept/min mu-MSE > 1.77 (q10 and q90 of 411 2->2 runs,
loop_transfer_uudd sigma_check.json).
"""
import argparse, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "curves_step%s.json")
KS, SEEDS = (4, 5, 6, 7, 8), (42, 43, 44)
PROCS = ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo")
ARMS = ("vb", "vbk")
PNAME = {"uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$",
         "gg_ttbar_nlo": r"$gg\to t\bar t$"}
ANAME = {"vb": "$V/B$", "vbk": "$V/(BK)$"}
ACOL = {"vb": "tab:blue", "vbk": "tab:red"}

REMOTE = r'''
import glob, json, os, sys
import numpy as np
import siteconf
out = {}
for n in sys.argv[1:]:
    f = os.path.join(siteconf.SWEEP_DIR, n, "results", "fixed.json")
    if not os.path.exists(f):
        out[n] = None
        continue
    r = json.load(open(f))
    rec = {k: r.get(k) for k in ("val_curve", "val_mse_curve", "val_steps", "best_step", "traintime_hours", "validate_every")}
    st = np.asarray(r["val_steps"], float)
    z = f"runs/{n}/train_steps.npz"
    if os.path.exists(z):
        z = np.load(z)
        ts, tl = z["step"].astype(float), z["loss"].astype(float)
        e = np.concatenate([[0], st])
        rec["train_loss"] = [float(np.nanmean(tl[(ts > a) & (ts <= b)])) if np.any((ts > a) & (ts <= b)) else None
                             for a, b in zip(e[:-1], e[1:])]
        rec["T"] = float(ts.max())
    d = os.path.join(os.environ["SCRATCH"], "zz_delta", "runs__" + n)
    for sp in ("train", "test"):
        p = os.path.join(d, f"preds_{sp}.npz")
        if os.path.exists(p):
            q = np.load(p)
            tr, pr = q["raw_truth"].ravel().astype(float), q["raw_pred"].ravel().astype(float)
            ok = (tr != 0) & (pr != 0)
            rec[f"{sp}_med_abs_ln"] = float(np.median(np.abs(np.log(np.abs(pr[ok]) / np.abs(tr[ok])))))
            rec[f"{sp}_wrong_sign"] = float(np.mean(np.sign(pr) != np.sign(tr)))
            rec[f"{sp}_mse_std"] = float(np.mean((q["pred"].ravel() - q["truth"].ravel()) ** 2))
            rec[f"{sp}_n"] = int(tr.size)
        p = os.path.join(d, f"sigma_{sp}.npz")
        if os.path.exists(p):
            q = np.load(p)
            sg, res = q["sigma"].ravel().astype(float), np.abs(q["pred"].ravel() - q["truth"].ravel())
            rec[f"{sp}_sigma_med"] = float(np.median(sg))
            rec[f"{sp}_pull_med"] = float(np.median(res / sg))
    out[n] = rec
print("M2CURVES " + json.dumps(out))
'''


SPREAD = r'''
import glob, json, os, sys
out = {}
for d in sys.argv[1:]:
    lines = [l.strip() for lg in glob.glob(f"runs/{d}/*.log") for l in open(lg, errors="ignore")
             if "shared_standardization: one" in l or "target_loop_factor: train" in l]
    out[d] = lines[:4]
print("M2SPREAD " + json.dumps(out))
'''
KIT = "kit/kit_A_ee_tt_virt_finite_n100000_t1831_final_slim_"   # step 11's pair (data/kit_vbk_runs.json)


KITTRAIN = r'''
import json, os, sys
import numpy as np
out = {}
for d in sys.argv[1:]:
    rec = {}
    for sp in ("train", "test"):
        f = os.path.join(d, "sigma_stage", f"preds_{sp}.npz")   # the final model's (after the sigma stage, mu of the kept checkpoint)
        if os.path.exists(f):
            q = np.load(f)
            tr, pr = q["raw_truth"].ravel().astype(float), q["raw_pred"].ravel().astype(float)
            ok = (tr != 0) & (pr != 0)
            rec[f"{sp}_med_abs_ln"], rec[f"{sp}_n"] = float(np.median(np.abs(np.log(np.abs(pr[ok]) / np.abs(tr[ok]))))), int(tr.size)
    out[d] = rec or None
print("KITTRAIN " + json.dumps(out))
'''


def kit_train(runs_json=os.path.join(HERE, "data", "kit_step12_runs.json"), site="jeanzay"):
    """median |ln(V_pred/V_true)| on the 2000 train events (the sigma stage's sigma_stage/preds_train.npz, raw_pred and
    raw_truth) and on the run's own test split, of every KIT run in `runs_json` (CPU job on `site`, where step 12's
    KIT runs are, the CC seed-42 pair copied there: call again to read).
    Writes data/kit_step12_train.json, prints per setting the 3-seed medians and V/(BK) over V/B."""
    from analysis.common.readers import site_python
    R = json.load(open(runs_json))["ee_tt_virt_finite"]
    got = site_python(KITTRAIN, sorted({d for v in R.values() for d in v}), "KITTRAIN", site=site, job=True)
    json.dump({"src": "analysis/loop_r/curves.py kittrain", "runs": got}, open(os.path.join(HERE, "data", "kit_step12_train.json"), "w"), indent=0)
    for key in sorted({k.rsplit("_", 1)[0] for k in R}):
        m = {a: [got[d]["train_med_abs_ln"] for d in R[f"{key}_{a}"] if got.get(d)] for a in ARMS}
        if all(len(m[a]) == len(SEEDS) for a in ARMS):
            print(f"{key}: train med|ln| V/B {np.median(m['vb']):.3g} V/(BK) {np.median(m['vbk']):.3g} "
                  f"ratio {np.median(m['vbk']) / np.median(m['vb']):.3f}")


def spread(step):
    """sigma of the standardized target (the run's 'shared_standardization' log line: the spread of the log target the
    network fits) and K's train range, V/B against V/(BK): step 2's d8 s42 runs on Jean Zay and the KIT e+e- -> t t~
    pair on CC. Writes data/spread_step<step>.json."""
    import re
    from analysis.common.readers import site_python
    got = site_python(SPREAD, [name(step, a, p, 8, 42) for p in PROCS for a in ARMS], "M2SPREAD", site="jeanzay", job=False)
    got.update(site_python(SPREAD, [KIT + a for a in ARMS], "M2SPREAD", site="ccin2p3", job=True))
    res = {"src": f"analysis/loop_r/curves.py spread --step {step}", "runs": {}}
    for d, ls in got.items():
        sg = [float(m.group(1)) for l in ls if (m := re.search(r"sigma\) = \([-0-9.]+, ([0-9.]+)\)", l))]
        res["runs"][d] = {"sigma": sg[0] if sg else None, "lines": ls}
    for p in [*PROCS, "kit"]:
        a, b = ((KIT + "vb", KIT + "vbk") if p == "kit" else (name(step, "vb", p, 8, 42), name(step, "vbk", p, 8, 42)))
        sa, sb = res["runs"][a]["sigma"], res["runs"][b]["sigma"]
        res[p] = {"sigma_vb": sa, "sigma_vbk": sb, "ratio": sb / sa}
        print(f"{p}: sigma V/B {sa}, V/(BK) {sb}, ratio {sb / sa:.3f}")
    json.dump(res, open(os.path.join(HERE, "data", f"spread_step{step}.json"), "w"), indent=0)


def name(step, a, p, k, s):
    return f"lr_m{step}_{a}_{p}_d{k}_s{s}"


def collect(step):
    from analysis.common.readers import site_python
    want = [name(step, a, p, k, s) for p in PROCS for a in ARMS for k in KS for s in SEEDS]
    got = {}
    for i in range(0, len(want), 10):   # Jean Zay: 10 paths per call (long commands are cut, E16099)
        got.update(site_python(REMOTE, want[i:i + 10], "M2CURVES", site="jeanzay", job=False, timeout=600))
    json.dump({"src": f"analysis/loop_r/curves.py collect --step {step}", "runs": got}, open(OUT % step, "w"))
    print(f"{sum(v is not None for v in got.values())} of {len(want)} runs read")


def stats(r):
    st, v, m = (np.asarray(r[x], float) for x in ("val_steps", "val_curve", "val_mse_curve"))
    T = r.get("T") or float(st[-1])
    j = int(np.flatnonzero(st == r["best_step"])[0])
    o = {"best_step": r["best_step"], "T": T, "frac": float(st[j] / T), "kept_over_min": float(m[j] / np.nanmin(m)),
         "argmin_mse_frac": float(st[int(np.nanargmin(m))] / T), "nll_rise": float(v[-1] - np.nanmin(v)),
         "end_mse_over_min": float(m[-1] / np.nanmin(m))}
    o["collapsed"] = o["frac"] < 0.43 and o["kept_over_min"] > 1.77
    for x in ("train_med_abs_ln", "test_med_abs_ln", "train_sigma_med", "train_pull_med", "test_pull_med",
              "train_mse_std", "test_mse_std"):
        o[x] = r.get(x)
    return o


def read(step):
    D = json.load(open(OUT % step))["runs"]
    res = {"src": f"analysis/loop_r/curves.py read --step {step}", "runs": {}, "cells": {}}
    for p in PROCS:
        for a in ARMS:
            for k in KS:
                c = [stats(D[n]) for s in SEEDS if D.get(n := name(step, a, p, k, s))]
                for s, o in zip(SEEDS, c):
                    res["runs"][name(step, a, p, k, s)] = o
                if not c:
                    continue
                med = lambda x: float(np.median([o[x] for o in c if o[x] is not None]))
                res["cells"][f"{p}/{a}/d{k}"] = {x: med(x) for x in ("frac", "kept_over_min", "train_med_abs_ln",
                                                                       "test_med_abs_ln", "train_pull_med")}
                res["cells"][f"{p}/{a}/d{k}"]["n_collapsed"] = sum(o["collapsed"] for o in c)
                print(f"{p} {a} d{k}: best/T {[round(o['frac'], 2) for o in c]} kept/min {[round(o['kept_over_min'], 2) for o in c]} "
                      f"end/min {[round(o['end_mse_over_min'], 2) for o in c]} collapsed {sum(o['collapsed'] for o in c)}/{len(c)} | "
                      f"train med|ln| {[float('%.3g' % o['train_med_abs_ln']) for o in c]} test {[float('%.3g' % o['test_med_abs_ln']) for o in c]} "
                      f"pull(train) {[round(o['train_pull_med'] or 0, 2) for o in c]}")
        for k in KS:   # K over V/B, 3-seed medians
            A, B = res["cells"].get(f"{p}/vbk/d{k}"), res["cells"].get(f"{p}/vb/d{k}")
            if A and B:
                res["cells"][f"{p}/ratio/d{k}"] = {x: A[x] / B[x] for x in ("train_med_abs_ln", "test_med_abs_ln")}
                print(f"  {p} d{k}: V/(BK) over V/B med|ln| train {A['train_med_abs_ln'] / B['train_med_abs_ln']:.2f} "
                      f"test {A['test_med_abs_ln'] / B['test_med_abs_ln']:.2f}")
    n = list(res["runs"].values())
    print(f"collapsed {sum(o['collapsed'] for o in n)} of {len(n)}; best/T < 0.43 in {sum(o['frac'] < 0.43 for o in n)}; "
          f"kept/min > 1.77 in {sum(o['kept_over_min'] > 1.77 for o in n)}")
    json.dump(res, open(os.path.join(HERE, "data", f"curves_read_step{step}.json"), "w"), indent=0)
    return res


def plot(step, k):
    """figs/m<step>_curves_d<k>: per process (row) validation mu-MSE (left, each arm on its own standardized target)
    and val_loss_no_reg (right) against step, arm = colour, seeds as lines, the kept checkpoint marked;
    figs/m<step>_beststep: best_step/T against D_train per process, both arms, each seed a point."""
    D = json.load(open(OUT % step))["runs"]
    recs, arms = [], {}
    for i, p in enumerate(PROCS):
        for a in ARMS:
            for s in SEEDS:
                r = D.get(name(step, a, p, k, s))
                if not r:
                    continue
                st = np.asarray(r["val_steps"], float)
                j = int(np.flatnonzero(st == r["best_step"])[0])
                for col, key, sh in ((0, "val_mse_curve", 0.0), (1, "val_curve", 9.0)):
                    y = np.asarray(r[key], float) + sh
                    pn = 2 * i + col
                    arms[f"{a}{s}"] = {"label": None, "color": ACOL[a], "marker": None, "line": "-", "lw": 0.9}
                    recs += [{"panel": pn, "arm": f"{a}{s}", "x": float(x), "y": float(t)} for x, t in zip(st, y) if np.isfinite(t)]
                    arms[f"sel_{a}"] = {"label": None, "color": ACOL[a], "marker": "o", "line": ""}
                    recs.append({"panel": pn, "arm": f"sel_{a}", "x": float(st[j]), "y": float(y[j])})
    for a in ARMS:
        arms[f"key_{a}"] = {"label": f"target {ANAME[a]}", "key": True, "color": ACOL[a], "marker": None, "line": "-"}
    arms["key_sel"] = {"label": "kept checkpoint", "key": True, "color": "grey", "marker": "o", "line": ""}
    panels = []
    for p in PROCS:
        panels += [{"label": PNAME[p], "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$", "yscale": "log"},
                   {"label": PNAME[p], "ylabel": r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}+9$", "yscale": "log"}]
    out = os.path.join(HERE, "figs", f"m{step}_curves_d{k}")
    spec = {"kind": "panels", "out": out, "records": recs, "arms": arms, "panels": panels, "ncols": 2,
            "sharey": False, "xlabel": "training step", "legend": "upper right", "legend_panel": 0, "panel_loc": "lower left"}
    _draw(spec, f"m{step}_curves_d{k}")
    recs, arms = [], {}
    for i, p in enumerate(PROCS):
        for a, dx in (("vb", -0.04), ("vbk", 0.04)):
            arms[a] = {"label": f"target {ANAME[a]}", "color": ACOL[a], "marker": "o", "line": ""}
            for kk in KS:
                for s in SEEDS:
                    r = D.get(name(step, a, p, kk, s))
                    if r:
                        o = stats(r)
                        recs.append({"panel": i, "arm": a, "x": float(10 ** (kk / 2) * 10 ** dx), "y": o["frac"]})
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", f"m{step}_beststep"), "records": recs, "arms": arms,
            "panels": [{"label": PNAME[p]} for p in PROCS], "ncols": 3, "xscale": "log", "xlabel": r"$D_{\rm train}$",
            "ylabel": r"$t_{\rm kept}/T$", "ylim": [0, 1.05], "legend": "lower right", "legend_panel": 0, "panel_loc": "upper left"}
    _draw(spec, f"m{step}_beststep")
    recs, arms = [], {}   # figs/m<step>_trainerr: med|ln| on the 2000 train events (solid) and the 5000 test events
    for i, p in enumerate(PROCS):
        for a, dx in (("vb", -0.03), ("vbk", 0.03)):
            for sp, ls in (("train", "-"), ("test", "--")):
                arms[f"{a}_{sp}"] = {"label": f"{ANAME[a]}, {'train' if sp == 'train' else 'test'}", "color": ACOL[a],
                                     "marker": "o" if sp == "train" else "s", "line": ls}
                for kk in KS:
                    v = [D[n][f"{sp}_med_abs_ln"] for s in SEEDS if D.get(n := name(step, a, p, kk, s))]
                    if v:
                        m = float(np.median(v))
                        recs.append({"panel": i, "arm": f"{a}_{sp}", "x": float(10 ** (kk / 2 + dx)), "y": m,
                                     "yerr": [m - min(v), max(v) - m]})
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", f"m{step}_trainerr"), "records": recs, "arms": arms,
            "panels": [{"label": PNAME[p]} for p in PROCS], "ncols": 3, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "ylabel": r"${\rm med}\,|\ln(V_{\rm pred}/V_{\rm true})|$",
            "legend": "upper right", "legend_panel": 0, "panel_loc": "lower left"}
    _draw(spec, f"m{step}_trainerr")


LADDER = (("f64_1e5", "f64"), ("f32_1e5", "f32"), ("f32_1e5_b1638", "$B$ 1638"),
          ("f32_1e4", "$D$ $10^4$"), ("f32_1e4_in", "inputs"))   # step 12's settings S0, S1, S1b, S2, S3


def kit_ladder():
    """Step 12's KIT e+e- -> t t~ ladder (design of 2026-12-05 12:40): per setting, each one change on top of the one
    before, the 3-seed median of med|ln(V_pred/V_true)| on the bulk test set (tools/kit_zoom.py collect ->
    data/kit_zoom_step12.json, 'lnmed') and on the 2000 train events (kittrain -> data/kit_step12_train.json);
    r = ln(median V/(BK) / median V/B), s = the larger arm's seed spread ln(max/min); K helps if r < -s, hurts if
    r > s, else level. Writes data/kit_ladder_step12.json and figs/m12_kitladder."""
    R = json.load(open(os.path.join(HERE, "data", "kit_step12_runs.json")))["ee_tt_virt_finite"]
    Z = json.load(open(os.path.join(HERE, "data", "kit_zoom_step12.json")))["ee_tt_virt_finite"]
    Tr = json.load(open(os.path.join(HERE, "data", "kit_step12_train.json")))["runs"]
    assert not Z["missing"], Z["missing"]
    val = {"bulk": lambda key, a: [m["lnmed"] for m in Z["bulk"][f"{key}_{a}"]],
           "train": lambda key, a: [Tr[d]["train_med_abs_ln"] for d in R[f"{key}_{a}"]]}
    _arm_pairs(LADDER, val, ("test", "train"), "kitladder", "kit_ladder_step12", "m12_kitladder")


def pairs(step, k):
    """Step 12's float64 pairs on our pools (branch d): per process, the 3-seed median of med|ln(V_pred/V_true)| on the
    5000 test and 2000 train events at D_train 10^(k/2), V/B against V/(BK), in the KIT ladder's layout, r, s and
    verdict. Reads data/curves_step<step>.json; writes data/pairs_step<step>.json and figs/m<step>_pairs_d<k>."""
    D = json.load(open(OUT % step))["runs"]
    val = {sp: (lambda sp: lambda p, a: [D[name(step, a, p, k, s)][f"{sp}_med_abs_ln"] for s in SEEDS])(sp)
           for sp in ("test", "train")}
    _arm_pairs([(p, PNAME[p]) for p in PROCS], val, ("test", "train"), f"pairs --step {step} --k {k}",
               f"pairs_step{step}", f"m{step}_pairs_d{k}")


def _arm_pairs(cols, val, panel_labels, cmd, out_json, tag):
    """Per column (key, tick label) and split of `val` ({split: f(key, arm) -> seed values}): the arms' 3-seed
    medians, r = ln(median V/(BK) / median V/B), s = the larger arm's seed spread ln(max/min), the verdict (K helps if
    r < -s, hurts if r > s, else level); data/<out_json>.json and figs/<tag>, one panel per split."""
    res, recs = {"src": f"analysis/loop_r/curves.py {cmd}", "settings": {}}, []
    for i, (key, lab) in enumerate(cols):
        res["settings"][key] = o = {"label": lab}
        for j, sp in enumerate(val):
            v = {a: val[sp](key, a) for a in ARMS}
            assert all(len(x) == len(SEEDS) for x in v.values()), (key, sp)
            r = float(np.log(np.median(v["vbk"]) / np.median(v["vb"])))
            sd = float(max(np.log(max(x) / min(x)) for x in v.values()))
            o[sp] = {"values": v, "r": r, "s": sd, "verdict": "K helps" if r < -sd else "K hurts" if r > sd else "level"}
            print(f"{key:24s} {sp:5s} V/B {np.median(v['vb']):.3g} V/(BK) {np.median(v['vbk']):.3g} r {r:+.2f} s {sd:.2f} {o[sp]['verdict']}")
            for a, dx in (("vb", -0.08), ("vbk", 0.08)):
                m = float(np.median(v[a]))
                recs.append({"panel": j, "arm": a, "x": i + dx, "y": m, "yerr": [m - min(v[a]), max(v[a]) - m]})
    json.dump(res, open(os.path.join(HERE, "data", out_json + ".json"), "w"), indent=0)
    arms = {a: {"label": f"target {ANAME[a]}", "color": ACOL[a], "marker": "o", "line": ""} for a in ARMS}
    ticks = {"xticks": list(range(len(cols))), "xticklabels": [lab for _, lab in cols]}
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", tag), "records": recs, "arms": arms,
            "panels": [{"label": l, **ticks} for l in panel_labels], "ncols": 1, "yscale": "log",
            "ylabel": r"${\rm med}\,|\ln(V_{\rm pred}/V_{\rm true})|$", "legend": "upper left", "legend_panel": 0,
            "panel_loc": "lower right"}
    _draw(spec, tag)


def _draw(spec, tag):
    d = os.path.join(HERE, "data", "curve_specs")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, tag + ".json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("collect", "read", "plot", "spread", "kittrain", "kitladder", "pairs"))
    ap.add_argument("--step", default="2")
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    {"collect": lambda: collect(a.step), "read": lambda: read(a.step), "plot": lambda: plot(a.step, a.k), "spread": lambda: spread(a.step), "kittrain": kit_train, "kitladder": kit_ladder, "pairs": lambda: pairs(a.step, a.k)}[a.what]()
