"""Kraemer (5), D782/D785: one-loop u u~ -> d d~ g on V/B, fine-tuned from the one-loop 2 -> 2 pretraining
ltu_pre_vb_L22 (ftLvb) against scratch on V/B (scrvb), on the mixture pool (_smix), lr from the lr law, no search,
seeds 42-44, D_train 10^2..10^4 (design passed 2026-12-04 13:56 UTC).

    LTR_SITE=jeanzay python analysis/loop_transfer_uudd/uuddg_read.py collect   # preds_test.npz of the 30 runs
    python analysis/loop_transfer_uudd/uuddg_read.py read                       # data/uuddg_read.json, figure specs, figures

collect goes through transfer_read.py collect (LTR_FAM=ltumk_uuddg_: data/transfer_read_uuddg.npz). The measure is
transfer_read.measures (median |ln(|V_pred|/|V_true|)| first, V_pred = V/B prediction x exact Born); a cell is the
3-seed median with min and max; per-region: the same median in terciles of the gluon's E_g/sqrt(s_hat) (soft) and
of min Delta R(g, d or d~) (collinear) on the test events (pool_coverage.measures, rows [u, u~, d, d~, g]).

D820 (design passed 2026-12-05 00:32 UTC): the same two arms with training.lr and training.batchsize searched
(scrvbsrch, ftLvbsrch: 8 trials; at 10^4 widened to [c/10, 10c], 16 trials, step 36), each cell the search's best trial
(seed 42) and its reruns at seeds 43, 44 (trial_<hp>_reruns43/44), read beside the fixed-lr cells above.

D831 (step 37): each searched cell's best trial rerun once (seed 42) trained on MSE for the whole run (heterosc_mu_only,
checkpoint on validation mu-MSE), then the sigma fit (trial_<hp>_rerunmse): arms scrvbmse, ftLvbmse.

D837 (step 37, small D_train per D840): the same lr+batch search with mu trained on MSE (objective and checkpoint on
validation mu-MSE, then the sigma stage), d4-d6, seed 42 only: arms scrvbmsesrch, ftLvbmsesrch (the search's first-8
best; at d6 the best of all 16, widened), read like for like against the NLL search's seed-42 best (comparison key *_s42), the 3-seed median beside it.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ["LTR_FAM"] = "ltumk_uuddg_"
import transfer_read as T  # noqa: E402
import pool_coverage as PC  # noqa: E402

P = "uubar_ddbarg_qcdborn_nlo"
KS = (4, 5, 6, 7, 8)
ARMS = ("scrvb", "ftLvb", "scrvbsrch", "ftLvbsrch", "scrvbmse", "ftLvbmse", "scrvbmsesrch", "ftLvbmsesrch",
        "scrvbpropsrch", "ftLvbpropsrch",   # step 32: the D820 searches rerun with the propagator input (masks 1/1)
        "ftLddgvbmsesrch",   # step 40 (D844): the D837 MSE search fine-tuned from ltu_pre_vb_L22ddg (L22 + e+e- -> d d~ g)
        "ftLddgvbpropsrch",   # plan step 32 (2026-12-08): the ftLvbpropsrch NLL search fine-tuned from ltu_pre_vb_L22ddg (stopped)
        "ftLddgvbfix",   # step 32 redone: see below
        "ftLoff42vbfix", "ftLoff43vbfix",   # step 31 (below)
        "ftLddghardvbfix", "ftLddgrandvbfix",
        "ftLddgsoftvbfix", "ftLddgrand10kvbfix")   # step 34 (D844): the random 30000's soft and collinear rows alone
# (y < 0.05, 10506 rows), and its row-count control (10506 random rows of the random 30000)
# step 33 (D844): L22ddg with its e+e- -> d d~ g train pool cut to 30000 rows at
# smallest invariant >= 0.05 s_hat (hard) or 30000 random rows (rand), fine-tuned as ftLddgvbfix
# step 31 (D886 (b)): ltu_pre_vb_L22 retrained twice (parent seeds 42, 43), fine-tuned as ftLddgvbfix
# step 32 redone: ltu_pre_vb_L22ddg fine-tuned at the ftLvbpropsrch best's lr and batch, no search


def widened(sw):
    """A search widened past its first 8 trials (D791/D792; steps 31/32): its config's n_trials is above 8."""
    import re
    f = os.path.join(ROOT, "sweep", f"sweep_config_{sw}.yaml")
    m = os.path.exists(f) and re.search(r"^n_trials:\s*(\d+)", open(f).read(), re.M)
    return bool(m) and int(m.group(1)) > 8
SEEDS = (42, 43, 44)
OUT = os.path.join(HERE, "data", "uuddg_read.json")
SPECS = os.path.join(HERE, "data", "uuddg_specs")
FIG = os.path.join(HERE, "figs_uuddg")
LAB = r"$u\bar u\to d\bar d g$, one loop"
NAME = {"scrvb": r"scratch, $V/B$", "ftLvb": "one-loop $2\\to2$\npretrained, $V/B$",
        "scrvbsrch": r"scratch, $\eta$, $B$ searched", "ftLvbsrch": r"pretrained, $\eta$, $B$ searched",
        "scrvbmse": r"scratch, MSE, then $\sigma$", "ftLvbmse": r"pretrained, MSE, then $\sigma$",
        "scrvbmsesrch": r"scratch, MSE, searched", "ftLvbmsesrch": r"pretrained, MSE, searched",
        "scrvbpropsrch": r"scratch, $\eta$, $B$ searched", "ftLvbpropsrch": r"pretrained, $\eta$, $B$ searched",
        "ftLddgvbmsesrch": r"pretrained, MSE, searched, $+\,e^+e^-\to d\bar dg$",
        "ftLddgvbpropsrch": r"pretrained, $\eta$, $B$ searched, $+\,e^+e^-\to d\bar dg$",
        "ftLddgvbfix": r"pretrained, $+\,e^+e^-\to d\bar dg$",
        "ftLoff42vbfix": r"pretrained, one-loop $2\to2$, $s_p=42$", "ftLoff43vbfix": r"pretrained, one-loop $2\to2$, $s_p=43$",
        "ftLddghardvbfix": r"pretrained, $+\,e^+e^-\to d\bar dg$, $y\geq0.05$",
        "ftLddgrandvbfix": r"pretrained, $+\,e^+e^-\to d\bar dg$, random",
        "ftLddgsoftvbfix": r"pretrained, $+\,e^+e^-\to d\bar dg$, $y<0.05$",
        "ftLddgrand10kvbfix": r"pretrained, $+\,e^+e^-\to d\bar dg$, random 10.5k"}
NLL = {"scrvbsrch": r"scratch, NLL$(\mu,\sigma)$", "ftLvbsrch": r"pretrained, NLL$(\mu,\sigma)$",
       "scrvbpropsrch": r"scratch, NLL$(\mu,\sigma)$", "ftLvbpropsrch": r"pretrained, NLL$(\mu,\sigma)$"}   # the D831 figures
STY = {"scrvb": {"color": "orange", "marker": "s"}, "ftLvb": {"color": "purple", "marker": "P"},
       "scrvbsrch": {"color": "orange", "marker": "s"}, "ftLvbsrch": {"color": "purple", "marker": "P"},
       "scrvbmse": {"color": "orange", "marker": "s", "open": True, "line": "--"},
       "ftLvbmse": {"color": "purple", "marker": "P", "open": True, "line": "--"},
       "scrvbmsesrch": {"color": "blue", "marker": "o", "line": "--"},
       "ftLvbmsesrch": {"color": "green", "marker": "D", "line": "--"},
       "scrvbpropsrch": {"color": "orange", "marker": "s"}, "ftLvbpropsrch": {"color": "purple", "marker": "P"},
       "ftLddgvbmsesrch": {"color": "purple", "marker": "s", "line": "--"},
       "ftLddgvbpropsrch": {"color": "green", "marker": "D"}, "ftLddgvbfix": {"color": "green", "marker": "D"},
       "ftLoff42vbfix": {"color": "blue", "marker": "o"}, "ftLoff43vbfix": {"color": "sky", "marker": "^"},
       "ftLddghardvbfix": {"color": "#8C510A", "marker": "v"}, "ftLddgrandvbfix": {"color": "vermillion", "marker": "X"},   # brown: vermillion read as scratch's orange
       "ftLddgsoftvbfix": {"color": "#882255", "marker": "*"}, "ftLddgrand10kvbfix": {"color": "#999933", "marker": "h"}}   # olive; nine srchsoft arms, no black (the truth line)   # not scratch's orange square
REG = {"x_g": r"$E_g/\sqrt{\hat s}$", "dR_g": r"$\min\Delta R(g,q)$"}


def seeds(a):
    return (42,) if a.endswith("mse") else SEEDS   # D831: one run per cell; D837 search bests: seeds 42-44 (step 29)


def tag(a, k, s):
    if a.startswith("ftLoff"):   # the L22 fine-tune search's best rerun from retrained parent p (job_rerun_trial.sh n=off<p>_<s>)
        t = tag("ftLvbpropsrch", k, 42)
        return t and f"{t}_rerunoff{a[6:8]}_{s}"
    if a in ("ftLddghardvbfix", "ftLddgrandvbfix", "ftLddgsoftvbfix", "ftLddgrand10kvbfix"):   # steps 33/34: job_rerun_trial.sh n=ddghard<s> / ddgrand<s> / ddgsoft<s> / ddgrand10k<s>
        t = tag("ftLvbpropsrch", k, 42)
        return t and f"{t}_rerun{a[3:-5]}{s}"
    if a == "ftLddgvbfix":   # the L22 fine-tune search's best trial rerun from the new parent (job_rerun_trial.sh n=ddg<s>)
        t = tag("ftLvbpropsrch", k, 42)
        return t and f"{t}_rerunddg{s}"
    if a.endswith("mse"):   # the searched cell's best trial, rerun on MSE (D831); step 34: the repaired (propsrch) bests
        t = s == 42 and tag(a[:-3] + "propsrch", k, 42)
        return t and t + "_rerunmse"
    sw = f"ltumk_shstd_{a}{'16k' if k >= 7 else ''}_{P}_d{k}"
    if not a.endswith("srch"):
        return f"{sw}__trial_{s:04d}"
    tr = best_trial(sw, every=k == 8 or widened(sw))
    return tr and f"{sw}__{tr}{'' if s == 42 else f'_reruns{s}'}"


def best_trial(sw, every=False):
    """A D820 search's best trial dir (lowest val_loss_no_reg): among its first 8 (transfer_read.best), or, for the
    10^4 searches widened to 16 trials (step 36, D791/D792 extension), among all observed; None before any result."""
    if not every:
        b = T.best(sw)
        return b and b[0]
    import glob
    rs = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "sweeps_local", sw, "results", "*.json"))]
    rs = [r for r in rs if r.get("val_loss") is not None and np.isfinite(r["val_loss"])]
    return os.path.basename(min(rs, key=lambda r: r["val_loss"])["run_dir"].rstrip("/")) if rs else None


def collect():
    args = [f"{t}@{P}" for a in ARMS for k in KS for s in SEEDS if (t := tag(a, k, s))]
    # off CC's login nodes the read is a CPU job: the first call submits it and exits non-zero (CCJ_NO_RESULT); the
    # owner runs the same command again once the job has ended (no waiting here)
    subprocess.run([sys.executable, os.path.join(HERE, "transfer_read.py"), "collect", *args], check=True)


def load():
    """The test reads by tag: transfer_read_uuddg.npz with the masked seed-42 re-reads of the D837 MSE search bests
    (transfer_read_masks.npz, step 32) in place of their earlier CC read without the propagator input (0/1), which
    scored runs trained with it on inputs they never saw."""
    z = dict(np.load(T.NPZ).items())
    mp = T.NPZ.replace("_uuddg.npz", "_masks.npz")
    if os.path.exists(mp):
        z.update(np.load(mp).items())
    return z


def terciles(x, ad):
    e = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
    i = np.clip(np.digitize(x, e[1:-1]), 0, 2)
    return [float(np.median(x[i == n])) for n in range(3)], [float(np.median(ad[i == n])) for n in range(3)]


def read():
    z = load()
    cells, recs, missing = {}, {"metric": [], "region": {r: [] for r in REG}}, []
    for a in ARMS:
        for k in (KS[:3] if a.endswith("msesrch") else KS):   # D840: the MSE search covers 10^2..10^3 only
            m, reg = {}, {r: [] for r in REG}
            for s in seeds(a):
                t = tag(a, k, s)
                if not t or f"{t}/vt" not in z:
                    missing.append(t)
                    continue
                vt, vp, b = z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"]
                m[s] = T.measures(vt, vp, b)
                km = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))
                ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                for r in REG:
                    reg[r].append(terciles(km[r], ad))
            if not m:
                continue
            c = {key: T.seed_stats([v[key] for v in m.values()]) for key in next(iter(m.values()))}
            c["seeds"] = sorted(m)
            c["seed42_med_abs_ln"] = m[42]["med_abs_ln"] if 42 in m else None
            c["incomplete"] = len(m) < len(seeds(a))   # fewer seeds than the design's three
            c["raw"] = {s: str(z[f"{tag(a, k, s)}/raw"]) for s in m}
            c["terciles"] = {r: {"x": np.median([v[0] for v in reg[r]], 0).tolist(),
                                 "med_abs_ln": np.median([v[1] for v in reg[r]], 0).tolist()} for r in REG}
            cells[f"{a}/d{k}"] = c
            med = c["med_abs_ln"]
            recs["metric"].append({"arm": a, "x": 10 ** (k / 2), "y": med["median"],
                                   "yerr": [med["median"] - med["min"], med["max"] - med["median"]],
                                   "n_seeds": len(m)})
    comp = {}
    # ratio num/den of 3-seed medians > 1: den is better; band: the larger of the two cells' seed max/min (design 00:32
    # outcomes (a) searched against fixed lr, (b) scratch against fine-tune)
    pairs = (("scrvb", "ftLvb"), ("scrvbsrch", "ftLvbsrch"), ("scrvb", "scrvbsrch"), ("ftLvb", "ftLvbsrch"),
             ("scrvbpropsrch", "scrvbmse"), ("ftLvbpropsrch", "ftLvbmse"),
             ("scrvbpropsrch", "ftLvbpropsrch"),
             ("scrvbmsesrch", "ftLddgvbmsesrch"), ("ftLvbmsesrch", "ftLddgvbmsesrch"),
             ("scrvbpropsrch", "ftLddgvbpropsrch"), ("ftLvbpropsrch", "ftLddgvbpropsrch"),
             ("scrvbpropsrch", "ftLddgvbfix"), ("ftLvbpropsrch", "ftLddgvbfix"),
             ("ftLvbpropsrch", "ftLoff42vbfix"), ("ftLoff42vbfix", "ftLddgvbfix"),
             ("ftLvbpropsrch", "ftLoff43vbfix"), ("ftLoff43vbfix", "ftLddgvbfix"),
             ("ftLoff42vbfix", "ftLoff43vbfix"),
             ("ftLddghardvbfix", "ftLddgvbfix"), ("ftLddgrandvbfix", "ftLddgvbfix"), ("ftLddghardvbfix", "ftLddgrandvbfix"),
             ("ftLvbpropsrch", "ftLddghardvbfix"), ("ftLoff42vbfix", "ftLddghardvbfix"), ("ftLoff43vbfix", "ftLddghardvbfix"),
             ("ftLvbpropsrch", "ftLddgrandvbfix"), ("ftLoff42vbfix", "ftLddgrandvbfix"), ("ftLoff43vbfix", "ftLddgrandvbfix"),
             ("ftLddgsoftvbfix", "ftLddgrandvbfix"), ("ftLddghardvbfix", "ftLddgsoftvbfix"), ("ftLddgsoftvbfix", "ftLddgvbfix"),
             ("ftLvbpropsrch", "ftLddgsoftvbfix"), ("ftLoff42vbfix", "ftLddgsoftvbfix"), ("ftLoff43vbfix", "ftLddgsoftvbfix"),
             ("ftLddgsoftvbfix", "ftLddgrand10kvbfix"), ("ftLddgrand10kvbfix", "ftLddgrandvbfix"),
             ("ftLvbpropsrch", "ftLddgrand10kvbfix"), ("ftLoff42vbfix", "ftLddgrand10kvbfix"), ("ftLoff43vbfix", "ftLddgrand10kvbfix"))   # step 34   # step 31 outcome: each retrained parent against L22 and L22ddg, and each other   # step 40 outcome rule; step 33: the repaired searches, rule (b); D831: band = the NLL cell's 3-seed max/min
    for k in KS:
        for na, da in pairs:
            s, f = cells.get(f"{na}/d{k}"), cells.get(f"{da}/d{k}")
            if not (s and f):
                continue
            r = s["med_abs_ln"]["median"] / f["med_abs_ln"]["median"]
            band = max(c["med_abs_ln"]["max"] / c["med_abs_ln"]["min"] for c in (s, f))
            comp[f"{na}_over_{da}/d{k}"] = {"ratio": r, "band": band,
                                            "verdict": (f"beyond, {da} better" if r > band else
                                                        f"beyond, {na} better" if 1 / r > band else "within")
                                            + (" (fewer than 3 seeds)" if s["incomplete"] or f["incomplete"] else "")}
    # D837, like for like: the MSE search's seed-42 best against the NLL search's seed-42 best; band = the NLL cell's
    # 3-seed max/min; the 3-seed median ratio beside it under the same rule
    for k in KS:
        for na, da in (("scrvbsrch", "scrvbmsesrch"), ("ftLvbsrch", "ftLvbmsesrch")):
            s, f = cells.get(f"{na}/d{k}"), cells.get(f"{da}/d{k}")
            if not (s and f and s["seed42_med_abs_ln"]):
                continue
            band = s["med_abs_ln"]["max"] / s["med_abs_ln"]["min"]   # the NLL cell's 3-seed max/min (D837 design)
            for key, r in (("s42", s["seed42_med_abs_ln"] / f["seed42_med_abs_ln"]),
                           ("median", s["med_abs_ln"]["median"] / f["med_abs_ln"]["median"])):   # 3-seed medians (step 29)
                comp[f"{na}_over_{da}_{key}/d{k}"] = {"ratio": r, "band": band,
                                                      "verdict": f"beyond, {da} better" if r > band else
                                                      f"beyond, {na} better" if 1 / r > band else "within"}
    for t in missing:
        print(f"MISSING from {T.NPZ}: {t}")
    json.dump({"src": "analysis/loop_transfer_uudd/uuddg_read.py read", "cells": cells, "comparison": comp,
               "missing": missing},
              open(OUT, "w"), indent=1)
    for k, v in comp.items():
        print(f"{k}: med|ln| ratio {v['ratio']:.3g}, band {v['band']:.3g}: {v['verdict']}")
    figures(z, cells, recs)
    prop = ("scrvbpropsrch", "ftLvbpropsrch")
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in prop for k in KS):
        # step 33: the repaired searches (masks 1/1) replace the sent _srch figures; the sent version kept as _v1
        import glob, shutil
        for f in glob.glob(os.path.join(FIG, "uuddg_srch_*")):
            b, e = os.path.basename(f).split(".", 1)
            v1 = os.path.join(FIG, f"{b}_v1.{e}")
            if not b.endswith("_v1") and not os.path.exists(v1):
                shutil.copy2(f, v1)
        figures(z, cells, recs, prop, "_srch")
    else:
        figures(z, cells, recs, ("scrvbsrch", "ftLvbsrch"), "_srch")
    mse = ("scrvbpropsrch", "scrvbmse", "ftLvbpropsrch", "ftLvbmse")
    if all(f"{a}/d{k}" in cells for a in mse for k in KS):
        # step 34: the D831 reruns of the repaired bests replace the sent _mse figures; the sent version kept as _v1
        import glob, shutil
        for f in glob.glob(os.path.join(FIG, "uuddg_mse_*")):
            b, e = os.path.basename(f).split(".", 1)
            if not b.endswith("_v1") and not os.path.exists(os.path.join(FIG, f"{b}_v1.{e}")):
                shutil.copy2(f, os.path.join(FIG, f"{b}_v1.{e}"))
        figures(z, cells, recs, mse, "_mse")
    msesrch = ("scrvbsrch", "scrvbmsesrch", "ftLvbsrch", "ftLvbmsesrch")
    if any(f"{a}/d4" in cells for a in msesrch[1::2]):
        figures(z, cells, {"metric": [r for r in recs["metric"] if r["x"] <= 10 ** 3.01]}, msesrch, "_msesrch")
    ddg = ("scrvbmsesrch", "ftLvbmsesrch", "ftLddgvbmsesrch")   # step 40: the new parent beside scratch and L22
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in ddg for k in (4, 5, 6)):
        figures(z, cells, {"metric": [r for r in recs["metric"] if r["x"] <= 10 ** 3.01]}, ddg, "_ddg")
    sddg = prop + ("ftLddgvbfix",)   # plan step 32: the sent from-scratch/fine-tuned figure with the new parent's arm
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in sddg for k in KS):
        figures(z, cells, recs, sddg, "_srchddg")
    soff = sddg + ("ftLoff42vbfix", "ftLoff43vbfix")   # step 31: the retrained parents beside L22 and L22ddg
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in soff for k in KS):
        figures(z, cells, recs, soff, "_srchoff")
    shard = ("scrvbpropsrch", "ftLvbpropsrch", "ftLoff42vbfix", "ftLoff43vbfix", "ftLddgvbfix", "ftLddgrandvbfix", "ftLddghardvbfix")   # step 33 (the sent _srchrand order, hard last)
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in shard for k in KS):
        figures(z, cells, recs, shard, "_srchhard")
    ssoft = shard + ("ftLddgsoftvbfix", "ftLddgrand10kvbfix")   # step 34: the soft-only parent beside the step-33 set
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in ssoft for k in KS):
        figures(z, cells, recs, ssoft, "_srchsoft")
    srand = tuple(a for a in shard if a != "ftLddghardvbfix")   # step 33 random half, read while the hard parent retrains (step 32)
    if all(f"{a}/d{k}" in cells and not cells[f"{a}/d{k}"]["incomplete"] for a in srand for k in KS):
        figures(z, cells, recs, srand, "_srchrand")




def figures(z, cells, recs, SET=("scrvb", "ftLvb"), sfx=""):
    """The fixed-lr figures (as sent 2026-12-04), or with SET = the searched arms and sfx "_srch" the D820 ones (the searched arms only)."""
    os.makedirs(SPECS, exist_ok=True)
    arms = {a: dict(STY[a], label=(NLL.get(a) if sfx in ("_mse", "_msesrch") else None) or NAME[a]) for a in SET}
    if sfx == "_msesrch":   # one colour per arm (scratch, pretrained), NLL solid filled, MSE dashed open and dodged in x
        for a in arms:
            arms[a].update(color="blue" if a.startswith("scr") else "vermillion",
                           **({"open": True, "line": "--", "dx": 1.04} if "mse" in a else {"line": "-"}))
    specs = [{"kind": "metric", "out": os.path.join(FIG, f"uuddg{sfx}_curve"),
              "records": [r for r in recs["metric"] if r["arm"] in arms], "arms": arms,
              "process": LAB, "legend": "lower left", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log",
              "ylabel": T.YLAB}]
    if sfx == "_srch":   # the legend of the version sent (68c9ec9d0, set in its spec): kept, never relabelled
        specs[0]["arms"] = {a: dict(arms[a], label="from scratch" if a.startswith("scr") else "fine-tuned") for a in arms}
    if sfx == "_srchddg":   # the _srch figure's arms and styles as sent; the fine-tuned arms named by their parent
        lab = {"scrvbpropsrch": "from scratch", "ftLvbpropsrch": r"fine-tuned, one-loop $2\to2$",
               "ftLddgvbfix": r"fine-tuned, $+\,e^+e^-\to d\bar d g$"}
        specs[0]["arms"] = {a: dict(arms[a], label=lab[a]) for a in arms}
    if sfx == "_srchoff":   # the arms differ only in the parent; s_p = the retrained parent's run seed
        lab = {"scrvbpropsrch": "from scratch", "ftLvbpropsrch": r"$2\to2$, A100",
               "ftLddgvbfix": r"$+\,e^+e^-\to d\bar d g$, V100",
               "ftLoff42vbfix": r"$2\to2$, V100, $s_p=42$",
               "ftLoff43vbfix": r"$2\to2$, V100, $s_p=43$"}
        specs[0]["arms"] = {a: dict(arms[a], label=lab[a]) for a in arms}
    if sfx in ("_srchhard", "_srchrand", "_srchsoft"):   # steps 33/34: the arms differ only in the parent's pools (and the 2->2 parent's GPU and seed)
        lab = {"scrvbpropsrch": "from scratch", "ftLvbpropsrch": r"$2\to2$, A100", "ftLoff42vbfix": r"$2\to2$, $s_p=42$", "ftLoff43vbfix": r"$2\to2$, $s_p=43$",
               "ftLddgvbfix": r"$+\,e^+e^-\to d\bar d g$, all 50k",
               "ftLddghardvbfix": r"$+\,e^+e^-\to d\bar d g$, $y\geq0.05$, 30k",
               "ftLddgrandvbfix": r"$+\,e^+e^-\to d\bar d g$, random 30k",
               "ftLddgsoftvbfix": r"$+\,e^+e^-\to d\bar d g$, $y<0.05$, 10.5k",
               "ftLddgrand10kvbfix": r"$+\,e^+e^-\to d\bar d g$, random 10.5k"}
        for a in arms:   # every panel of the set names the arms by their parent's pools
            arms[a]["label"] = lab[a]
        specs[0]["arms"] = arms
        # six or seven long labels: smallest legend font, upper right above the falling curves (lower left overflowed)
        specs[0].update(legend="upper right", ylim=[0.003, 20], legend_pt="min", process_loc="lower left")
        if sfx == "_srchsoft":   # nine arms: legend lower left under the falling curves, arms dodged in x so the seed bars separate
            specs[0].pop("ylim")
            specs[0].update(legend="lower left", process_loc="upper right")
            specs[0]["arms"] = {a: dict(st, dx=10 ** (0.035 * (i - (len(arms) - 1) / 2))) for i, (a, st) in enumerate(arms.items())}   # a copy: the other panels keep x
            # the cold read could not tell the arms apart at 10^2.5 on the 4-decade axis: ln(eps/eps_0) of each parent against scratch beside it
            r0 = {d["x"]: d["y"] for d in specs[0]["records"] if d["arm"] == "scrvbpropsrch"}
            specs[0]["records"] += [{"arm": d["arm"], "x": d["x"], "y": float(np.log(d["y"] / r0[d["x"]])), "lower": True}
                                    for d in specs[0]["records"] if d["arm"] != "scrvbpropsrch" and d["x"] in r0]
            specs[0].update(ylabel=r"$\epsilon=" + T.YLAB.strip("$") + "$", lower={"ylabel": r"$\ln(\epsilon/\epsilon_0)$"})
    if sfx == "_ddg":   # step 40: the arms differ only in the parent (none, one-loop 2->2, + e+e- -> d d~ g)
        lab = {"scrvbmsesrch": "from scratch", "ftLvbmsesrch": r"one-loop $2\to2$ pretrained",
               "ftLddgvbmsesrch": r"$+\,e^+e^-\to d\bar d g$ pretrained"}
        col = {"scrvbmsesrch": "blue", "ftLvbmsesrch": "vermillion", "ftLddgvbmsesrch": "green"}
        for a in arms:
            arms[a].update(label=lab[a], color=col[a], line="-")
    if sfx in ("_msesrch", "_ddg"):   # every D_train labelled, enough y ticks to read the values
        specs[0].update(xticks=[100, 10 ** 2.5, 1000], xticklabels=["$10^2$", "$10^{2.5}$", "$10^3$"],
                        yticks=[0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    if sfx == "_ddg":   # legend above the points (lower left it sat on the 10^3 points), process label below
        specs[0].update(ylim=[0.04, 3], legend="upper right", process_loc="lower left",
                        yticks=[0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 2])
    for k in ((4, 6) if sfx == "_msesrch" else (4, 5, 6) if sfx == "_ddg" else () if sfx == "_srchoff" else (5,) if sfx in ("_srchrand", "_srchhard", "_srchsoft") else (4, 8)):
        runs = {a: tag(a, k, 42) for a in SET if tag(a, k, 42) and f"{tag(a, k, 42)}/vt" in z}
        if not runs:
            continue
        d = {a: np.log(np.abs(z[f"{t}/vp"]) / np.abs(z[f"{t}/vt"])) for a, t in runs.items()}
        # D872 (Joaquin 2026-12-07, "the proper delta plots"): |Delta| on Rice-rule log bins, one line per arm, as nll5_s42
        v = {a: np.abs(x) for a, x in d.items()}
        allv = np.concatenate(list(v.values()))
        nb = int(np.ceil(2 * len(next(iter(v.values()))) ** (1 / 3)))   # Rice rule
        lo = np.quantile(allv, 0.001) if sfx == "_srchsoft" else allv[allv > 0].min()   # step 34: x from the 0.1% quantile, the few events under it counted in the first bin (np.maximum below), not three empty decades
        e = np.logspace(np.log10(lo), np.log10(allv.max()), nb + 1)
        e[[0, -1]] *= [0.999, 1.001]   # float round-off must not lose the extreme events
        specs.append({"kind": "delta", "abs": True, "out": os.path.join(FIG, f"uuddg{sfx}_delta_d{k}"), "arms": {a: arms[a] for a in SET},
                      "process": LAB.split(",")[0], "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)",
                      "legend": "upper left", "room": True,   # fit_top let a 4-arm legend sit on the peak (uuddg_mse_delta_d4)
                      "records": [{"arm": a, "edges": e.tolist(), "counts": np.histogram(np.maximum(x, e[0]), e)[0].tolist()}
                                  for a, x in v.items()]})
        km = {a: PC.measures(z[f"{t}/mom"].reshape(len(d[a]), -1)) for a, t in runs.items()}
        for key, xl in (("x_g", REG["x_g"]), ("dR_g", REG["dR_g"])):
            x0 = next(iter(km.values()))[key]
            e = np.quantile(x0, np.linspace(0, 1, 31)) if key == "x_g" else np.linspace(x0.min(), x0.max(), 31)
            specs.append({"kind": "truepred", "out": os.path.join(FIG, f"uuddg{sfx}_kin_{key}_d{k}"), "arms": {a: arms[a] for a in SET},
                          "process": LAB, "xlabel": xl, "ylabel": r"$\sum|V|$ per bin",
                          "ratio_label": "pred/true",
                          "records": [{"arm": a, "edges": e.tolist(),
                                       "pred": np.histogram(km[a][key], e, weights=np.abs(z[f"{t}/vp"]))[0].tolist(),
                                       "truth": np.histogram(km[a][key], e, weights=np.abs(z[f"{t}/vt"]))[0].tolist()}
                                      for a, t in runs.items()]})
        for r, xl in REG.items():
            specs.append({"kind": "metric", "out": os.path.join(FIG, f"uuddg{sfx}_region_{r}_d{k}"), "arms": {a: arms[a] for a in SET},
                          "process": LAB, "xlabel": xl, "ylabel": T.YLAB, "yscale": "log",
                          "xscale": "log" if r == "x_g" else "linear", "legend": "upper left",
                          "records": [{"arm": a, "x": x, "y": y} for a in SET if f"{a}/d{k}" in cells
                                      for x, y in zip(*cells[f"{a}/d{k}"]["terciles"][r].values())]})
            ys = [d["y"] for d in specs[-1]["records"]]   # headroom above the points for the legend and process label
            sp = max(max(ys) / min(ys), 1.5)   # room below the points for the process label, above for the legend
            specs[-1].update(ylim=[min(ys) / sp ** 0.6, max(ys) * sp ** 1.3], process_loc="lower right")
            if sfx in ("_msesrch", "_ddg"):   # labelled y ticks inside the range (a log axis under a decade labels one otherwise)
                lo, hi = specs[-1]["ylim"]
                specs[-1]["yticks"] = [t for t in (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 2, 3, 5)
                                       if lo <= t <= hi]
    if sfx in ("_srchhard", "_srchrand", "_srchsoft"):   # the long legend at the smallest font in every panel
        for sp in specs:
            sp["legend_pt"] = "min"
            if sfx == "_srchsoft" and sp["kind"] == "metric" and "_region_" in sp["out"]:   # step 34 v3: legend inside the axes, two columns
                # two columns of these names do not fit the fixed 2.4 in plot box (ps.legend drops to one), so nine rows: the data in the
                # axes' band 0.12-0.38 (the process label below, the legend above), y from the data
                ys = [r["y"] for r in sp["records"]]
                T_ = np.log10(max(ys) / min(ys)) / 0.26
                lo_ = np.log10(min(ys)) - 0.12 * T_
                sp.update(ncol=2, legend="upper left", room=False, legend_pt="min", process_loc="lower right",
                          ylim=[10 ** lo_, 10 ** (lo_ + T_)])
                continue
            if sp["kind"] == "delta":   # room grew y below 0 and the label sat on the peak: y from 0, top 2.8x the peak, legend right above it, label left over the empty bins; nine arms (step 34) need 6.5x: at 3.6x the legend sat on the peak and the label under it
                sp.update(room=False, legend="upper right", process_loc="upper left", ylim=[0, (2.8 if len(sp["records"]) <= 6 else 3.6 if len(sp["records"]) <= 7 else 6.5) * max(max(np.asarray(r["counts"]) / sum(r["counts"]) / np.diff(np.log10(r["edges"]))) for r in sp["records"])])
    if sfx == "_srchsoft":   # step 34 v3: one point per arm at D_train = 10^2.5, the 3-seed median with [min, max]
        c5 = {a: json.load(open(OUT))["cells"][f"{a}/d5"]["med_abs_ln"] for a in SET}
        specs.append({"kind": "ranked", "out": os.path.join(FIG, "uuddg_srchsoft_d5_arms"), "process": LAB, "process_loc": "lower right",
                      "xlabel": T.YLAB, "xscale": "log", "legend": "none", "height": 4.2,
                      "arms": {a: arms[a] for a in SET},
                      "records": [{"arm": a, "x": m["median"], "xerr": [m["median"] - m["min"], m["max"] - m["median"]]} for a, m in c5.items()]})
    for s in specs:
        f = os.path.join(SPECS, os.path.basename(s["out"]) + ".json")
        json.dump(s, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def claims():
    """The numbers of the D837/D840 write-up (docs/results.tex), from data/uuddg_read.json: per arm (scr, ft) and
    D_train exponent k, the 3-seed median and min/max of med|ln(|V_pred|/|V_true|)| for NLL and MSE, NLL/MSE and the band."""
    z = json.load(open(OUT))
    c, comp, out = z["cells"], z["comparison"], {}
    for short, na, da in (("scr", "scrvbsrch", "scrvbmsesrch"), ("ft", "ftLvbsrch", "ftLvbmsesrch")):
        for k in (4, 5, 6):
            m = {"nll": c[f"{na}/d{k}"]["med_abs_ln"], "mse": c[f"{da}/d{k}"]["med_abs_ln"]}
            r = comp[f"{na}_over_{da}_median/d{k}"]
            out[f"{short}_d{k}"] = {**{f"{a}_{q}": m[a][q] for a in m for q in ("median", "min", "max")},
                                    "ratio": r["ratio"], "band": r["band"],
                                    "ratio_s42": comp[f"{na}_over_{da}_s42/d{k}"]["ratio"]}
            # the same MSE cells against the NLL searches rerun with the propagator input and TF32 off (propsrch), which the
            # MSE runs trained with and the *srch NLL runs did not; band = the NLL cell's max/min, as the D837 design has it
            n = c[f"{na[:-4]}propsrch/d{k}"]["med_abs_ln"]
            out[f"{short}_matched_d{k}"] = {**{f"nll_{q}": n[q] for q in ("median", "min", "max")},
                                            "ratio": n["median"] / m["mse"]["median"], "band": n["max"] / n["min"]}
        for k in (7, 8):   # D831: the NLL search best rerun on MSE without a search (one seed), NLL 3-seed median / MSE
            r = comp.get(f"{na}_over_{na[:-4]}mse/d{k}")   # absent since read() pairs the repaired (propsrch) bests
            if r:
                out[f"{short}_d831_d{k}"] = r["ratio"]
    if "ftLoff42vbfix/d5" in c:   # step 31: the retrained one-loop 2->2 parents against L22 and L22ddg (medians, ratios, bands)
        arm = {"l22": "ftLvbpropsrch", "ddg": "ftLddgvbfix", "off42": "ftLoff42vbfix", "off43": "ftLoff43vbfix"}
        for k in (5, 6):
            o = {a: c[f"{v}/d{k}"]["med_abs_ln"]["median"] for a, v in arm.items()}
            for p in ("off42", "off43"):
                for na, da, key in ((arm["l22"], arm[p], f"l22_over_{p}"), (arm[p], arm["ddg"], f"{p}_over_ddg")):
                    o[key] = comp[f"{na}_over_{da}/d{k}"]["ratio"]
                    o[key + "_band"] = comp[f"{na}_over_{da}/d{k}"]["band"]
            o["off42_over_off43"] = comp[f"ftLoff42vbfix_over_ftLoff43vbfix/d{k}"]["ratio"]
            out[f"pool_d{k}"] = o
    if "ftLddghardvbfix/d5" in c:   # step 33 (D844): hard (y >= 0.05) and random 30k e+e- -> d d~ g rows in the parent
        arm = {"scr": "scrvbpropsrch", "l22": "ftLvbpropsrch", "off42": "ftLoff42vbfix", "off43": "ftLoff43vbfix",
               "ddg": "ftLddgvbfix", "rand": "ftLddgrandvbfix", "hard": "ftLddghardvbfix"}
        reg = json.load(open(os.path.join(HERE, "data", "uuddg_regions.json")))
        for k in (4, 5, 6, 7, 8):
            o = {a: c[f"{v}/d{k}"]["med_abs_ln"]["median"] for a, v in arm.items()}
            for a in ("hard", "rand"):
                o[a + "_min"], o[a + "_max"] = (c[f"{arm[a]}/d{k}"]["med_abs_ln"][q] for q in ("min", "max"))
            for na, da in (("hard", "rand"), ("rand", "ddg"), ("hard", "ddg"), ("l22", "hard"), ("off42", "hard"),
                           ("off43", "hard"), ("l22", "rand"), ("off42", "rand"), ("off43", "rand")):
                r = comp[f"{arm[na]}_over_{arm[da]}/d{k}"]
                o[f"{na}_over_{da}"], o[f"{na}_over_{da}_band"] = r["ratio"], r["band"]
            for a in ("hard", "rand", "ddg", "l22", "off42", "off43", "scr"):
                if f"{arm[a]}/d{k}" in reg:
                    o[a + "_below"], o[a + "_above"] = (reg[f"{arm[a]}/d{k}"][s]["median"] for s in ("below", "above"))
            if f"{arm['hard']}/d{k}" in reg:
                o["frac_below"] = reg[f"{arm['hard']}/d{k}"]["frac_below"]
            if f"ftLddgsoftvbfix/d{k}" in c:   # step 34: the random 30000's soft rows alone
                o["soft"] = c[f"ftLddgsoftvbfix/d{k}"]["med_abs_ln"]["median"]
                o["soft_min"], o["soft_max"] = (c[f"ftLddgsoftvbfix/d{k}"]["med_abs_ln"][q] for q in ("min", "max"))
                ar = dict(arm, soft="ftLddgsoftvbfix", r10k="ftLddgrand10kvbfix")
                # per seed (n=3: min, median, max are the seeds): the best seed of the three 2->2 parents against soft's worst
                p22 = [c[f"{arm[a]}/d{k}"]["med_abs_ln"] for a in ("l22", "off42", "off43") if f"{arm[a]}/d{k}" in c]
                if len(p22) == 3:
                    o["p22_seed_min"], o["p22_seed_max"] = min(m["min"] for m in p22), max(m["max"] for m in p22)
                    o["off43_min"], o["off43_max"] = p22[2]["min"], p22[2]["max"]
                    o["p22_seed_min_over_soft_max"] = o["p22_seed_min"] / o["soft_max"]
                pairs = [("soft", "rand"), ("hard", "soft"), ("soft", "ddg"), ("l22", "soft"), ("off42", "soft"), ("off43", "soft")]
                if f"ftLddgrand10kvbfix/d{k}" in c:   # the row-count control
                    o["r10k"] = c[f"ftLddgrand10kvbfix/d{k}"]["med_abs_ln"]["median"]
                    o["r10k_min"], o["r10k_max"] = (c[f"ftLddgrand10kvbfix/d{k}"]["med_abs_ln"][q] for q in ("min", "max"))
                    if f"ftLddgrand10kvbfix/d{k}" in reg:
                        o["r10k_below"], o["r10k_above"] = (reg[f"ftLddgrand10kvbfix/d{k}"][q]["median"] for q in ("below", "above"))
                    pairs += [("soft", "r10k"), ("r10k", "rand"), ("l22", "r10k"), ("off42", "r10k"), ("off43", "r10k")]
                for na, da in pairs:
                    r = comp[f"{ar[na]}_over_{ar[da]}/d{k}"]
                    o[f"{na}_over_{da}"], o[f"{na}_over_{da}_band"] = r["ratio"], r["band"]
                if f"ftLddgsoftvbfix/d{k}" in reg:
                    o["soft_below"], o["soft_above"] = (reg[f"ftLddgsoftvbfix/d{k}"][q]["median"] for q in ("below", "above"))
            out[f"split_d{k}"] = o
    # 2026-12-14 (Joaquin: no transfer at any D_train): every pretrained arm against from scratch, per D_train;
    # scr_over_<a> = scratch median / arm median, band = max(the two cells' seed max/min) as the step-33/34 rule
    vs = {"l22": "ftLvbpropsrch", "off42": "ftLoff42vbfix", "off43": "ftLoff43vbfix", "ddg": "ftLddgvbfix", "rand": "ftLddgrandvbfix",
          "hard": "ftLddghardvbfix", "soft": "ftLddgsoftvbfix", "r10k": "ftLddgrand10kvbfix"}
    for k in KS:
        s = c[f"scrvbpropsrch/d{k}"]["med_abs_ln"]
        o = {"scr": s["median"], "scr_min": s["min"], "scr_max": s["max"]}
        for a, v in vs.items():
            if f"{v}/d{k}" in c:
                m = c[f"{v}/d{k}"]["med_abs_ln"]
                o[f"scr_over_{a}"] = s["median"] / m["median"]
                o[f"scr_over_{a}_band"] = max(s["max"] / s["min"], m["max"] / m["min"])
                o[a], o[a + "_min"], o[a + "_max"] = m["median"], m["min"], m["max"]
        r = [o[f"scr_over_{a}"] for a in vs if f"scr_over_{a}" in o]
        o["scr_over_min"], o["scr_over_max"] = min(r), max(r)
        out[f"vs_scr_d{k}"] = o
    print(json.dumps(out))


def matchedfig():
    """The D837 MSE search cells beside the NLL searches rerun with the propagator input (claims' *_matched_*), 10^2 to
    10^3, 3-seed median with min and max; the uuddg_msesrch_curve layout. Figure figs_uuddg/uuddg_msesrch_matched_curve."""
    c = json.load(open(OUT))["cells"]
    s = json.load(open(os.path.join(SPECS, "uuddg_msesrch_curve.json")))
    s["out"] = os.path.join(FIG, "uuddg_msesrch_matched_curve")
    s["ylim"] = [0.012, 1.0]   # the legend below the curves
    s["yticks"] = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    s["arms"], s["records"] = {}, []
    for a, lab, dx in (("scrvbpropsrch", "from scratch, NLL", 0.91), ("scrvbmsesrch", "from scratch, MSE", 0.97),
                       ("ftLvbpropsrch", "fine-tuned, NLL", 1.03), ("ftLvbmsesrch", "fine-tuned, MSE", 1.10)):
        mse = "mse" in a
        s["arms"][a] = {"color": "blue" if a.startswith("scr") else "vermillion", "marker": "s" if a.startswith("scr") else "o",
                        "label": lab, "line": "--" if mse else "-", "dx": dx, **({"open": True} if mse else {})}
        for k in KS[:3]:
            m = c[f"{a}/d{k}"]["med_abs_ln"]
            s["records"].append({"arm": a, "x": 10 ** (k / 2), "y": m["median"],
                                 "yerr": [m["median"] - m["min"], m["max"] - m["median"]]})
    f = os.path.join(SPECS, "uuddg_msesrch_matched_curve.json")
    json.dump(s, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def profile():
    """D844 (why nothing transfers): the median of ln|V/B| in 10 equal-count bins of E_g/sqrt(s_hat) on the 5000 test
    events, true against each arm's prediction (the NLL and the MSE searches' bests, scratch and pretrained), one panel
    per D_train 10^2, 10^2.5, 10^3; per bin the median over seeds 42-44 of each seed's bin median (the truth is the same
    test events in every run). Figure figs_uuddg/uuddg_profile_x_g; numbers printed."""
    z = load()
    t0 = tag("scrvbsrch", 4, 42)
    x0 = PC.measures(z[f"{t0}/mom"].reshape(len(z[f"{t0}/vt"]), -1))["x_g"]
    e = np.quantile(x0, np.linspace(0, 1, 11))   # bin edges from one run's test events, kept for every run

    def prof(t, key):   # bin medians of ln|V/B| of run t's own test events (runs may order or frame them differently)
        vt, b = z[f"{t}/vt"], z[f"{t}/born"]
        x = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))["x_g"]
        i = np.clip(np.digitize(x, e[1:-1]), 0, 9)
        r = np.log(np.abs(z[f"{t}/{key}"] / b))
        return [float(np.median(r[i == n])) for n in range(10)], [float(np.median(x[i == n])) for n in range(10)]
    SET = ("scrvbsrch", "ftLvbsrch", "scrvbmsesrch", "ftLvbmsesrch")
    arms = {"true": {"color": "black", "marker": "o", "label": "true"}}
    arms.update({a: dict(color="blue" if a.startswith("scr") else "vermillion", marker=STY[a]["marker"],
                         label=("scratch" if a.startswith("scr") else "pretrained") + (", MSE" if "mse" in a else ", NLL"),
                         **({"open": True, "line": "--"} if "mse" in a else {})) for a in SET})
    recs, out = [], {}
    ytrue, xc = prof(t0, "vt")
    for pi, k in enumerate((4, 5, 6)):
        recs += [{"panel": pi, "arm": "true", "x": xx, "y": yy} for xx, yy in zip(xc, ytrue)]
        for a in SET:
            y = np.median([prof(tag(a, k, s), "vp")[0] for s in SEEDS], 0).tolist()
            out[f"{a}/d{k}"] = y
            recs += [{"panel": pi, "arm": a, "x": xx, "y": yy} for xx, yy in zip(xc, y)]
    out["true"], out["x"] = ytrue, xc
    print(json.dumps(out))
    spec = {"kind": "panels", "out": os.path.join(FIG, "uuddg_profile_x_g"), "arms": arms, "records": recs,
            "panels": [{"label": f"$D_{{\\rm train}}={lab}$"} for lab in ("10^2", "10^{2.5}", "10^3")],
            "process": LAB, "xlabel": REG["x_g"], "legend": "upper right", "legend_panel": 2,
            "ylabel": r"$\mathrm{med}\,\ln|V/B|$ per bin", "panel_loc": "lower left"}
    f = os.path.join(SPECS, "uuddg_profile_x_g.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def curves():
    """D844: validation mu-MSE <(mu - y)^2>_val (standardized ln|V/B|) against the training step of the NLL searches'
    bests, scratch and pretrained, seeds 42-44, one panel per D_train 10^2, 10^2.5, 10^3, the kept checkpoint (the
    validation NLL minimum) marked; from data/uuddg_curves.json (train_curves.py uuddg collect). Figure
    figs_uuddg/uuddg_why_curves; prints step 0, the kept step and the curve minimum per run."""
    have = json.load(open(os.path.join(HERE, "data", "uuddg_curves.json")))
    recs, arms = [], {}
    for pi, k in enumerate((4, 5, 6)):
        for a, col, lab in (("scrvbsrch", "blue", "scratch"), ("ftLvbsrch", "vermillion", "pretrained")):
            arms[a] = {"label": lab, "color": col, "marker": None, "line": "-", "lw": 1}
            for s in SEEDS:
                r = have.get(tag(a, k, s).replace("__", "/"))
                st, m = np.array(r["steps"], float), np.array(r["mse"], float)
                j = int(np.flatnonzero(st == r["best_step"])[0])
                n = f"{a}{s}"
                arms.setdefault(n, {"label": None, "color": col, "marker": None, "line": "-", "lw": 1})
                recs += [{"arm": n, "panel": pi, "x": float(x), "y": float(y)} for x, y in zip(st, m) if np.isfinite(y)]
                recs.append({"arm": "kept", "panel": pi, "x": float(st[j]), "y": float(m[j])})
                i = int(np.nanargmin(m))
                print(f"{a} d{k} s{s}: step {st[0]:.0f} {m[0]:.3f}, kept {st[j]:.0f} {m[j]:.3f}, min {st[i]:.0f} {m[i]:.3f}")
    arms = {a: dict(v, key=True) if a in ("scrvbsrch", "ftLvbsrch") else v for a, v in arms.items()}
    arms["kept"] = {"label": "kept checkpoint", "color": "black", "marker": "o", "line": ""}
    spec = {"kind": "panels", "out": os.path.join(FIG, "uuddg_why_curves"), "records": recs, "arms": arms,
            "panels": [{"label": f"$D_{{\\rm train}}={lab}$"} for lab in ("10^2", "10^{2.5}", "10^3")],
            "sharey": True, "yscale": "log", "xlabel": "training step", "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$",
            "process": LAB, "legend": "upper right", "legend_panel": 2, "panel_loc": "lower left"}
    f = os.path.join(SPECS, "uuddg_why_curves.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def nll5():
    """Joaquin 2026-12-07 16:13 'Can you redraw the figures with only the nll plots and all five D points? and with the
    proper delta plots as I asked for today': the NLL searches' bests (D820: scratch V/B and the fine-tune from
    ltu_pre_vb_L22, each cell the search's first-8 best and its reruns at seeds 43, 44; 10^3.5, 10^4 from the 16000-step
    searches) at D_train 10^2..10^4. Figures figs_uuddg/uuddg_nll5_*: the test error against D_train (3-seed median,
    bars min to max), the E_g/sqrt(s_hat) profile, the validation mu-MSE curves, one panel per D_train (two columns, the
    legend in the sixth cell); per D_train the Delta histogram (1/N dN/dlog10|Delta| of |Delta| = |ln(|V_pred|/|V_true|)|
    on Rice-rule log-spaced bins, 12:44 'absolute value of the delta and plot in a logscale') and the true against
    predicted sum|V| in E_g/sqrt(s_hat) and min Delta R(g, q) (ratio limits holding every bin, 13:11); the delta and
    kinematic figures pool the three seeds' test events."""
    z = load()
    cells = json.load(open(OUT))["cells"]
    SET = ("scrvbsrch", "ftLvbsrch")
    arms = {a: {"label": "from scratch" if a.startswith("scr") else "fine-tuned", "line": "-",
                "color": "blue" if a.startswith("scr") else "vermillion", "marker": STY[a]["marker"]} for a in SET}
    DL = {k: f"10^{{{k / 2:g}}}" for k in KS}
    pan = [{"label": f"$D_{{\\rm train}}={DL[k]}$"} for k in KS]
    specs, runs = [], {}
    for a in SET:
        for k in KS:
            runs[a, k] = [tag(a, k, s) for s in SEEDS]
            print(f"{a} d{k}: " + ", ".join(runs[a, k]))
    recs = []
    for a in SET:
        for k in KS:
            m = cells[f"{a}/d{k}"]["med_abs_ln"]
            assert cells[f"{a}/d{k}"]["seeds"] == list(SEEDS), (a, k)
            recs.append({"arm": a, "x": 10 ** (k / 2), "y": m["median"], "yerr": [m["median"] - m["min"], m["max"] - m["median"]]})
    specs.append({"kind": "metric", "out": os.path.join(FIG, "uuddg_nll5_curve"), "records": recs, "arms": arms,
                  "process": LAB, "legend": "lower left", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log",
                  "ylabel": T.YLAB})
    # profile: med ln|V/B| per equal-count E_g/sqrt(s_hat) decile (edges from one run's test events), seed median
    t0 = runs["scrvbsrch", 4][0]
    x0 = PC.measures(z[f"{t0}/mom"].reshape(len(z[f"{t0}/vt"]), -1))["x_g"]
    e10 = np.quantile(x0, np.linspace(0, 1, 11))

    def prof(t, key):
        vt, b = z[f"{t}/vt"], z[f"{t}/born"]
        x = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))["x_g"]
        i = np.clip(np.digitize(x, e10[1:-1]), 0, 9)
        r = np.log(np.abs(z[f"{t}/{key}"] / b))
        return [float(np.median(r[i == n])) for n in range(10)], [float(np.median(x[i == n])) for n in range(10)]
    ytrue, xc = prof(t0, "vt")
    parms = {"true": {"color": "black", "marker": "o", "label": "true"}, **arms}
    precs = []
    for pi, k in enumerate(KS):
        precs += [{"panel": pi, "arm": "true", "x": xx, "y": yy} for xx, yy in zip(xc, ytrue)]
        for a in SET:
            y = np.median([prof(t, "vp")[0] for t in runs[a, k]], 0)
            precs += [{"panel": pi, "arm": a, "x": xx, "y": float(yy)} for xx, yy in zip(xc, y)]
    specs.append({"kind": "panels", "out": os.path.join(FIG, "uuddg_nll5_profile_x_g"), "arms": parms, "records": precs,
                  "panels": pan, "ncols": 2, "process": LAB, "xlabel": REG["x_g"],
                  "ylabel": r"$\mathrm{med}\,\ln|V/B|$ per bin", "panel_loc": "lower left"})
    # validation mu-MSE against step, every seed, the kept checkpoint marked
    have = json.load(open(os.path.join(HERE, "data", "uuddg_curves.json")))
    carms, crecs = {}, []
    for pi, k in enumerate(KS):
        for a in SET:
            carms[a] = dict(arms[a], marker=None, key=True)
            for t in runs[a, k]:
                r = have[t.replace("__", "/")]
                st, mm = np.array(r["steps"], float), np.array(r["mse"], float)
                j = int(np.flatnonzero(st == r["best_step"])[0])
                n = t
                carms.setdefault(n, dict(arms[a], label=None, marker=None))
                crecs += [{"arm": n, "panel": pi, "x": float(x), "y": float(y)} for x, y in zip(st, mm) if np.isfinite(y)]
                crecs.append({"arm": "kept", "panel": pi, "x": float(st[j]), "y": float(mm[j])})
    carms["kept"] = {"label": "kept checkpoint", "color": "black", "marker": "o", "line": ""}
    specs.append({"kind": "panels", "out": os.path.join(FIG, "uuddg_nll5_val_curves"), "records": crecs, "arms": carms,
                  "panels": pan, "ncols": 2, "sharey": True, "yscale": "log", "xlabel": "training step",
                  "ylabel": r"$\langle(\mu-y)^2\rangle_{\rm val}$", "process": LAB, "panel_loc": "lower left"})
    # |Delta| histograms, Rice rule on the pooled events (2 n^(1/3) bins), log-spaced edges over every arm and D_train
    ad = {(a, k): np.concatenate([np.abs(np.log(np.abs(z[f"{t}/vp"]) / np.abs(z[f"{t}/vt"]))) for t in runs[a, k]])
          for a in SET for k in KS}
    allv = np.concatenate(list(ad.values()))
    lo, hi = allv[allv > 0].min(), allv.max()
    nb = int(np.ceil(2 * len(next(iter(ad.values()))) ** (1 / 3)))
    edges = np.logspace(np.log10(lo), np.log10(hi), nb + 1)
    drecs = []
    for pi, k in enumerate(KS):
        for a in SET:
            v = ad[a, k]
            h = np.histogram(np.clip(v, lo, None), edges)[0] / len(v) / np.diff(np.log10(edges))   # |Delta| = 0 into the first bin
            drecs += [{"panel": pi, "arm": a, "x": float(x), "y": float(y)} for x, y in zip(edges, list(h) + [h[-1]])]
    darms = {a: dict(arms[a], marker=None, step=True) for a in SET}
    specs.append({"kind": "panels", "out": os.path.join(FIG, "uuddg_nll5_delta"), "records": drecs, "arms": darms,
                  "panels": pan, "ncols": 2, "xscale": "log", "process": LAB, "panel_loc": "upper left",
                  "xlabel": r"$|\Delta|=|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$",
                  "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\Delta|$"})
    # true against predicted sum|V| per bin, three seeds pooled, per D_train
    for k in KS:
        for key, xl in (("x_g", REG["x_g"]), ("dR_g", REG["dR_g"])):
            km = {t: PC.measures(z[f"{t}/mom"].reshape(len(z[f"{t}/vt"]), -1))[key] for a in SET for t in runs[a, k]}
            xa = np.concatenate(list(km.values()))
            e = np.quantile(xa, np.linspace(0, 1, 31)) if key == "x_g" else np.linspace(xa.min(), xa.max(), 31)
            specs.append({"kind": "truepred", "out": os.path.join(FIG, f"uuddg_nll5_kin_{key}_d{k}"), "arms": arms,
                          "process": LAB, "xlabel": xl, "ylabel": r"$\sum|V|$ per bin", "ratio_label": "pred/true",
                          "ratio": "data", **({"xscale": "log"} if key == "x_g" else {}),
                          "records": [{"arm": a, "edges": e.tolist(),
                                       "pred": sum(np.histogram(km[t], e, weights=np.abs(z[f"{t}/vp"]))[0] for t in runs[a, k]).tolist(),
                                       "truth": sum(np.histogram(km[t], e, weights=np.abs(z[f"{t}/vt"]))[0] for t in runs[a, k]).tolist()}
                                      for a in SET]})
    for sp in specs:
        f = os.path.join(SPECS, os.path.basename(sp["out"]) + ".json")
        json.dump(sp, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def nll5_s42(arms_of="srch"):
    """Joaquin 2026-12-07 (redraw of the two NLL arms): per D_train 10^2..10^4, on the 5000 test events of the seed-42
    runs only: the |Delta| = |ln(|V_pred|/|V_true|)| histogram (plot.py kind delta, "abs": Rice-rule log bins, one line
    per arm) and the true against predicted sum|V| in E_g/sqrt(s_hat) and min Delta R(g, q). Figures
    figs_uuddg/uuddg_nll5s42_{delta,kin_x_g,kin_dR_g}_d{4..8}. `nll5_s42 propsrch` draws the step-33 repaired
    searches (masks 1/1) into the same files; the version sent before is kept as <name>_v1 (.png, .pdf and the plot.py side files)."""
    z = load()
    SET = (f"scrvb{arms_of}", f"ftLvb{arms_of}")
    arms = {a: {"label": "from scratch" if a.startswith("scr") else "fine-tuned", "line": "-",
                "color": "blue" if a.startswith("scr") else "vermillion", "marker": STY[a]["marker"]} for a in SET}
    if arms_of != "srch":   # keep the sent version beside the redraw
        import shutil
        for k in KS:
            for b in ("delta", "kin_x_g", "kin_dR_g"):
                for ext in (".png", ".pdf", ".data.json", ".layout.json", ".legend.txt"):
                    f = os.path.join(FIG, f"uuddg_nll5s42_{b}_d{k}{ext}")
                    v1 = f.replace(ext, "_v1" + ext)
                    if os.path.exists(f) and not os.path.exists(v1):
                        shutil.copy2(f, v1)
    runs = {(a, k): tag(a, k, 42) for a in SET for k in KS}
    miss = [(a, k) for (a, k), t in runs.items() if not t or f"{t}/vt" not in z]
    assert not miss, f"predictions missing for {miss}"
    lnr = {(a, k): np.log(np.abs(z[f"{t}/vp"]) / np.abs(z[f"{t}/vt"])) for (a, k), t in runs.items()}
    nb = int(np.ceil(2 * len(next(iter(lnr.values()))) ** (1 / 3)))   # Rice rule
    specs = []
    for k in KS:
        v = {a: np.abs(lnr[a, k]) for a in SET}
        allv = np.concatenate(list(v.values()))
        e = np.logspace(np.log10(allv[allv > 0].min()), np.log10(allv.max()), nb + 1)
        e[[0, -1]] *= [0.999, 1.001]   # float round-off must not lose the extreme events
        recs = [{"arm": a, "edges": e.tolist(), "counts": np.histogram(np.maximum(x, e[0]), e)[0].tolist()} for a, x in v.items()]
        assert all(sum(r["counts"]) == v[r["arm"]].size for r in recs)
        specs.append({"kind": "delta", "abs": True, "out": os.path.join(FIG, f"uuddg_nll5s42_delta_d{k}"), "arms": arms,
                      "process": LAB.split(",")[0], "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)",
                      "legend": "upper left", "fit_top": True, "records": recs})
        km = {a: PC.measures(z[f"{runs[a, k]}/mom"].reshape(len(v[a]), -1)) for a in SET}
        for key, xl in (("x_g", REG["x_g"]), ("dR_g", REG["dR_g"])):
            x0 = km[SET[0]][key]
            ed = np.quantile(x0, np.linspace(0, 1, 31)) if key == "x_g" else np.linspace(x0.min(), x0.max(), 31)
            specs.append({"kind": "truepred", "out": os.path.join(FIG, f"uuddg_nll5s42_kin_{key}_d{k}"), "arms": arms,
                          "process": LAB, "xlabel": xl, "ylabel": r"$\sum|V|$ per bin", "ratio_label": "pred/true",
                          "ratio": "data", **({"xscale": "log"} if key == "x_g" else {}),
                          "records": [{"arm": a, "edges": ed.tolist(),
                                       "pred": np.histogram(km[a][key], ed, weights=np.abs(z[f"{runs[a, k]}/vp"]))[0].tolist(),
                                       "truth": np.histogram(km[a][key], ed, weights=np.abs(z[f"{runs[a, k]}/vt"]))[0].tolist()}
                                      for a in SET]})
    for sp in specs:
        f = os.path.join(SPECS, os.path.basename(sp["out"]) + ".json")
        json.dump(sp, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def nll5_s42_numbers():
    """Step 35: the numbers under the nll5s42 figures, sent version (srch, no propagator input) against the redraw
    (propsrch, masks 1/1), seed 42: med|Delta| per arm and D_train, and per kinematic figure the bin-wise pred/true of
    sum|V| (its median |ln| over the 30 bins and the value in the first and last bin). Writes data/uuddg_nll5s42.json."""
    z = load()
    out = {}
    for ver in ("srch", "propsrch"):
        for a0 in ("scrvb", "ftLvb"):
            a = a0 + ver
            for k in KS:
                t = tag(a, k, 42)
                vt, vp = z[f"{t}/vt"], z[f"{t}/vp"]
                km = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))
                c = {"run": t, "med_abs_delta": float(np.median(np.abs(np.log(np.abs(vp) / np.abs(vt)))))}
                for key in REG:
                    x = km[key]   # binning as nll5_s42 (edges from the scratch arm there; here each arm's own)
                    ed = np.quantile(x, np.linspace(0, 1, 31)) if key == "x_g" else np.linspace(x.min(), x.max(), 31)
                    r = np.histogram(x, ed, weights=np.abs(vp))[0] / np.histogram(x, ed, weights=np.abs(vt))[0]
                    c[key] = {"med_abs_ln_ratio": float(np.median(np.abs(np.log(r)))), "first": float(r[0]), "last": float(r[-1])}
                out[f"{ver}/{a0}/d{k}"] = c
    json.dump({"src": "analysis/loop_transfer_uudd/uuddg_read.py nll5_s42_numbers", "cells": out},
              open(os.path.join(HERE, "data", "uuddg_nll5s42.json"), "w"), indent=1)
    for k in KS:
        for a0 in ("scrvb", "ftLvb"):
            o, n = out[f"srch/{a0}/d{k}"], out[f"propsrch/{a0}/d{k}"]
            print(f"d{k} {a0}: med|D| {o['med_abs_delta']:.4f} -> {n['med_abs_delta']:.4f}; "
                  + "; ".join(f"{key} med|ln p/t| {o[key]['med_abs_ln_ratio']:.3f}->{n[key]['med_abs_ln_ratio']:.3f} "
                              f"first {o[key]['first']:.3f}->{n[key]['first']:.3f} last {o[key]['last']:.3f}->{n[key]['last']:.3f}"
                              for key in REG))


def regions(cut="0.05"):
    """D844 (plan step 33): where on the target the e+e- -> d d~ g parent's gain sits. Test events split by their smallest
    invariant y = min(min_ij s_ij, min_a 2 p_a.p_g)/s_hat (final pairs and gluon-beam, pool_coverage.measures y_min/y_ig)
    at `cut` (0.05: the smallest -t/s_hat the one-loop 2->2 parent pools reach under |cos theta| < 0.9): per arm and
    D_train 10^2..10^3, the 3-seed median [min, max] of med|ln(|V_pred|/|V_true|)| on each side. data/uuddg_regions.json."""
    z, c, out = load(), float(cut), {"cut": float(cut)}
    for k in (4, 5, 6):
        for a in ("scrvbpropsrch", "ftLvbpropsrch", "ftLoff42vbfix", "ftLoff43vbfix", "ftLddgvbfix",
                  "ftLddghardvbfix", "ftLddgrandvbfix", "ftLddgsoftvbfix", "ftLddgrand10kvbfix"):
            if not all(f"{tag(a, k, s)}/vt" in z for s in SEEDS):   # step 33's arms until collected
                continue
            per = []
            for s in SEEDS:
                t = tag(a, k, s)
                vt, vp = z[f"{t}/vt"], z[f"{t}/vp"]
                m = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))
                soft = np.minimum(m["y_min"], m["y_ig"]) < c
                ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                per.append((np.median(ad[soft]), np.median(ad[~soft]), soft.mean()))
            p = np.array(per)
            out[f"{a}/d{k}"] = {r: {"median": float(np.median(p[:, i])), "min": float(p[:, i].min()),
                                    "max": float(p[:, i].max())} for i, r in enumerate(("below", "above"))}
            out[f"{a}/d{k}"]["frac_below"] = float(p[0, 2])
            o = out[f"{a}/d{k}"]
            print(f"REGIONS {a} d{k} below {o['below']['median']:.3f} [{o['below']['min']:.3f},{o['below']['max']:.3f}] "
                  f"above {o['above']['median']:.3f} [{o['above']['min']:.3f},{o['above']['max']:.3f}] "
                  f"frac_below {o['frac_below']:.3f}")
    json.dump(out, open(os.path.join(HERE, "data", "uuddg_regions.json"), "w"), indent=1)


def masks():
    """Step 32 (2026-12-07): the D837 MSE search bests (seed 42) scored with the propagator input (masks 1/1,
    FA-ccin2p3-7ece38dd, out zz_delta_masks: LTR_FAM=ltumk_masks_ LTR_EVDIR=zz_delta_masks transfer_read.py collect)
    against their earlier CC read without it (0/1, FA-ccin2p3-921c44f2, in transfer_read_uuddg.npz); same weights,
    same test events. Prints one MASKS line per run: test med|ln(|V_pred|/|V_true|)| without, with, and with/without."""
    old, new = np.load(T.NPZ), np.load(T.NPZ.replace("_uuddg.npz", "_masks.npz"))
    out = {}
    for a in ("scrvbmsesrch", "ftLvbmsesrch"):
        for k in KS[:3]:
            t = tag(a, k, 42)
            assert np.array_equal(old[f"{t}/vt"], new[f"{t}/vt"]), t   # the same test events
            m0, m1 = (T.measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"])["med_abs_ln"] for z in (old, new))
            out[f"{a}/d{k}"] = {"tag": t, "without": m0, "with": m1, "with_over_without": m1 / m0}
            print("MASKS", a, f"d{k}", t, f"{m0:.4f} {m1:.4f} {m1 / m0:.3f}")
    json.dump(out, open(os.path.join(HERE, "data", "uuddg_masks_reread.json"), "w"), indent=1)



# The question asked 2026-12-13 (seeds 45-47) rests on this: each parent's three fine-tune seeds at D_train = 10^2.5, one row per parent
SEEDS_ROWS = (("scrvbpropsrch", "from scratch"), ("ftLvbpropsrch", r"$2\to2$, A100"), ("ftLoff42vbfix", r"$2\to2$, $s_p=42$"),
              ("ftLoff43vbfix", r"$2\to2$, $s_p=43$"), ("ftLddghardvbfix", r"$2\to2$ + 30k, $y\geq0.05$"),
              ("ftLddgsoftvbfix", r"$2\to2$ + 10.5k, $y<0.05$"), ("ftLddgrand10kvbfix", r"$2\to2$ + 10.5k random"),
              ("ftLddgrandvbfix", r"$2\to2$ + 30k random"))


def seedsfig():
    """uuddg_srchsoft_d5_seeds: per-seed test med|ln(|V_pred|/|V_true|)| of each parent at D_train = 10^2.5, the three seeds and their median."""
    c = json.load(open(OUT))["cells"]
    recs = []
    for a, lab in SEEDS_ROWS:
        m = c[f"{a}/d5"]["med_abs_ln"]
        assert m["n"] == 3, (a, m)   # with three seeds min, median and max are the three seed values
        recs += [{"panel": 0, "row": lab, "arm": "seed", "x": v} for v in (m["min"], m["median"], m["max"])]
        recs.append({"panel": 0, "row": lab, "arm": "med", "x": m["median"]})
    spec = {"kind": "rows", "out": os.path.join(FIG, "uuddg_srchsoft_d5_seeds"), "records": recs,
            "panels": [{"label": LAB}], "xlabel": T.YLAB, "xscale": "log", "row_in": 0.3, "row_pt": 10, "panel_loc": "upper left", "legend": "upper right", "band": 2.0, "band": 2.0,
            "arms": {"seed": {"color": "blue", "marker": "o", "open": True, "label": "one seed"},
                     "med": {"color": "vermillion", "marker": "|", "label": "median"}}}
    f = os.path.join(SPECS, "uuddg_srchsoft_d5_seeds.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


# Joaquin 2026-12-14 "can you show me the results?" (do the soft and collinear e+e- -> d d~ g rows alone carry the
# transfer): four arms, every fine-tune its own point, the median joined; the three 2->2 pretraining runs (one setup
# trained three times) pooled into one arm of 9 fine-tunes; "random" is the matched 10506-row control (step 34)
SEED_ARMS = (("scratch", ("scrvbpropsrch",), "from scratch", {"color": "orange", "marker": "s"}),
             ("l22", ("ftLvbpropsrch", "ftLoff42vbfix", "ftLoff43vbfix"), r"pretrained on $2\to2$", {"color": "blue", "marker": "o"}),
             ("soft", ("ftLddgsoftvbfix",), r"$2\to2$ + $e^+e^-\to d\bar dg$, $y<0.05$", {"color": "#882255", "marker": "*"}),
             ("rand", ("ftLddgrand10kvbfix",), r"$2\to2$ + $e^+e^-\to d\bar dg$, random", {"color": "green", "marker": "D"}))


def seed_errors(z, a, k):
    """{seed: test med|ln(|V_pred|/|V_true|)|} of one cell, checked against the collected cell's min/median/max."""
    e = {s: float(np.median(np.abs(np.log(np.abs(z[f"{tag(a, k, s)}/vp"]) / np.abs(z[f"{tag(a, k, s)}/vt"]))))) for s in SEEDS}
    m = json.load(open(OUT))["cells"][f"{a}/d{k}"]["med_abs_ln"]
    assert np.allclose(sorted(e.values()), [m["min"], m["median"], m["max"]], rtol=1e-6), (a, k, e, m)
    return e


def seedcurve():
    """uuddg_seed_curve: test med|ln(|V_pred|/|V_true|)| against D_train, each fine-tune a small open point, the median
    over an arm's fine-tunes a filled joined line; lower panel ln of each over the from-scratch median at that D_train."""
    z, arms, recs = load(), {}, []
    for i, (a, runs, lab, st) in enumerate(SEED_ARMS):
        dx = 10 ** (0.03 * (i - 1.5))   # arms apart in x at each D_train
        arms[a] = dict(st, label=lab, dx=dx)
        arms[a + "/1"] = dict(st, label=None, dx=dx, open=True, line="", ms=4)
    for k in KS:
        x = 10 ** (k / 2)
        e = {a: [v for r in runs for v in seed_errors(z, r, k).values()] for a, runs, _, _ in SEED_ARMS}
        m0 = float(np.median(e["scratch"]))
        for a, v in e.items():
            med = float(np.median(v))
            recs += [{"arm": a, "x": x, "y": med}, {"arm": a, "x": x, "y": float(np.log(med / m0)), "lower": True}]
            recs += [{"arm": a + "/1", "x": x, "y": u} for u in v] + [{"arm": a + "/1", "x": x, "y": float(np.log(u / m0)), "lower": True} for u in v]
    spec = {"kind": "metric", "out": os.path.join(FIG, "uuddg_seed_curve"), "records": recs, "arms": arms, "process": LAB,
            "legend": "lower left", "process_loc": "upper right", "legend_pt": "min",
            "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log",
            "ylabel": r"$\epsilon=" + T.YLAB.strip("$") + "$", "lower": {"ylabel": r"$\ln(\epsilon/\epsilon_0)$", "h": 0.6}}
    f = os.path.join(SPECS, "uuddg_seed_curve.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def regions3(cut="0.05"):
    """uuddg_seed_regions: at D_train = 10^2.5, each fine-tune's test med|ln(|V_pred|/|V_true|)| in three regions, as
    sec:div's soft/collinear split: soft x_g < c (any angle); collinear x_g >= c and y < c (y = min(min_ij s_ij,
    min_a 2 p_a.p_g)/s_hat); hard x_g >= c and y >= c; c = 0.05 (the cut of par:uuddg-split). data/uuddg_regions3.json."""
    z, c, out, recs = load(), float(cut), {}, []
    R = (("soft", "soft"), ("coll", "collinear"), ("hard", "hard"))   # the cuts and counts in the caption
    for a, runs, lab, _ in SEED_ARMS:
        n = 0
        for r in runs:
            for s in SEEDS:
                t = tag(r, 5, s)
                vt, vp = z[f"{t}/vt"], z[f"{t}/vp"]
                m = PC.measures(z[f"{t}/mom"].reshape(len(vt), -1))
                y = np.minimum(m["y_min"], m["y_ig"])
                sel = {"soft": m["x_g"] < c, "coll": (m["x_g"] >= c) & (y < c), "hard": (m["x_g"] >= c) & (y >= c)}
                ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                dy = 0.25 * (n / max(1, 3 * len(runs) - 1) - 0.5) * (len(runs) > 1)   # the pooled arm's 9 points spread in y
                n += 1
                for i, (g, _) in enumerate(R):
                    v = float(np.median(ad[sel[g]]))
                    out.setdefault(a, {}).setdefault(g, []).append(v)
                    out.setdefault("n_events", {})[g] = int(sel[g].sum())
                    recs.append({"panel": i, "row": lab, "arm": "one", "x": v, "dy": dy})
        for i, (g, _) in enumerate(R):
            recs.append({"panel": i, "row": lab, "arm": "med", "x": float(np.median(out[a][g]))})
    json.dump(out, open(os.path.join(HERE, "data", "uuddg_regions3.json"), "w"), indent=1)
    print("REGIONS3", json.dumps(out))
    spec = {"kind": "rows", "out": os.path.join(FIG, "uuddg_seed_regions"), "records": recs,
            "panels": [{"label": lab} for g, lab in R], "xlabel": r"$\epsilon=" + T.YLAB.strip("$") + "$", "xscale": "linear",
            "row_in": 0.4, "row_pt": 10, "panel_loc": "upper left", "legend": "upper right", "band": 1.6,
            "arms": {"one": {"color": "blue", "marker": "o", "open": True, "label": "one run"},
                     "med": {"color": "vermillion", "marker": "|", "label": "median", "zorder": 6, "ms": 14}}}
    f = os.path.join(SPECS, "uuddg_seed_regions.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)

if __name__ == "__main__":
    {"collect": collect, "read": read, "claims": claims, "profile": profile, "curves": curves, "nll5": nll5, "nll5_s42": nll5_s42, "nll5_s42_numbers": nll5_s42_numbers, "masks": masks, "matchedfig": matchedfig, "regions": regions, "seedsfig": seedsfig, "seedcurve": seedcurve, "regions3": regions3}[sys.argv[1]](*sys.argv[2:])
