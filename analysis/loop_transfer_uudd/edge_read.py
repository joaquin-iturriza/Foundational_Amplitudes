"""Plan loop_transfer_uudd step 35 (D844): the read of ft_edge's six-arm decomposition of the fine-tune path on one-loop
u u~ -> d d~ g (parent ltu_pre_vb_L22), D_train 10^2 and 10^3, seeds 42-44 (submit_edge.py, data/edge_runs.json).

Per run (the last submission of each cell in edge_runs.json): test median |ln(|V_pred|/|V_true|)| on the 5000 test
events of sigma_stage/preds_test.npz (V/B times the exact Born, transfer_read's REMOTE matching), on all events and in
uuddg_read.regions3's soft / collinear / hard regions (cut 0.05); its trajectory.json (trajectory.py, in the job).
A cell is the 3-seed median with min and max. Pairs A/B (the design's outcome): 'above' if A/B > s, 'below' if
A/B < 1/s, else 'within'; s = max(A's and B's 3-seed max/min, 1.12). W = F@S/N@S, P = N@S/S (SP/S, N@S/SP),
H = F/F@S, S@F/S, F/S; the (W, P) combination gives the design's branch (1)-(7).

    python3 analysis/loop_transfer_uudd/edge_read.py collect [<site>]   # test preds -> data/transfer_read_edge.npz
    python3 analysis/loop_transfer_uudd/edge_read.py traj [<site>]      # trajectories -> data/edge_traj.json
    python3 analysis/loop_transfer_uudd/edge_read.py read               # -> data/edge_read.json
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis")); sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "data")
RUNS = os.path.join(DATA, "edge_runs.json")
NPZ = os.path.join(DATA, "transfer_read_edge.npz")   # under the transfer_read*.npz ignore (21 MB, kept local)
TRAJ = os.path.join(DATA, "edge_traj.json")
OUT = os.path.join(DATA, "edge_read.json")
PROBE = "uubar_ddbarg_qcdborn_nlo"
ARMS = ("S", "SP", "SatF", "NatS", "FatS", "F")   # by how many of the fine-tune's parts an arm takes (cold read 2)
FLOOR = 1.12   # source: the design (the parent-retraining spread of step 31, par:uuddg-pool)
CUT = 0.05     # source: the design (uuddg_read.regions3's cut)


def live():
    """The last submission of each (D, arm, seed): a resubmission replaces the run it repeats."""
    last = {}
    for r in json.load(open(RUNS)):
        if r.get("rid"):
            # step 37's drift replay of F on CC (idx+200) stands beside its Jean Zay twin, never in its place
            arm = "F_CC" if r["arm"] == "F" and 200 <= r["idx"] < 300 else r["arm"]   # idx 300+: the CC set of the failed drift gate, F itself
            last[(r["k"], arm, r["seed"])] = dict(r, arm=arm)
    return last


def _saved_job_after(job, rids, db=None):
    """LTR_OUT's guard (repo-reviewer at 6f896f29c, item 2): the saved reading job (registry id `job`) was submitted
    after every read run had ended COMPLETED, so its output cannot hold a run read while unfinished or a run's earlier
    attempt. The registry is site's own (runs.db, read-only)."""
    import sqlite3
    db = db or os.path.join(os.environ.get("CCORCH_HOME") or os.path.expanduser("~/.local/share/ccorch"), "runs.db")
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = lambda i: c.execute("SELECT state, submitted, finished FROM runs WHERE id=?", (i,)).fetchone()
    j = row(job)
    assert j, f"LTR_JOB {job} not in the registry"
    for r in rids:
        s = row(r)
        assert s and s[0] == "COMPLETED" and s[2] and s[2] <= j[1], \
            f"LTR_OUT: run {r} ({s}) had not ended COMPLETED before the reading job {job} was submitted ({j[1]})"


def _site_python(script, args, marker, site, rids=(), **kw):
    """common.readers.site_python, or with LTR_OUT=<a finished CC job's ccj_results .out> and LTR_JOB=<that job's
    registry id> that job's marker line, once _saved_job_after holds for the read runs `rids`: the site_python cache
    is keyed by the checkout's commit, so a sync between submission and read (other studies' commits) loses a
    finished result; the .out is the same job's own output."""
    f = os.environ.get("LTR_OUT")
    if f:
        _saved_job_after(os.environ["LTR_JOB"], rids)
        line = next(l for l in open(f) if l.startswith(marker + " "))
        return json.loads(line.split(" ", 1)[1])
    from common.readers import site_python
    return site_python(script, args, marker, site=site, **kw)


def key(r):
    return f"d{r['k']}_{r['arm']}_s{r['seed']}"


def collect(site="jeanzay"):
    from common.readers import site_python
    import transfer_read as T
    old = 'os.path.join(os.environ["SCRATCH"], "zz_delta", t, "preds_test.npz")'
    assert old in T.REMOTE
    remote = T.REMOTE.replace(old, 'os.path.join(t, "sigma_stage", "preds_test.npz")')   # t: the run dir
    have = dict(np.load(NPZ)) if os.path.exists(NPZ) else {}
    runs = [r for r in live().values() if r["site"] == site
            and str(have.get(f"{key(r)}/rid", "")) != r["rid"]]   # only runs not yet held: a run read while unfinished is read again
    n = max(1, len(runs)) if site == "ccin2p3" else 6   # CC: one CPU job for all (call again to read); else a login read under a minute per call (D544)
    for i in range(0, len(runs), n):
        part = runs[i:i + n]
        got = _site_python(remote, [f"{r['run_dir']}@{PROBE}" for r in part], "LTREAD", site, rids=[r["rid"] for r in part], timeout=600, job=None, job_timeout=3600)   # None: a CPU job on CC (its login nodes take no scripts), a login read elsewhere
        for r in part:
            rec = got.get(r["run_dir"])
            if not rec or rec.get("pool") is None:
                print(key(r), r["run_dir"], "no preds_test.npz or no pool match"); continue
            z = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
            for k in ("vt", "vp", "mom"):
                have[f"{key(r)}/{k}"] = z[k]
            have[f"{key(r)}/rid"] = np.array(r["rid"])
            print(key(r), r["rid"], "collected", rec["raw"])
    np.savez_compressed(NPZ, **have)


TRAJ_REMOTE = r'''
import json, os, sys
out = {}
for rd in sys.argv[1:]:
    f = os.path.join(rd, "trajectory.json")
    if not os.path.exists(f):
        out[rd] = {"missing": True}; continue
    t = json.load(open(f))
    out[rd] = {"steps": [{k: s.get(k) for k in ("step", "val", "train", "refit_val", "cka", "dist_rel", "nonfinite", "error")}
                         for s in t["steps"]], "interp": t.get("interp"), "cka_reference": t.get("cka_reference"),
               "config_diff": t.get("config_diff")}
print("EDGETRAJ " + json.dumps(out))
'''


def traj(site="jeanzay"):
    from common.readers import site_python
    have = json.load(open(TRAJ)) if os.path.exists(TRAJ) else {}
    runs = [r for r in live().values() if r["site"] == site]
    n = max(1, len(runs)) if site == "ccin2p3" else 9   # CC: one CPU job (call again to read)
    for i in range(0, len(runs), n):
        part = runs[i:i + n]
        got = _site_python(TRAJ_REMOTE, [r["run_dir"] for r in part], "EDGETRAJ", site, rids=[r["rid"] for r in part], timeout=600, job=None, job_timeout=3600)
        for r in part:
            have[key(r)] = dict(got[r["run_dir"]], rid=r["rid"])
            print(key(r), "missing" if got[r["run_dir"]].get("missing") else "trajectory read")
    json.dump(have, open(TRAJ, "w"))


def regions(vt, mom):
    import pool_coverage as PC
    m = PC.measures(mom.reshape(len(vt), -1))
    y = np.minimum(m["y_min"], m["y_ig"])
    return {"soft": m["x_g"] < CUT, "coll": (m["x_g"] >= CUT) & (y < CUT), "hard": (m["x_g"] >= CUT) & (y >= CUT)}


def run_measures(vt, vp, mom):
    ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
    sel = regions(vt, mom)
    return {"all": float(np.median(ad)), **{g: float(np.median(ad[s])) for g, s in sel.items()},
            "mse": float(np.mean(np.log(np.abs(vp) / np.abs(vt)) ** 2))}   # MSE(ln|V|), the second headline measure


def verdict(a, b):
    """The design's pair rule on two cells' seed values."""
    a, b = np.asarray(a), np.asarray(b)
    s = max(a.max() / a.min(), b.max() / b.min(), FLOOR)
    q = float(np.median(a) / np.median(b))
    return {"ratio": q, "band": float(s), "verdict": "above" if q > s else "below" if q < 1 / s else "within"}


PAIRS = {"W": ("FatS", "NatS"), "P": ("NatS", "S"), "SP/S": ("SP", "S"), "NatS/SP": ("NatS", "SP"),
         "H": ("F", "FatS"), "SatF/S": ("SatF", "S"), "F/S": ("F", "S")}


def branch(w, p):
    if w == "above":
        return 7
    return {("below", "above"): 1, ("below", "within"): 2, ("below", "below"): 3,
            ("within", "within"): 4, ("within", "above"): 5, ("within", "below"): 6}[(w, p)]


def read():
    z = np.load(NPZ)
    runs = {key(r): r for r in live().values()}
    per, missing = {}, []
    for k, r in sorted(runs.items()):
        if f"{k}/vt" not in z.files:
            missing.append(k); continue
        per[k] = run_measures(z[f"{k}/vt"], z[f"{k}/vp"], z[f"{k}/mom"])
    out = {"runs": per, "missing": missing, "cells": {}, "pairs": {}, "branch": {}}
    for D in (4, 6):
        for a in ARMS:
            v = {g: [per[f"d{D}_{a}_s{s}"][g] for s in (42, 43, 44) if f"d{D}_{a}_s{s}" in per]
                 for g in ("all", "soft", "coll", "hard", "mse")}
            out["cells"][f"d{D}_{a}"] = {g: {"median": float(np.median(x)), "min": min(x), "max": max(x), "n": len(x)}
                                         for g, x in v.items() if x}
        for g in ("all", "soft", "coll", "hard", "mse"):
            seeds = lambda a: [per[f"d{D}_{a}_s{s}"][g] for s in (42, 43, 44) if f"d{D}_{a}_s{s}" in per]
            pr = {n: verdict(seeds(A), seeds(B)) for n, (A, B) in PAIRS.items() if len(seeds(A)) == 3 and len(seeds(B)) == 3}
            out["pairs"][f"d{D}_{g}"] = pr
            if "W" in pr and "P" in pr:
                out["branch"][f"d{D}_{g}"] = branch(pr["W"]["verdict"], pr["P"]["verdict"])
    # the design's control: S and F of this batch against the earlier seed 42-44 cells of the same searches' picks
    U = json.load(open(os.path.join(DATA, "uuddg_read.json")))["cells"]
    out["control"] = {}
    for D in (4, 6):
        for a, old in (("S", "scrvbpropsrch"), ("F", "ftLvbpropsrch")):
            m, new = U[f"{old}/d{D}"]["med_abs_ln"], [per[f"d{D}_{a}_s{s}"]["all"] for s in SEEDS if f"d{D}_{a}_s{s}" in per]
            if len(new) == 3:
                out["control"][f"d{D}_{a}"] = verdict(new, [m["min"], m["median"], m["max"]])
    json.dump(out, open(OUT, "w"), indent=1)
    print("missing:", missing)
    print("control (this batch over the earlier cells):", {k: (round(v["ratio"], 3), round(v["band"], 3), v["verdict"]) for k, v in out["control"].items()})
    for D in (4, 6):
        print(f"D_train 10^{D / 2:g}:", {a: round(out["cells"][f"d{D}_{a}"]["all"]["median"], 4) for a in ARMS
                                         if f"d{D}_{a}" in out["cells"] and "all" in out["cells"][f"d{D}_{a}"]})
        for g in ("all", "soft", "coll", "hard", "mse"):
            print(f"  {g}: branch {out['branch'].get(f'd{D}_{g}')}",
                  {n: (round(p["ratio"], 3), round(p["band"], 3), p["verdict"]) for n, p in out["pairs"][f"d{D}_{g}"].items()})


def trajsum():
    """The design's branch-(4) read of the trajectories (data/edge_traj.json -> data/edge_trajsum.json), per D_train:
    step-0 ridge-refit val median (per seed) of F (parent trunk), N@S (fresh trunk, parent's inputs) and S (fresh trunk);
    the first checkpoint >= 1 where F's 3-seed val median is <= S's; F's CKA per block against the parent and
    ||w-w0||/||w0|| per block there (per seed), and N@S's CKA against the parent at step 0."""
    T = json.load(open(TRAJ))
    out = {}
    for D in (4, 6):
        st = lambda a, s: {x["step"]: x for x in T[f"d{D}_{a}_s{s}"]["steps"]}
        med = lambda a: {k: float(np.median([st(a, s)[k]["val"]["med_r"] for s in SEEDS]))
                         for k in st(a, 42) if k >= 1 and all((st(a, s).get(k) or {}).get("val") for s in SEEDS)}
        mf, ms = med("F"), med("S")
        meet = next((k for k in sorted(mf) if k in ms and mf[k] <= ms[k]), None)
        o = {"refit0": {a: [st(a, s)[0]["refit_val"]["med_r"] for s in SEEDS] for a in ("F", "NatS", "S")},
             "F_zero_shot": [st("F", s)[0]["val"]["med_r"] for s in SEEDS], "meet_step": meet,
             "NatS_cka0": [st("NatS", s)[0]["cka"] for s in SEEDS],
             # the design's reference for refit0: S's own final refit and val (last checkpoint, per seed)
             "S_refit_final": [st("S", s)[max(st("S", s))]["refit_val"]["med_r"] for s in SEEDS],
             "S_val_final": [st("S", s)[max(st("S", s))]["val"]["med_r"] for s in SEEDS],
             # the selected network (lowest val_loss_no_reg): trajectory.py's interpolation end, alpha = 1 (cold read A 2026-12-21)
             "S_val_best": [next(x["val_med_r"] for x in T[f"d{D}_S_s{s}"]["interp"] if x["alpha"] == 1.0) for s in SEEDS],
             "S_val_step1": ms.get(1),
             "val0": {a: float(np.median([st(a, s)[0]["val"]["med_r"] for s in SEEDS])) for a in ("F", "S")}}
        if meet is not None:
            o.update(F_val_meet=mf[meet], S_val_meet=ms[meet], F_cka_meet=[st("F", s)[meet]["cka"] for s in SEEDS],
                     F_dist_meet=[st("F", s)[meet]["dist_rel"] for s in SEEDS])
        out[f"d{D}"] = o
        print(f"D_train 10^{D / 2:g}: refit0", {a: [round(x, 3) for x in v] for a, v in o["refit0"].items()},
              "F zero-shot", [round(x, 3) for x in o["F_zero_shot"]], "meet", meet,
              {k: round(o[k], 3) for k in ("F_val_meet", "S_val_meet", "S_val_step1") if o.get(k) is not None},
              "S final refit", [round(x, 3) for x in o["S_refit_final"]])
    json.dump(out, open(os.path.join(DATA, "edge_trajsum.json"), "w"), indent=1)


def claims():
    """One JSON line for docs/results.tex's % claim: lines (keys d4.<name>, d6.<name>; 3 significant figures), from
    data/edge_read.json and data/edge_trajsum.json"""
    R, Q = json.load(open(OUT)), json.load(open(os.path.join(DATA, "edge_trajsum.json")))
    f = lambda x: float(f"{x:.3g}")
    out = {}
    for D in (4, 6):
        o = out[f"d{D}"] = {a: f(R["cells"][f"d{D}_{a}"]["all"]["median"]) for a in ARMS}
        for n in ("W", "P", "H", "F/S", "SP/S", "NatS/SP", "SatF/S"):   # SP/S, NatS/SP: the mu,sigma alone and the inputs on top of it
            pr = R["pairs"][f"d{D}_all"][n]
            o[n], o[n + "_band"] = f(pr["ratio"]), f(pr["band"])
        o["branch_all"] = R["branch"][f"d{D}_all"]
        for a in ARMS:   # each cell's seed range (edge_parts' bars)
            o[a + "_min"], o[a + "_max"] = f(R["cells"][f"d{D}_{a}"]["all"]["min"]), f(R["cells"][f"d{D}_{a}"]["all"]["max"])
        for n in ("W", "P", "H", "F/S"):
            pr = R["pairs"][f"d{D}_mse"][n]
            o[n + "_mse"], o[n + "_mse_band"] = f(pr["ratio"]), f(pr["band"])
        for a in ("S", "F"):
            o[a + "_mse"] = f(R["cells"][f"d{D}_{a}"]["mse"]["median"])
        for g in ("soft", "coll", "hard"):   # per region: every pair's ratio and band
            for n, pr in R["pairs"][f"d{D}_{g}"].items():
                o[f"{n}_{g}"], o[f"{n}_{g}_band"] = f(pr["ratio"]), f(pr["band"])
            o[f"branch_{g}"] = R["branch"][f"d{D}_{g}"]
        for a in ("S", "F"):
            c = R["control"][f"d{D}_{a}"]
            o[f"control_{a}"], o[f"control_{a}_band"] = f(c["ratio"]), f(c["band"])
        q = Q[f"d{D}"]
        for a, v in q["refit0"].items():
            o[f"refit0_{a}_min"], o[f"refit0_{a}_max"] = f(min(v)), f(max(v))
        o.update(S_val_final_min=f(min(q["S_val_final"])), S_val_final_max=f(max(q["S_val_final"])),
                 S_val_best_min=f(min(q["S_val_best"])), S_val_best_max=f(max(q["S_val_best"])))
        o.update(S_refit_final_min=f(min(q["S_refit_final"])), S_refit_final_max=f(max(q["S_refit_final"])),
                 S_val_step1=f(q["S_val_step1"]), F_val0=f(q["val0"]["F"]), S_val0=f(q["val0"]["S"]), meet_step=q["meet_step"],
                 F_val_meet=f(q["F_val_meet"]), S_val_meet=f(q["S_val_meet"]))
        # from scratch's refit at its selected checkpoint (job_refit.sh FA-ccin2p3-bb945f8e, pt_refit; notes-editor FIX
        # at 7edddb07b item 2: the test reads that checkpoint, so the step-0 refits are set against it)
        rb = [json.load(open(PT_REFIT))[f"d{D}_S_s{s}"]["best"]["refit"] for s in SEEDS]
        o.update(S_refit_best_min=f(min(rb)), S_refit_best_max=f(max(rb)))
    z = np.load(NPZ)
    for D in (4, 6):   # the test set's region shares (one test set: asserted the same in every run) and the |Delta| floor
        ks = [f"d{D}_{a}_s{s}" for a in ARMS for s in SEEDS]
        sh = [{g: int(v.sum()) for g, v in regions(z[f"{k}/vt"], z[f"{k}/mom"]).items()} for k in ks]
        assert all(x == sh[0] for x in sh), sh
        n = sum(sh[0].values())
        out[f"d{D}"].update({f"n_test": n, **{f"n_{g}": c for g, c in sh[0].items()},
                             **{f"share_{g}_pct": f(100 * c / n) for g, c in sh[0].items()}})
        ad = np.concatenate([np.abs(np.log(np.abs(z[f"{k}/vp"]) / np.abs(z[f"{k}/vt"]))) for k in ks])
        out[f"d{D}"]["delta_below_1e-4_pct"] = f(100 * np.mean(ad < 1e-4))   # the delta figures' first bin holds these
        q95 = np.quantile(np.log(np.abs(z[f"d{D}_S_s42/vt"])), 0.95)   # the test set's top 5% of ln|V_true| (one test set)
        for a in ARMS:   # the share of predictions above it (edge_lnV figures' upper tail; 5 by construction for the truth)
            k3 = [f"d{D}_{a}_s{s}" for s in SEEDS]
            out[f"d{D}"][f"top5_{a}_pct"] = f(100 * np.mean(np.concatenate([np.log(np.abs(z[f"{k}/vp"])) for k in k3]) > q95))
        for a in ARMS:   # the true-against-predicted figures' totals: sum |V_pred| over sum |V_true|, 3 seeds pooled
            k3 = [f"d{D}_{a}_s{s}" for s in SEEDS]
            out[f"d{D}"][f"sumV_{a}"] = f(sum(np.abs(z[f"{k}/vp"]).sum() for k in k3) / sum(np.abs(z[f"{k}/vt"]).sum() for k in k3))
    print(json.dumps(out))


SEEDS = (42, 43, 44)
FIG = os.path.join(HERE, "figs_uuddg")
SPECS = os.path.join(DATA, "uuddg_specs")
LAB = r"$u\bar u\to d\bar d g$, one loop"
YLAB = r"$\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$"
NAMES = {"S": "from scratch", "F": "fine-tuned", "SP": "from scratch, parent's $\\mu,\\sigma$",
         "NatS": "from scratch, parent's inputs and $\\mu,\\sigma$",
         "FatS": "fine-tuned, scratch's lr and batch,\nno layer decay", "SatF": "from scratch, fine-tune's lr and batch"}
STY = {"S": ("blue", "o"), "F": ("vermillion", "s"), "SP": ("grey", "v"), "NatS": ("green", "^"),
       "FatS": ("purple", "D"), "SatF": ("orange", "P")}
PAN = [{"label": f"$D_{{\\rm train}}={lab}$"} for lab in ("10^2", "10^3")]
REFLAB = "from-scratch median"


def _ref(recs):
    """PAN with each panel's from-scratch 3-seed median as a dotted reference line (cold read 1, 2026-12-20)."""
    row = NAMES["S"].replace("\n", " ")
    return [dict(p, vlines=[next(d["x"] for d in recs if d["panel"] == i and d["row"] == row and d["arm"] == "med")])
            for i, p in enumerate(PAN)]


def figs():
    """edge_path_val: each arm's validation med|ln| against training step (3-seed median, trajectory.json, steps >= 1),
    one panel per D_train (edge_path_test, retired, is figs3's edge_parts)."""
    import subprocess
    T, R = json.load(open(TRAJ)), json.load(open(OUT))
    arms = {a: {"label": PLAIN[a], "color": STY[a][0], "marker": STY[a][1], "ms": 3, "zorder": 5 if a == "S" else 3} for a in PARTS}   # the reference on top; edge_parts' names and order
    recs = []
    for i, D in enumerate((4, 6)):
        for a in ARMS:
            c = {}
            for s in (42, 43, 44):
                t = T.get(f"d{D}_{a}_s{s}")
                for x in (t or {}).get("steps", []):
                    if x.get("val") and x["step"] >= 1:
                        c.setdefault(x["step"], []).append(x["val"]["med_r"])
            recs += [{"panel": i, "arm": a, "x": k, "y": float(np.median(v)),   # bar: the 3 seeds' [min, max]
                      "yerr": [float(np.median(v) - min(v)), float(max(v) - np.median(v))]} for k, v in sorted(c.items()) if len(v) == 3]
    s1 = {"kind": "panels", "out": os.path.join(FIG, "edge_path_val"), "records": recs, "arms": arms, "panels": PAN,
          "sharey": True, "xscale": "log", "yscale": "log", "xlabel": "training step",
          "ylabel": YLAB.replace("|)|$", r"|)|_{\rm val}$"), "process": LAB, "legend": "lower left", "legend_panel": 0,
          "panel_loc": "upper left", "ylim": [0.02, 3]}
    os.makedirs(SPECS, exist_ok=True)
    for s in (s1,):
        f = os.path.join(SPECS, os.path.basename(s["out"]) + ".json")
        json.dump(s, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def figs2():
    """The rest of the result's figure set (CLAUDE.md, Results and reporting), from data/transfer_read_edge.npz and
    data/edge_read.json (edge_mse and edge_regions_d<D> are figs3's): per D_train, edge_delta_d<D> (histogram of
    |Delta| = |ln(|V_pred|/|V_true|)|, the three seeds' test events pooled per arm) and edge_truepred_d<D> (sum |V| per
    bin of E_g/sqrt(s), true against predicted, the three seeds pooled; ratio panel)."""
    import subprocess
    import pool_coverage as PC
    from uuddg_read import REG
    R, z = json.load(open(OUT)), np.load(NPZ)
    specs = []
    line = {"S": "-", "SP": "--", "SatF": "-.", "NatS": ":", "FatS": "-", "F": "-"}   # overlapping stairs told apart (cold read 2)
    arms = {a: {"label": PLAIN[a], "color": STY[a][0], "marker": STY[a][1], "line": line[a],
                **({"lw": 2.2} if a in ("S", "F") else {})} for a in PARTS}   # edge_parts' names and order
    live_ = {key(r): r for r in live().values()}
    for D in (4, 6):
        ks = {a: [f"d{D}_{a}_s{s}" for s in SEEDS] for a in PARTS}
        assert all(f"{k}/vt" in z.files for v in ks.values() for k in v)
        dl = {a: np.abs(np.concatenate([np.log(np.abs(z[f"{k}/vp"]) / np.abs(z[f"{k}/vt"])) for k in v])) for a, v in ks.items()}
        allv = np.concatenate(list(dl.values()))
        nb = int(np.ceil(2 * len(next(iter(dl.values()))) ** (1 / 3)))   # Rice rule, as uuddg_read's delta plots
        e = np.logspace(-4, 1, nb + 1)   # one range for both D_train; the events under 1e-4 counted in the first bin
        e[[0, -1]] *= [0.999, 1.001]
        specs.append({"kind": "delta", "abs": True, "out": os.path.join(FIG, f"edge_delta_d{D}"), "arms": arms,
                      "process": LAB.split(",")[0] + f", $D_{{\\rm train}}=10^{D // 2}$",
                      "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)", "legend_cell": True,
                      "records": [{"arm": a, "edges": e.tolist(), "counts": np.histogram(np.maximum(x, e[0]), e)[0].tolist()}
                                  for a, x in dl.items()]})
        xg = {a: np.concatenate([PC.measures(z[f"{k}/mom"].reshape(len(z[f"{k}/vt"]), -1))["x_g"] for k in v]) for a, v in ks.items()}
        e = np.quantile(xg["S"], np.linspace(0, 1, 31))
        e[[0, -1]] *= [0.999, 1.001]
        specs.append({"kind": "truepred", "out": os.path.join(FIG, f"edge_truepred_d{D}"), "arms": arms,
                      "process": LAB + f", $D_{{\\rm train}}=10^{D // 2}$", "xlabel": REG["x_g"], "ylabel": r"$\sum|V|$ per bin",
                      "ratio_label": "pred/true", "legend_cell": True, "ratio_lim": {4: [0.1, 1.1], 6: [0.8, 1.1]}[D], "ratio_ticks": {4: [0.2, 0.6, 1], 6: [0.8, 0.9, 1]}[D],   # every bin inside (asserted after)
                      "records": [{"arm": a, "edges": e.tolist(),
                                   "pred": np.histogram(xg[a], e, weights=np.concatenate([np.abs(z[f"{k}/vp"]) for k in v]))[0].tolist(),
                                   "truth": np.histogram(xg[a], e, weights=np.concatenate([np.abs(z[f"{k}/vt"]) for k in v]))[0].tolist()}
                                  for a, v in ks.items()]})
    for D in (4, 6):   # the distribution of ln|V| itself, true against predicted (words-check 2026-12-20)
        ks = {a: [f"d{D}_{a}_s{s}" for s in SEEDS] for a in PARTS}
        lt = {a: np.concatenate([np.log(np.abs(z[f"{k}/vt"])) for k in v]) for a, v in ks.items()}
        lp = {a: np.concatenate([np.log(np.abs(z[f"{k}/vp"])) for k in v]) for a, v in ks.items()}
        tv = np.concatenate(list(lt.values()))
        e = np.linspace(tv.min(), tv.max(), 31)   # the truth's range; asserted to hold every prediction
        e[[0, -1]] += [-1e-9, 1e-9]
        assert all(((x >= e[0]) & (x <= e[-1])).all() for x in lp.values())
        specs.append({"kind": "truepred", "out": os.path.join(FIG, f"edge_lnV_d{D}"), "arms": arms,
                      "process": LAB + f", $D_{{\\rm train}}=10^{D // 2}$", "xlabel": r"$\ln|V|$", "ylabel": "events per bin",
                      "legend_cell": True, "ratio_lim": [0, 1.8], "ratio_ticks": [0, 0.5, 1, 1.5],   # linear: an empty predicted bin at 0
                      "records": [{"arm": a, "edges": e.tolist(), "pred": np.histogram(lp[a], e)[0].tolist(),
                                   "truth": np.histogram(lt[a], e)[0].tolist()} for a in PARTS]})
    for sp in specs:   # ratio_lim clips nothing: every bin's pred/true inside it
        if sp.get("ratio_lim"):
            lo, hi = sp["ratio_lim"]
            r = [p / t for d in sp["records"] for p, t in zip(d["pred"], d["truth"]) if t > 0]   # no true event: no ratio
            assert lo <= min(r) and max(r) < hi, (sp["out"], min(r), max(r))
    os.makedirs(SPECS, exist_ok=True)
    for s in specs:
        f = os.path.join(SPECS, os.path.basename(s["out"]) + ".json")
        json.dump(s, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


PT_RUNS = os.path.join(DATA, "pt_runs.json")
B2_OUT = os.path.join(DATA, "edge_b2_read.json")
PTARM = {"PT": "PT", "noLD": "noLD", "CC": "Fb2CC", "Scc": "Sb2"}   # submit_pt.py's arms; CC: the B2 F control replayed on CC; Scc: the B2 S control replayed on CC (d5, d7, d8)
DRIFT = 1.12   # source: step37_design.txt rev 3.3, |ln(med_CC/med_JZ)| < ln 1.12 per same-seed pair


def collect_b2(site="ccin2p3"):
    """collect_b2: step 37's scripts/job_rerun_trial.sh runs (data/pt_runs.json, the last submission per cell), test
    preds from $SCRATCH/zz_delta/<sweep>__<run dir> (transfer_read's REMOTE as the B2 controls were read) -> NPZ as
    d<k>_<PT|noLD|Fb2CC|Sb2>_s<seed>. CC: one CPU job (call again to read)."""
    from common.readers import site_python
    import transfer_read as T
    last = {}
    for r in json.load(open(PT_RUNS)):
        if r.get("rid") and r["site"] == site:
            last[(r["k"], r["arm"], r["seed"])] = dict(r, arm=PTARM[r["arm"]])
    tag = lambda r: r["run_dir"].split("/")[1] + "__" + os.path.basename(r["run_dir"])
    got = _site_python(T.REMOTE, [f"{tag(r)}@{PROBE}" for r in last.values()], "LTREAD", site, rids=[r["rid"] for r in last.values()], timeout=600,
                      job=None, job_timeout=3600)
    have = dict(np.load(NPZ))
    for r in last.values():
        rec = got.get(tag(r))
        if not rec or rec.get("pool") is None:
            print(key(r), tag(r), "no preds_test.npz or no pool match"); continue
        zz = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
        for k in ("vt", "vp", "mom"):
            have[f"{key(r)}/{k}"] = zz[k]
        have[f"{key(r)}/rid"] = np.array(r["rid"])
        print(key(r), r["rid"], "collected", rec["raw"])
    np.savez_compressed(NPZ, **have)


def b2_controls():
    """{d<k>_Sb2 | d<k>_Fb2: {seed: {all, mse}}}: the B2 controls of step 37 (from scratch and the L22 fine-tune, the
    ftLvbpropsrch / scrvbpropsrch searches' kept trials rerun at B2, Jean Zay, data/transfer_read_batch.json); arm F,
    or K where the search kept B2 itself (from scratch at d5)."""
    J = json.load(open(os.path.join(DATA, "transfer_read_batch.json")))
    out = {}
    for a, fam in (("Sb2", "scrvbpropsrch"), ("Fb2", "ftLvbpropsrch")):
        for k in range(4, 9):
            sw = f"ltumk_shstd_{fam}{'16k' if k >= 7 else ''}_{PROBE}_d{k}"
            rs = [x for x in J if x["sweep"] == sw and not x["p43"]]
            arm = "F" if any(x["arm"] == "F" for x in rs) else "K"
            out[f"d{k}_{a}"] = {x["seed"]: {"all": x["med_abs_ln"], "mse": x["mse_ln"]} for x in rs if x["arm"] == arm}
            assert sorted(out[f"d{k}_{a}"]) == list(SEEDS), (sw, arm)
    return out


def read_b2():
    """read_b2: step 37's read (step37_design.txt rev 3.3) -> data/edge_b2_read.json. The drift gate failed (CC over its
    Jean Zay twin 0.866 and 0.865, same seed and rows), so every ratio is read on CC (design (4)): Sb2 = from scratch at
    B2 (submit_edge.py arm Sb2 at d4/d6, submit_pt.py --arm Scc at d5/d7/d8), Fb2 = the L22 fine-tune at B2 (submit_pt.py
    --arm CC, d4-d8). A size with no 3-seed CC twin of from scratch would read PT/Sb2JZ, cross-site, flagged. Drift: each CC twin over its Jean Zay control,
    per seed. Pairs, edge_read's band rule, on med|ln| ('all') and MSE(ln|V|) ('mse'): PT/Sb2, PT/Fb2 (d4-d8), PT/SPT,
    SPT/Sb2 (P_T's mu,sigma alone), noLD/Fb2 (layer decay at F's lr and batch), Sinp/Sb2 (the parent's inputs alone)."""
    import re
    z = np.load(NPZ)
    per = {c.replace("b2", "b2JZ"): {s: dict(v) for s, v in d.items()} for c, d in b2_controls().items()}
    for f in z.files:
        m = re.match(r"^d(\d)_(PT|noLD|Fb2CC|Sinp|SPT|Sb2)_s(4\d)/vt$", f)
        if m:
            k = f[:-3]
            per.setdefault(f"d{m[1]}_{'Fb2' if m[2] == 'Fb2CC' else m[2]}", {})[int(m[3])] = run_measures(z[f"{k}/vt"], z[f"{k}/vp"], z[f"{k}/mom"])
    out = {"drift": {}, "cells": {}, "pairs": {}}
    for k in range(4, 9):
        for a in ("Fb2", "Sb2"):
            cc, jz = per.get(f"d{k}_{a}", {}), per[f"d{k}_{a}JZ"]
            if cc:
                out["drift"][f"d{k}_{a}"] = {s: cc[s]["all"] / jz[s]["all"] for s in sorted(cc)}
    for c, d in per.items():
        out["cells"][c] = {g: {"median": float(np.median([v[g] for v in d.values()])), "n": len(d),
                               "seeds": {s: v[g] for s, v in d.items()}} for g in next(iter(d.values()))}
    # Sb2JZ (cross-site) only where no CC twin
    pairs = [(f"d{k}", "PT", "Sb2" if len(per.get(f"d{k}_Sb2", {})) == 3 else "Sb2JZ") for k in range(4, 9)] + [(f"d{k}", "PT", "Fb2") for k in range(4, 9)]
    pairs += [(f"d{k}", a, b) for k in (4, 6) for a, b in (("PT", "SPT"), ("SPT", "Sb2"), ("noLD", "Fb2"), ("noLD", "Sb2"), ("Sinp", "Sb2"), ("Fb2", "Sb2"))]
    for D, a, b in pairs:
        A, B = per.get(f"{D}_{a}", {}), per.get(f"{D}_{b}", {})
        if len(A) == 3 and len(B) == 3:
            out["pairs"][f"{D} {a}/{b}"] = {g: verdict([v[g] for v in A.values()], [v[g] for v in B.values()])
                                           for g in ("all", "mse", "soft", "coll", "hard") if g in A[42] and g in B[42]}
    json.dump(out, open(B2_OUT, "w"), indent=1)
    print("drift (CC/JZ per seed):", {k: [round(x, 3) for x in v.values()] for k, v in out["drift"].items()})
    for c in sorted(out["cells"]):
        print(f"  {c:10s} med|ln| {out['cells'][c]['all']['median']:.4g}  mse {out['cells'][c]['mse']['median']:.4g}")
    for n, p in out["pairs"].items():
        print(f"{n:18s}", {g: (round(v["ratio"], 3), round(v["band"], 3), v["verdict"]) for g, v in p.items()})
    print("missing cells:", sorted({f"{D}_{x}" for D, a, b in pairs for x in (a, b) if len(per.get(f"{D}_{x}", {})) < 3}))

def claims_b2():
    """One JSON line for docs/results.tex's % claim: lines of step 37 (data/edge_b2_read.json; 3 significant figures):
    <D>.<a>/<b> and _band, _mse, and each cell's 3-seed median, and the CC/JZ drift per seed."""
    R = json.load(open(B2_OUT))
    f = lambda x: float(f"{x:.3g}")
    out = {}
    for n, p in R["pairs"].items():
        D, ab = n.split(" ")
        o = out.setdefault(D, {})
        o[ab], o[ab + "_band"], o[ab + "_mse"], o[ab + "_mse_band"] = f(p["all"]["ratio"]), f(p["all"]["band"]), f(p["mse"]["ratio"]), f(p["mse"]["band"])
    for c, v in R["cells"].items():
        D, a = c.split("_", 1)
        out.setdefault(D, {})[a] = f(v["all"]["median"])
    for c, v in R["drift"].items():
        D, a = c.split("_", 1)
        out[D].update({f"drift_{a}_min": f(min(v.values())), f"drift_{a}_max": f(max(v.values()))})
    P = json.load(open(PT_REFIT))   # P_T's step-0 refit (pt_refit) and its own head's step-0 val, per seed
    for D in ("d4", "d6"):
        for k, (a, st, m) in {"refit0_PT": ("PT", "step0", "refit"), "val0_PT": ("PT", "step0", "val"),
                              "refit0_Fb2": ("Fb2CC", "step0", "refit"), "val0_Fb2": ("Fb2CC", "step0", "val"),
                              "refit0_Sb2": ("Sb2", "step0", "refit"), "refitbest_Sb2": ("Sb2", "best", "refit")}.items():
            v = [P[f"{D}_{a}_s{s}"][st][m] for s in SEEDS]
            out[D].update({f"{k}_min": f(min(v)), f"{k}_max": f(max(v))})
    print(json.dumps(out))


PARTS = ("S", "SP", "NatS", "FatS", "F", "SatF")   # cold read 1: a cumulative ladder from scratch to the full fine-tune, then the side arm
PLAIN = {"S": "1. from scratch",   # at most 2 lines of 40 characters (plot.py's legend check)
         "SP": "2. = 1, target scaled by the pretrained\nmodel's mean and width",
         "NatS": "3. = 2 + the pretrained model's input\npreprocessing",
         "FatS": "4. = 3 + the pretrained model's weights",
         "F": "5. = 4 + the fine-tune's learning rate,\nbatch, layer decay (= the fine-tune)",
         "SatF": "6. = 1 + the fine-tune's learning rate\nand batch only"}


def _ladder(out, cells, ylabel, ylim=None, ncols=3, process=LAB):
    """One figure in edge_parts' layout: per panel (D_train, measure g, title) each arm's 3-seed median of g (the
    statistic of every ratio in the text) with a min-max bar, from scratch first and its 3-seed range shaded across."""
    import subprocess
    R = json.load(open(OUT))
    arms = {a: {"label": PLAIN[a], "color": STY[a][0], "marker": STY[a][1], "ms": 5, "line": None} for a in PARTS}
    arms["band"] = {"label": "from scratch, 3-seed range", "color": "blue", "band": True}
    arms["how"] = {"label": "marker: median of 3 seeds;\nbar: their lowest to highest", "color": "grey", "marker": "|", "ms": 10, "line": None, "key": True}
    if process != LAB:   # a process line too long for the first panel beside its label: it heads the legend instead
        arms = {"proc": {"label": process, "color": "white", "marker": "None", "line": None, "key": True}, **arms}
    recs = []
    for i, (D, g, _) in enumerate(cells):
        for j, a in enumerate(PARTS):
            v = [R["runs"][f"d{D}_{a}_s{s}"][g] for s in SEEDS]
            m = float(np.median(v))
            recs.append({"panel": i, "arm": a, "x": j + 1, "y": m, "yerr": [m - min(v), max(v) - m]})
            if a == "S":
                recs += [{"panel": i, "arm": "band", "x": x, "lo": min(v), "hi": max(v)} for x in (0.5, len(PARTS) + 0.5)]
    sp = {"kind": "panels", "out": os.path.join(FIG, out), "records": recs, "arms": arms,
          "panels": [{"label": lab, "xticks": list(range(1, len(PARTS) + 1)),
                      "xticklabels": [str(j) for j in range(1, len(PARTS) + 1)], "xlabel": "arm (legend)",
                      # headroom above the data for the panel and process labels (they sat on the soft panel's points)
                      "ylim": [0.85 * min(r["y"] - r["yerr"][0] for r in recs if r["panel"] == i and "y" in r),
                               2.2 * max(r["y"] + r["yerr"][1] for r in recs if r["panel"] == i and "y" in r)]}
                     for i, (_, _, lab) in enumerate(cells)],
          "sharey": ylim is not None, "yscale": "log", "ylabel": ylabel, "process": LAB if process == LAB else None, "legend_spare": True, "spare_h_mult": 1.3,
          "ncols": ncols, "panel_loc": "upper left", **({"ylim": ylim} if ylim else {})}   # the legend in the grid's free cell
    os.makedirs(SPECS, exist_ok=True)
    f = os.path.join(SPECS, out + ".json")
    json.dump(sp, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def figs3():
    """edge_parts (Joaquin 2026-12-21 on edge_path_test: "6. Okay? I have no idea what this is exactly"), and in its
    layout edge_mse (MSE(ln|V|)) and edge_regions_d<D> (soft / collinear / hard, one panel each; notes-editor
    proposal 6, the coordinator's figure rule 2026-12-21)."""
    DL = {4: "10^2", 6: "10^3"}
    _ladder("edge_parts", [(D, "all", f"$D_{{\\rm train}}={DL[D]}$") for D in (4, 6)], YLAB + r" (test)")
    _ladder("edge_mse", [(D, "mse", f"$D_{{\\rm train}}={DL[D]}$") for D in (4, 6)], r"$\mathrm{MSE}(\ln|V|)$ (test)")
    reg = {"hard": "hard", "coll": "collinear", "soft": "soft gluon"}   # by their share of the test events, most first
    for D in (4, 6):
        _ladder(f"edge_regions_d{D}", [(D, g, reg[g]) for g in reg], YLAB + r" (test)", ncols=2,
                process=LAB + f", $D_{{\\rm train}}={DL[D]}$")


PT_REFIT = os.path.join(DATA, "pt_refit.json")


def pt_refit(rid="FA-ccin2p3-deee37d3"):
    """Step-0 ridge refits read by a job_refit.sh job (step37_design.txt rev 3.3 (4); the same-rows reads of the B2
    controls, repo-reviewer item 2 at 71c011555): the job's own log (site logs), each trajectory.py --best-only read's
    TRAJ lines and its REFIT_DONE <run dir>, matched to its run in data/pt_runs.json or edge_runs.json -> merged into
    data/pt_refit.json {d<k>_<PT|Fb2CC|Sb2>_s<seed>: {step0: {val, refit}, best: {val, refit}}} (val: the model's own
    val med|ln|; refit: the ridge refit of the frozen trunk on the run's training rows, read on val)."""
    import re, subprocess
    runs = {r["run_dir"]: dict(r, arm=PTARM.get(r["arm"], r["arm"])) for r in json.load(open(PT_RUNS)) + json.load(open(RUNS)) if r.get("rid")}
    log = subprocess.run(["site", "logs", rid, "-n", "100000"], capture_output=True, text=True, check=True).stdout
    done = [l.split()[1] for l in log.splitlines() if l.startswith("REFIT_DONE ")]
    _saved_job_after(rid, [runs[d]["rid"] for d in done])   # every read run had ended (repo-reviewer item 4 at 71c011555)
    out = json.load(open(PT_REFIT)) if os.path.exists(PT_REFIT) else {}
    cur = {}
    for l in log.splitlines():
        m = re.match(r"^TRAJ step (\w+) val (\S+) train \S+ refit (\S+)$", l)
        if m:
            cur[m[1] if m[1] == "best" else "step" + m[1]] = {"val": float(m[2]), "refit": float(m[3])}
        if l.startswith("REFIT_DONE "):
            assert set(cur) == {"step0", "best"}, (l, cur)
            out[key(runs[l.split()[1]])], cur = dict(cur, rid=rid), {}
    json.dump(out, open(PT_REFIT, "w"), indent=1)
    print(len(done), "reads of", rid)
    T = json.load(open(os.path.join(DATA, "edge_trajsum.json")))
    for k in (4, 6):
        pt = [out[f"d{k}_PT_s{s}"]["step0"]["refit"] for s in SEEDS]
        print(f"d{k} step-0 refit: P_T trunk {min(pt):.3g}-{max(pt):.3g}",
              {a: f"{min(v):.3g}-{max(v):.3g}" for a, v in T[f"d{k}"]["refit0"].items()})


def figs4():
    """Step 37's figures. pt_transfer: test med|ln| against D_train, from scratch, fine-tuned from the five-process
    one-loop parent, fine-tuned from it with tree u u~ -> d d~ g added, and from scratch with the latter's target
    mean and width (3-seed medians, min-max bars; all at the fixed batch B2). trunk_refit: per D_train, the step-0
    ridge refit of each frozen trunk (fresh, fresh with the parent's inputs, each parent's) against from scratch
    after training (its final refit, a band)."""
    import subprocess
    R, P, T = json.load(open(B2_OUT)), json.load(open(PT_REFIT)), json.load(open(os.path.join(DATA, "edge_trajsum.json")))
    TAG = {"Sb2": ("from scratch", "blue", "o"),
           "Fb2": ("fine-tuned from the parent on five\none-loop $2\\to2$ processes", "vermillion", "s"),
           "PT": ("fine-tuned from that parent with tree\n$u\\bar u\\to d\\bar dg$ added", "purple", "D"),
           "SPT": ("from scratch, the tree-added parent's\ntarget mean, width (at $10^2$, $10^3$ only)", "grey", "v")}   # legend order: S, the two fine-tunes, the control
    arms = {a: {"label": l, "color": c, "marker": m, "ms": 5, **({"line": None} if a == "SPT" else {})} for a, (l, c, m) in TAG.items()}
    arms["JZ"] = {"label": "from scratch, run on Jean Zay\n(all else on CC-IN2P3)", "color": "blue", "marker": "o",
                  "ms": 8, "open": True, "line": None, "zorder": 6}
    dx = {"Sb2": -0.03, "SPT": -0.07, "Fb2": 0.01, "PT": 0.03}   # SPT outside the others: at 10^2 it sat behind S and F (cold read 2026-12-22)   # dex apart, so bars do not hide each other
    recs = []
    for k in range(4, 9):
        for a in ("Sb2", "SPT", "Fb2", "PT"):
            jz = a == "Sb2" and f"d{k}_Sb2" not in R["cells"]   # a size without a CC twin of from scratch (none since [39])
            c = R["cells"].get(f"d{k}_Sb2JZ" if jz else f"d{k}_{a}")
            if not c:
                assert a == "SPT" and k not in (4, 6), (k, a)
                continue
            v = list(c["all"]["seeds"].values())
            assert len(v) == 3
            m = float(np.median(v))
            for arm in (a, "JZ") if jz else (a,):
                recs.append({"panel": 0, "arm": arm, "x": 10 ** (k / 2 + dx[a]), "y": m, "yerr": [m - min(v), max(v) - m]})
    if not any(r["arm"] == "JZ" for r in recs):   # every size has its CC twin ([39]): no cross-site marker to explain
        del arms["JZ"]
    arms["how"] = {"label": "marker: median of 3 seeds;\nbar: their lowest to highest", "color": "grey", "marker": "|", "ms": 10, "line": None, "key": True}
    specs = [{"kind": "panels", "out": os.path.join(FIG, "pt_transfer"), "records": recs, "arms": arms,
              "panels": [{"label": ""}], "xscale": "log", "yscale": "log", "xlabel": r"$D_{\rm train}$",
              "ylabel": YLAB + r" (test)", "process": LAB, "legend_spare": True, "ncols": 2, "panel_loc": "upper left"}]
    # every trunk read on the same seed-drawn training rows: the fixed-batch runs (repo-reviewer item 2 at 71c011555)
    TR = {"Sb2": ("fresh weights", "blue", "o"),
          "Fb2CC": ("the parent on five one-loop\n$2\\to2$ processes", "vermillion", "s"),
          "PT": ("that parent with tree $u\\bar u\\to d\\bar dg$ added", "purple", "D")}
    arms = {a: {"label": l, "color": c, "marker": m, "ms": 5, "line": None} for a, (l, c, m) in TR.items()}
    arms["band"] = {"label": "from scratch after training (refit\nat its selected checkpoint), 3 seeds", "color": "blue", "band": True}
    arms["how"] = {"label": "marker: median of 3 seeds;\nbar: their lowest to highest", "color": "grey", "marker": "|", "ms": 10, "line": None, "key": True}
    recs = []
    for i, k in enumerate((4, 6)):
        for j, a in enumerate(TR):
            v = [P[f"d{k}_{a}_s{s}"]["step0"]["refit"] for s in SEEDS]
            m = float(np.median(v))
            recs.append({"panel": i, "arm": a, "x": j + 1, "y": m, "yerr": [m - min(v), max(v) - m]})
        b = [P[f"d{k}_Sb2_s{s}"]["best"]["refit"] for s in SEEDS]
        recs += [{"panel": i, "arm": "band", "x": x, "lo": min(b), "hi": max(b)} for x in (0.5, len(TR) + 0.5)]
    specs.append({"kind": "panels", "out": os.path.join(FIG, "trunk_refit"), "records": recs, "arms": arms,
                  "panels": [{"label": f"$D_{{\\rm train}}={lab}$", "xticks": [1, 2, 3], "xticklabels": ["fresh", "five-\nprocess\nparent", "parent\n+ tree"]} for lab in ("10^2", "10^3")],
                  "sharey": False, "yscale": "log", "ylabel": r"ridge refit $\mathrm{med}\,|\ln(|V_{\rm fit}|/|V_{\rm true}|)|_{\rm val}$",
                  "process": LAB, "legend_spare": True, "ncols": 3, "spare_h_mult": 1.3, "panel_loc": "upper left"})
    os.makedirs(SPECS, exist_ok=True)
    for sp in specs:
        f = os.path.join(SPECS, os.path.basename(sp["out"]) + ".json")
        json.dump(sp, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def _self_check():
    import sqlite3, tempfile
    with tempfile.TemporaryDirectory() as d:   # the LTR_OUT guard on a toy registry
        c = sqlite3.connect(os.path.join(d, "runs.db"))
        c.execute("CREATE TABLE runs (id TEXT, state TEXT, submitted INTEGER, finished INTEGER)")
        c.executemany("INSERT INTO runs VALUES (?,?,?,?)", [("job", "COMPLETED", 100, 200), ("a", "COMPLETED", 0, 90),
                                                            ("late", "COMPLETED", 0, 150), ("run", "RUNNING", 0, None)])
        c.commit()
        _saved_job_after("job", ["a"], os.path.join(d, "runs.db"))
        for bad in ("late", "run"):
            try:
                _saved_job_after("job", ["a", bad], os.path.join(d, "runs.db")); raise RuntimeError(bad)
            except AssertionError:
                pass
    assert verdict([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])["verdict"] == "below"
    assert verdict([1.0, 1.3, 1.1], [1.0, 1.0, 1.0])["verdict"] == "within"   # 1.1 < band 1.3
    assert branch("below", "above") == 1 and branch("within", "within") == 4 and branch("above", "below") == 7


_self_check()

if __name__ == "__main__":
    {"collect": collect, "traj": traj, "read": read, "trajsum": trajsum, "claims": claims, "figs": figs, "figs2": figs2, "collect_b2": collect_b2, "read_b2": read_b2, "figs3": figs3, "claims_b2": claims_b2, "pt_refit": pt_refit, "figs4": figs4}[sys.argv[1]](*sys.argv[2:])
