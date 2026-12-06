"""The scratch arm of the two-loop transfer study (plan kit_twoloop_data, D811/D812): per KIT two-loop target and
D_train, the 8-trial search's best trial (lowest val_loss_no_reg) and its per-event error on bulk_test.

    python3 analysis/kit_twoloop/scratch_read.py best                       # local: sweeps_local/ho2_scr_*
    python analysis/kit_twoloop/scratch_read.py collect <zz_delta dir> ...  # on the site (site run): one SCRREAD line each

Outputs hold KIT's confidential values (D808/D809): `best` writes under backups/ (gitignored), `collect` only prints.
Per run, from tools/eval_delta.py's preds_test.npz (raw = the trained target, KIT's ratio times its Born):
med_i |ln(|pred_i|/|true_i|)| (headline, D613/D636) and the wrong-sign share, mean(sign(pred_i) != sign(true_i)).
"""
import glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "backups", "kit_2026-12-04", "scratch_read")
PERM = {"ggtt", "qqtt", "gghh"}   # targets of tools/kit_hardps.GRID_ORDERED files: only their _perm reruns count


def best():
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "sweeps_local", "ho2_scr_*"))):
        name = os.path.basename(d)
        res = [json.load(open(f)) for f in glob.glob(os.path.join(d, "results", "*.json"))]
        res = [r for r in res if r.get("val_loss") is not None]
        if not res:
            continue
        b = min(res, key=lambda r: r["val_loss"])
        proc, n, perm = re.match(r"ho2_scr_(\w+?)_n(\d+)(_perm)?$", name).groups()
        if proc in PERM and not perm:   # read in file order before ef7d72cf7: invalid, superseded by the _perm rerun
            continue
        rows.append({"search": name, "process": proc, "D": int(n), "n_trials": len(res), "best_hp": b["hp_idx"],
                     "trial": os.path.basename(b["run_dir"]), "val_loss_no_reg": b["val_loss"], "gpu": b.get("gpu")})
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "best.json"), "w"), indent=1)
    for r in rows:
        print(json.dumps(r))


def measure(pred, true):
    pred, true = np.ravel(pred), np.ravel(true)
    return {"med_abs_ln": float(np.median(np.abs(np.log(np.abs(pred) / np.abs(true))))),
            "wrong_sign": float(np.mean(np.sign(pred) != np.sign(true))), "n": int(true.size)}


def collect(dirs):
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        print("SCRREAD " + json.dumps({"dir": os.path.basename(d.rstrip("/")), **measure(p["raw_pred"], p["raw_truth"])}))


PROC = [("uugg", r"$e^+e^-\to u\bar u gg$ (LC)"), ("ggtt", r"$gg\to t\bar t$"), ("qqtt", r"$q\bar q\to t\bar t$"),
        ("gghh", r"$gg\to HH$")]


def noise_floor(n_draws=200, seed=0):
    """g g -> H H's MC noise floor of med|ln| on bulk_test (design measure): median_i |ln|1 + e_i z_i||, e_i the quoted
    relative error of KIT's ratio at bulk_test point i, z standard normal (a perfect model against noisy truth)."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    g = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")["bulk_test"]["bulk"]
    e = np.abs(g["ratio_to_born_err"][:] / g["ratio_to_born"][:])
    z = np.random.default_rng(seed).standard_normal((n_draws, e.size))
    return float(np.median(np.abs(np.log(np.abs(1 + e * z)))))


def plot():
    """med|ln| against D_train per target, from the SCRREAD lines saved under OUT (*.jsonl), seed 42 apart; g g -> H H
    with its MC noise floor (noise_floor) drawn at its D values."""
    recs = []
    for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            m = re.match(r"ho2_scr_(\w+?)_n(\d+)(_perm)?__trial_\d+(_reruns?(4[34]))?b?$", d["dir"])
            if not m:   # a fine-tune arm's line (transfer)
                continue
            proc, n, perm, _, seed = m.groups()
            if proc in PERM and not perm:   # file-order runs of a grid-ordered file (before ef7d72cf7): invalid
                continue
            # matmul precision: training.allow_tf32 off since 5465c2b5f (D829); only the kept seed-42 searches ran with TF32
            arm = "s4344" if seed else "s42f" if perm else "s42"
            recs.append({"panel": proc, "arm": arm, "x": int(n), "y": d["med_abs_ln"]})
    fl = noise_floor()
    recs += [{"panel": "gghh", "arm": "floor", "x": D, "y": fl} for D in sorted({r["x"] for r in recs if r["panel"] == "gghh"})]
    spec = {"kind": "panels", "out": os.path.join(OUT, "scratch_medln_D"), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$",
            "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
            "panels": [{"label": lab} for p, lab in PROC], "legend_panel": 3, "legend": "upper right", "panel_loc": "lower left",
            "arms": {"s42": {"label": "seed 42, reduced-precision matmul", "color": "blue", "marker": "o", "line": "", "key": True},
                     "s42f": {"label": "seed 42, full-precision matmul", "color": "green", "marker": "D", "line": ""},
                     "s4344": {"label": "seeds 43, 44, full-precision matmul", "color": "vermillion", "marker": "s", "line": "", "open": True, "key": True},
                     "floor": {"label": r"$\mathrm{med}_i|\ln|1+\epsilon_i z_i||$", "color": "grey", "marker": "", "line": ":"}}}
    for r in recs:
        r["panel"] = [p for p, _ in PROC].index(r["panel"])
    path = os.path.join(OUT, "scratch_medln_D.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


ARMS = {"scr": {"label": "from scratch", "color": "grey", "marker": "o"},
        "ftT": {"label": "fine-tuned, tree parent", "color": "blue", "marker": "s"},
        "ftTL": {"label": "fine-tuned, tree + one-loop parent", "color": "vermillion", "marker": "D"},
        "ftTLL": {"label": "fine-tuned, + other two-loop parent", "color": "green", "marker": "^"}}
DODGE = {"scr": 0.92, "ftT": 0.97, "ftTL": 1.03, "ftTLL": 1.08}   # x offsets so the bars of one D do not overlap


def cells():
    """{(process, arm, D): {seed: med|ln|}} from every SCRREAD line under OUT, and {(process, D): {seed: ...}} of arm 2
    from the seed-43 tree parent (dirs _rerunp43s<seed>). Scratch of a grid-ordered file counts only its _perm runs."""
    C, P = {}, {}
    for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            m = re.match(r"ho2_(scr|ftT|ftTL|ftTLL)_(\w+?)_n(\d+)(_perm)?__trial_\d+(?:_reruns?(4[34])b?|_rerunp43s(4[234]))?$",
                         d["dir"])
            if not m:
                continue
            arm, proc, n, perm, seed, pseed = m.groups()
            if arm == "scr" and proc in PERM and not perm:
                continue
            if pseed:
                P.setdefault((proc, int(n)), {})[int(pseed)] = d["med_abs_ln"]
            else:
                C.setdefault((proc, arm, int(n)), {})[int(seed or 42)] = d["med_abs_ln"]
    return C, P


def transfer():
    """Per target, med|ln| against D_train for each arm: the median of its seeds (42-44) with the [min, max] range as
    bar; a fine-tune arm's range is widened by the parent-seed factor of its cell (arm 2 from the seed-43 tree parent
    over arm 2 from the seed-42 one, 3-seed medians, inverted when below 1), the design's band. g g -> H H with its MC
    noise floor; prints per cell the values, the factor and, for g g -> H H, each arm's smallest D reaching the floor
    (stdout only: KIT values, D809)."""
    C, P = cells()
    fl = noise_floor()
    recs, reach = [], {}
    for (proc, arm, D), v in sorted(C.items()):
        y = np.array(list(v.values()))
        med, lo, hi = float(np.median(y)), float(y.min()), float(y.max())
        f = 1.0
        if arm != "scr" and len(P.get((proc, D), {})) == 3 and len(C.get((proc, "ftT", D), {})) == 3:
            f = float(np.median(list(P[(proc, D)].values())) / np.median(list(C[(proc, "ftT", D)].values())))
            f = max(f, 1 / f)
        lo, hi = lo / f, hi * f
        print("CELL " + json.dumps({"process": proc, "arm": arm, "D": D, "seeds": sorted(v), "median": med,
                                    "min": float(y.min()), "max": float(y.max()), "parent_seed_factor": f}))
        if proc == "gghh" and float(y.min()) <= fl and len(v) == 3:  # the plotted seeds, not the widened band
            reach[arm] = min(reach.get(arm, D), D)
        recs.append({"panel": [p for p, _ in PROC].index(proc), "arm": arm, "x": D * DODGE[arm], "y": med,
                     "yerr": [med - lo, hi - med]})
    print("FLOOR " + json.dumps({"floor": fl, "first_D_reaching": reach}))
    recs += [{"panel": 3, "arm": "floor", "x": D, "y": fl} for D in sorted({D for (p, _, D) in C if p == "gghh"})]
    arms = {a: dict(st, line="", key=True) for a, st in ARMS.items() if any(r["arm"] == a for r in recs)}
    arms["floor"] = {"label": r"$\mathrm{med}_i|\ln|1+\epsilon_i z_i||$", "color": "grey", "marker": "", "line": ":"}
    spec = {"kind": "panels", "out": os.path.join(OUT, "transfer_medln_D"), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$",
            "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
            "panels": [{"label": lab} for p, lab in PROC], "legend_panel": 3, "legend": "upper right",
            "panel_loc": "lower left", "arms": arms}
    path = os.path.join(OUT, "transfer_medln_D.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    sys.stdout.flush()   # execv drops unflushed output
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


if __name__ == "__main__":
    if sys.argv[1:2] == ["best"]:
        best()
    elif sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2:])
    elif sys.argv[1:2] == ["plot"]:
        plot()
    elif sys.argv[1:2] == ["transfer"]:
        transfer()
    else:
        sys.exit(__doc__)
