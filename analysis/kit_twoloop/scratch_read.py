"""The scratch arm of the two-loop transfer study (plan kit_twoloop_data, D811/D812): per KIT two-loop target and
D_train, the 8-trial search's best trial (lowest val_loss_no_reg) and its per-event error on bulk_test.

    python3 analysis/kit_twoloop/scratch_read.py best                       # local: sweeps_local/ho2_scr_*
    python analysis/kit_twoloop/scratch_read.py collect <zz_delta dir> ...  # on the site (site run): one SCRREAD line each
    python analysis/kit_twoloop/scratch_read.py collect_hard <zz_delta_hard dir> ...  # the same per hard_test stratum (HARDREAD)
    python3 analysis/kit_twoloop/scratch_read.py hard                       # per hard_test stratum figure from OUT/hard/*.jsonl
    python3 analysis/kit_twoloop/scratch_read.py perevent / deltakin        # largest-D per-event reads (Jean Zay), delta and kinematic figures

Outputs hold KIT's confidential values (D808/D809): `best` writes under backups/ (gitignored), `collect` only prints.
Per run, from tools/eval_delta.py's preds_test.npz (raw = the trained target, KIT's ratio times its Born):
med_i |ln(|pred_i|/|true_i|)| (headline, D613/D636) and the wrong-sign share, mean(sign(pred_i) != sign(true_i)).
"""
import glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "backups", "kit_2026-12-04", "scratch_read")
sys.path.insert(0, ROOT)
from analysis.common.readers import one_truth_kind, truth_kind   # noqa: E402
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
    d = np.log(np.abs(pred) / np.abs(true))
    return {"med_abs_ln": float(np.median(np.abs(d))), "mse_ln": float(np.mean(d ** 2)),
            "wrong_sign": float(np.mean(np.sign(pred) != np.sign(true))), "n": int(true.size)}


def truth_blob(p, sign=1.0):
    """The scored rows and the per-event truth of a preds_test.npz, in pool-row order, for a per-event arm match
    (u2_read.truth_match): rows and truth as zlib+base64 float64 (KIT values: gitignored jsonl only, D808/D809)."""
    import base64, zlib
    row = np.ravel(p["pool_row"])
    o = np.argsort(row, kind="stable")
    z = lambda a: base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes())).decode()
    return {"rows_z": z(row[o].astype("<i8")), "truth_z": z((np.ravel(p["raw_truth"]) * sign)[o].astype("<f8")),
            "truth_kind": truth_kind(p)}


def collect_hard(dirs):
    """One HARDREAD line per eval dir of eval_delta --kit-hard: per hard_test stratum (kit_hard_blocks.json, pool order)
    med|ln| and the wrong-sign share (measure). A plain-log run read on |target| (eval_delta kit_hard_pool log_only)
    gets the truth's sign back from kit_hard_sign.npy."""
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        blocks = json.load(open(os.path.join(d, "kit_hard_blocks.json")))
        row = np.ravel(p["pool_row"])
        sf = os.path.join(d, "kit_hard_sign.npy")
        sign = np.load(sf)[row] if os.path.exists(sf) else 1.0
        edges = np.cumsum([0] + [n for _, n in blocks])
        st = {}
        for (name, n), a, b in zip(blocks, edges[:-1], edges[1:]):
            m = (row >= a) & (row < b)
            assert m.sum() == n, f"{d}: {name} holds {m.sum()} predictions of {n}"
            st[name] = measure(np.ravel(p["raw_pred"])[m], (np.ravel(p["raw_truth"]) * sign)[m])
        print("HARDREAD " + json.dumps({"dir": os.path.basename(d.rstrip("/")), "strata": st, **truth_blob(p, sign)}))


def collect(dirs):
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        print("SCRREAD " + json.dumps({"dir": os.path.basename(d.rstrip("/")), **measure(p["raw_pred"], p["raw_truth"]),
                                       "truth_kind": truth_kind(p)}))


PROC = [("uugg", r"$e^+e^-\to u\bar u gg$ (LC)"), ("ggtt", r"$gg\to t\bar t$"), ("qqtt", r"$q\bar q\to t\bar t$"),
        ("gghh", r"$gg\to HH$")]


def noise_floor(n_draws=200, seed=0, key="med_abs_ln"):
    """g g -> H H's MC noise floor of med|ln| on bulk_test (design measure): median_i |ln|1 + e_i z_i||, e_i the quoted
    relative error of KIT's ratio at bulk_test point i, z standard normal (a perfect model against noisy truth);
    key="mse_ln": the same for the MSE, E_i[ln^2|1 + e_i z_i|]."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    g = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")["bulk_test"]["bulk"]
    e = np.abs(g["ratio_to_born_err"][:] / g["ratio_to_born"][:])
    z = np.random.default_rng(seed).standard_normal((n_draws, e.size))
    l = np.log(np.abs(1 + e * z))
    return float(np.mean(l ** 2)) if key == "mse_ln" else float(np.median(np.abs(l)))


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
        "ftTLL": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^"}}
HIDDEN = {"ftTL"}   # taken out of every two-loop figure (Joaquin 2026-12-07: "take out the orange line ... more readable")
CHANGE = ("Changed points: every run is now scored against KIT's values as stored, in double precision (before: the "
          "true value was rebuilt from the single-precision training target and, for runs with a sign head, raised to "
          "the training pool's 1% quantile of |V| where it lay below).")
RATIO_CHANGE = ""   # sent with the 2026-12-07 version
DODGE_CHANGE = ""   # the 2026-12-07 changes (arm taken out, ratio limits, no sideways shift) went with that version
OLD = "rebuilt_1208"   # the reads scored on the rebuilt truth, kept under OUT/OLD (and OUT/hard/OLD) for the change line


def moved(new, old, procs=None):
    """{process: (lo, hi)} of new over old 3-seed medians, over the cells (any key after process) both hold with the
    same seeds: how far the exact truth moved each plotted point."""
    out = {}
    for c, v in new.items():
        if c in old and sorted(v) == sorted(old[c]) and (procs is None or c[0] in procs):
            r = float(np.median(list(v.values())) / np.median(list(old[c].values())))
            lo, hi = out.get(c[0], (r, r))
            out[c[0]] = (min(lo, r), max(hi, r))
    return out


def moved_text(m):
    return (" Each plotted median moved by a factor (new over old) of " +
            "; ".join(f"{fac(*m[p])} in {PLAIN[p]}" for p, _ in PROC if p in m) + ".") if m else ""


def fac(lo, hi):
    """span of two move factors, or 'below 0.1%' when both round to 1.000."""
    return "1 (below 0.1%)" if f"{lo:.3f}" == f"{hi:.3f}" == "1.000" else span(lo, hi)


def cells(key="med_abs_ln", files="*.jsonl"):
    """{(process, arm, D): {seed: med|ln|}} from every SCRREAD line under OUT, and {(process, D): {seed: ...}} of arm 2
    from the seed-43 tree parent (dirs _rerunp43s<seed>). Scratch of a grid-ordered file counts only its _perm runs.
    key="dir": the run's eval directory name instead of its med|ln|; files="hard/*.jsonl", key="strata": the HARDREAD lines."""
    C, P, kinds = {}, {}, []
    for f in sorted(glob.glob(os.path.join(OUT, files))):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            m = re.match(r"ho2_(scr|ftT|ftTL|ftTLL)_(\w+?)_n(\d+)(_perm)?__trial_\d+(?:_reruns?(4[34])b?|_rerunp43s(4[234]))?$",
                         d["dir"])
            if not m:
                continue
            arm, proc, n, perm, seed, pseed = m.groups()
            if arm in HIDDEN or key not in d:   # an arm taken out, or a line read before its key was measured
                continue
            if arm == "scr" and proc in PERM and not perm:
                continue
            kinds.append(d.get("truth_kind"))
            if pseed:
                P.setdefault((proc, int(n)), {})[int(pseed)] = d[key]
            else:
                C.setdefault((proc, arm, int(n)), {})[int(seed or 42)] = d[key]
    one_truth_kind(kinds, f"{OUT}/{files}")   # every arm compared on one truth
    return C, P


def batch_cells(key="med_abs_ln", files="*.jsonl"):   # dup-ok: other run names and keys (batch arm), cells() must keep its own
    """Step 29's fixed-batch runs (sweep/submit_fixed_batch.py: <trial>_rerun<tag>[p43]s<seed>, tag kb = arm K, the kept
    trial as run; fb = F, at the second-smallest batch; km = M, checkpoint on the mu MSE; arm scrU2 trained on V2/B - U2,
    U2 added back by eval_delta): {(batch arm, process, arm, D):
    {seed: value}}, kept apart from cells(), whose runs used the first train rows (D908). Runs from the seed-43 tree
    parent (p43) are dropped: D922 'we pretrain once and that's it'."""
    B, kinds = {}, []
    for f in sorted(sum((glob.glob(os.path.join(OUT, p)) for p in ([files] if isinstance(files, str) else files)), [])):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            m = re.match(r"ho2_(scr|scrU2|ftT|ftTL|ftTLL|ftTb|ftTU2srch|ftTLLU2srch)_(\w+?)_n(\d+)(_perm)?__trial_\d+(?:_r\d+)?_rerun(kb|fb|km)(p43)?s(4[234])(?:_r1)?$", d["dir"])
            # step 34: the D920 searches' arm K is their kept trial (seed 42) and its step-33 _reruns43/44, not a _rerunkb
            m33 = re.match(r"ho2_(ftTU2srch|ftTLLU2srch)_(\w+?)_n(\d+)__trial_\d+(?:_reruns(4[34]))?$", d["dir"])
            if m33 and key in d:
                kinds.append(d.get("truth_kind"))
                c = ("K", m33[2], m33[1], int(m33[3]))
                sd = int(m33[4] or 42)
                trial = d["dir"].split("_reruns")[0]   # one kept trial per search: a second trial's run is refused
                assert B.setdefault(("trial",) + c[1:], trial) == trial, ("two trials of one D920 search", d["dir"])
                B.setdefault(c, {})[sd] = d[key]   # the same run read in two collect files: one value
                continue
            if not m or key not in d or m[6]:   # m[6]: from the seed-43 tree parent (D922)
                continue
            arm, proc, n, perm, tag, p43, seed = m.groups()
            if arm == "scr" and proc in PERM and not perm:   # read in file order before ef7d72cf7, as cells()
                continue
            kinds.append(d.get("truth_kind"))
            B.setdefault(({"kb": "K", "fb": "F", "km": "M"}[tag], proc, arm, int(n)), {})[int(seed)] = d[key]
    one_truth_kind(kinds, f"{OUT}/{files}")
    return {c: v for c, v in B.items() if c[0] != "trial"}


YLAB = {"med_abs_ln": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
        "mse_ln": r"$\mathrm{MSE}(\ln|\mathcal{M}|^2)$"}
FIGNAME = {"med_abs_ln": "transfer_medln_D", "mse_ln": "transfer_mse_D"}
RESCORED_UNSENT = {"med_abs_ln"}   # measures whose last sent figure predates the exact-truth re-score (MSE was sent re-scored @61ff8d9)
FLOOR_LABEL = "KIT's MC error alone"   # the error an exact model shows against KIT's MC-noisy values (caption)


def bar(C, P, proc, arm, D):
    """(median, low, high, f) of a cell's bar in transfer(): its seeds' median and [min, max], a fine-tune arm's range
    widened by the parent-seed factor f (arm 2 from the seed-43 tree parent over arm 2 from the seed-42 one, 3-seed
    medians, inverted when below 1); f = 1 when not widened."""
    y = np.array(list(C[(proc, arm, D)].values()))
    f = 1
    if arm != "scr" and len(P.get((proc, D), {})) == 3 and len(C.get((proc, "ftT", D), {})) == 3:
        f = float(np.median(list(P[(proc, D)].values())) / np.median(list(C[(proc, "ftT", D)].values())))
        f = max(f, 1 / f)
    return float(np.median(y)), float(y.min()) / f, float(y.max()) * f, f


def transfer(key="med_abs_ln"):
    """Per target, med|ln| (key="mse_ln": the MSE of ln|M|^2) against D_train for each arm: the median of its seeds (42-44) with the [min, max] range as
    bar; a fine-tune arm's range is widened by the parent-seed factor of its cell (arm 2 from the seed-43 tree parent
    over arm 2 from the seed-42 one, 3-seed medians, inverted when below 1), the design's band. g g -> H H with its MC
    noise floor; prints per cell the values, the factor and, for g g -> H H, each arm's smallest D reaching the floor
    (stdout only: KIT values, D809)."""
    C, P = cells(key)
    N, _ = cells("n")
    old = cells(key, f"{OLD}/*.jsonl")[0] if glob.glob(os.path.join(OUT, OLD, "*.jsonl")) else {}
    fl = noise_floor(key=key)
    recs, reach, fs = [], {}, []
    widen = False   # D922 'we pretrain once': bars over seeds 42-44 of the one parent, no seed-43-parent points
    for (proc, arm, D), v in sorted(C.items()):
        y = np.array(list(v.values()))
        med, lo, hi, f = bar(C, P, proc, arm, D)
        if not widen:
            lo, hi = float(y.min()), float(y.max())
        if f != 1:
            fs.append(f)
        print("CELL " + json.dumps({"process": proc, "arm": arm, "D": D, "seeds": sorted(v), "median": med,
                                    "min": float(y.min()), "max": float(y.max()), "parent_seed_factor": f}))
        if proc == "gghh" and float(y.min()) <= fl and len(v) == 3:  # the plotted seeds, not the widened band
            reach[arm] = min(reach.get(arm, D), D)
        recs.append({"panel": [p for p, _ in PROC].index(proc), "arm": arm, "x": D, "y": med,
                     "yerr": [med - lo, hi - med]})
    print("FLOOR " + json.dumps({"floor": fl, "first_D_reaching": reach}))
    # D922: the seed-43 tree parent is dropped; P only sizes the old widening named in the change line
    above = [float(np.median(list(v.values()))) / fl for (p, _, _), v in C.items() if p == "gghh"]
    Dh = max(D for (p, _, D) in C if p == "gghh")
    above_top = [float(np.median(list(v.values()))) / fl for (p, _, D), v in C.items() if p == "gghh" and D == Dh]
    recs += [{"panel": 3, "arm": "floor", "x": D, "y": fl} for D in sorted({D for (p, _, D) in C if p == "gghh"})]
    arms = {a: dict(st, key=True) for a, st in ARMS.items() if any(r["arm"] == a for r in recs)}   # each arm's points joined, as the one-loop study's
    med = key == "med_abs_ln"
    arms["floor"] = {"label": "MC error of the true values" if med else FLOOR_LABEL, "color": "grey", "marker": "",
                     "line": ":", "key": True}   # its formula in the caption; key: named in the legend of the q q~ panel
    name = FIGNAME[key]
    spec = {"kind": "panels", "room": True, "out": os.path.join(OUT, name), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$", "ylabel": YLAB[key],
            "panels": [{"label": lab} for p, lab in PROC], "legend_panel": 3, "legend": "upper right",
            "panel_loc": "lower left", "arms": arms, "ncols": 2}   # 4 panels: 2x2 (figure-style)
    # g g -> H H readable (Joaquin 2026-12-07, cold read): each panel's y range its own, the legend in the empty q q~ corner
    spec.update(sharey=False, legend_panel=2 if med else 0, panels=[{"label": lab, "ylabel": YLAB[key]} for p, lab in PROC])
    path = os.path.join(OUT, name + ".spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    ns = {p: sorted({n for (q, _, _), v in N.items() if q == p for n in v.values()}) for p in STEM}
    assert all(len(v) == 1 for v in ns.values()), f"runs of one target scored different event counts: {ns}"
    seeds = sorted({sd for v in C.values() for sd in v})
    facts = {"n": {p: v[0] for p, v in ns.items()}, "D": {p: sorted({D for (q, _, D) in C if q == p}) for p in STEM},
             "steps": steps_by_D(C)[0], "trials": steps_by_D(C)[1], "seeds": seeds, "factor": [min(fs), max(fs)], "widen": widen,
             "key": key, "above": [min(above), max(above)],
             "above_top": [min(above_top), max(above_top)], "Dh": Dh, "floor": fl, "moved": moved(C, old)}
    spec["facts"] = facts   # read back by pairs() (the per-process figures of both measures)
    json.dump(spec, open(path, "w"), indent=1)
    write_caption(os.path.join(OUT, name), caption_transfer(facts))
    sys.stdout.flush()   # execv drops unflushed output
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


def pairs():
    """Per target one 1x2 figure (Joaquin 2026-12-07: "per process the delta and mse vs Dtrain plots side by side"):
    left med|ln|, right MSE(ln|M|^2) against D_train, the points, bars and arms of transfer_medln_D and transfer_mse_D
    (read from their spec files: run `transfer` and `transfer mse_ln` first), g g -> H H with its MC line in both."""
    sp = {k: json.load(open(os.path.join(OUT, FIGNAME[k] + ".spec.json"))) for k in FIGNAME}
    for i, (proc, lab) in enumerate(PROC):
        recs = [dict(r, panel=j) for j, k in enumerate(FIGNAME) for r in sp[k]["records"] if r["panel"] == i]
        arms = {a: st for a, st in sp["mse_ln"]["arms"].items() if any(r["arm"] == a for r in recs)}
        base = os.path.join(OUT, f"pair_{proc}_D")
        spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
                "xlabel": r"$D_{\rm train}$", "sharey": False, "ncols": 2, "legend_panel": 0, "legend": "upper right",
                "panel_loc": "lower left", "arms": arms,
                "panels": [{"label": lab, "ylabel": YLAB[k]} for k in FIGNAME]}
        _draw(spec, base, caption_pair(proc, sp["med_abs_ln"]["facts"], sp["mse_ln"]["facts"]))


def caption_pair(proc, fm, fq):
    n, Ds, sd = fm["n"][proc], fm["D"][proc], fm["seeds"]
    st = "; ".join(f"{D}: {'/'.join(map(str, fm['steps'][str(D)] if str(D) in fm['steps'] else fm['steps'][D]))}"
                   for D in Ds)
    sub = ""
    if proc == "uugg":
        import h5py
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from checks import D2L
        nk = h5py.File(os.path.join(D2L, f"{STEM[proc]}.h5"), "r")["bulk_test"]["bulk"]["H2"].shape[0]
        if n < nk:   # the first reads scored a subsample (inherited data.eval_subsample); the step-11 re-read all of them
            sub = (f" These {n} are a subsample of KIT's {nk} bulk test events (data.eval_subsample inherited from the "
                   f"one-loop template); the re-read on all {nk} is pending.")
    fl = ""
    if proc == "gghh":
        fl = (f" Dotted line \"{FLOOR_LABEL}\": the error an exact model shows against KIT's values, which carry KIT's "
              f"Monte Carlo uncertainty: med_i|ln|1+epsilon_i z_i|| in the left panel and E_i[ln^2|1+epsilon_i z_i|] in "
              f"the right, epsilon_i the relative MC error KIT quotes for test point i and z_i a standard normal draw. "
              f"At the largest D_train = {fm['Dh']} every arm sits {span(*fm['above_top'])} times above it in the "
              f"median ({span(*fm['above'])} over all D_train) and {span(*fq['above_top'])} times in the MSE "
              f"({span(*fq['above'])} over all D_train): KIT's uncertainty alone produces most of that error, so no arm "
              f"can improve much there.")
    return (f"{PLAIN[proc]}, two-loop target, on KIT's bulk test events ({n} scored per run): left panel "
            f"med_i|ln(|M|^2_pred,i/|M|^2_true,i)|, right panel MSE(ln|M|^2) = mean_i ln^2(|M|^2_pred,i/|M|^2_true,i), "
            f"both against D_train, the number of two-loop training events ({', '.join(map(str, Ds))}).{sub} |M|^2 is "
            f"the trained two-loop target V, KIT's ratio times its Born, so both measures are the same on the ratio. "
            f"Each point is the median over seeds {', '.join(map(str, sd))} of the {fm['trials']}-trial search's best "
            f"hyperparameters, at its true D_train, each arm's points joined by a line; bars span the smallest to the "
            f"largest seed, every fine-tuned arm from one pretraining (seed 42) of its parent. Before, the fine-tuned "
            f"arms' bars were widened by a parent-seed factor ({span(*fm['factor'])} in the median, "
            f"{span(*fq['factor'])} in the MSE); now they span the seeds only. Training steps per D_train ({st}), so compute differs "
            f"between D_train values. Each panel has its own y range. {legend_text()}{fl}"
            + (f" {CHANGE} Each point moved by a factor (new over old) of {fac(*fm['moved'][proc])} in the left panel "
               f"and {fac(*fq['moved'][proc])} in the right." if proc in fm.get("moved", {}) else ""))


def steps_by_D(C):
    """{D: sorted training steps} over every cell's sweep config (fidelity_schedule.t_steps, the steps it ran)."""
    import yaml
    out = {}
    for (proc, arm, D) in C:
        f = glob.glob(os.path.join(ROOT, "sweep", f"sweep_config_ho2_{arm}_{proc}_n{D}.yaml")) + \
            glob.glob(os.path.join(ROOT, "sweep", f"sweep_config_ho2_{arm}_{proc}_n{D}_perm.yaml"))
        for g in f:
            c = yaml.safe_load(open(g))
            out.setdefault(D, set()).update(c["fidelity_schedule"]["t_steps"])
            out.setdefault("trials", set()).add(c["n_trials"])
    tr = out.pop("trials")
    assert len(tr) == 1, f"searches of different sizes: {tr}"
    return {D: sorted(v) for D, v in sorted(out.items())}, tr.pop()


def span(lo, hi):
    """'a to b' with the fewest decimals (1 to 3) that tell lo and hi apart; one value when they are equal there."""
    for d in (1, 2, 3):
        a, b = f"{lo:.{d}f}", f"{hi:.{d}f}"
        if a != b:
            return f"{a} to {b}"
    return f"{lo:.1f}"


def caption_transfer(f):
    n, sd, med = f["n"], f["seeds"], f.get("key", "med_abs_ln") == "med_abs_ln"
    st = "; ".join(f"{D}: {'/'.join(map(str, v))}" for D, v in f["steps"].items())
    tg = "; ".join(f"{PLAIN[p]} at D_train = {', '.join(map(str, f['D'][p]))} ({n[p]} test events scored per run)"
                   for p, _ in PROC)
    q = "Median of |ln(|M|^2_pred/|M|^2_true)|" if med else "MSE(ln|M|^2) = mean_i ln^2(|M|^2_pred,i/|M|^2_true,i)"
    lay = f" Each panel has its own y range; the legend sits in the {'q q~ -> t t~' if med else 'u u~ g g'} panel."
    fl = ("Dotted line \"MC error of the true values\" (g g -> H H): med_i|ln|1+epsilon_i z_i||" if med else
          f"Dotted line \"{FLOOR_LABEL}\" (g g -> H H): E_i[ln^2|1+epsilon_i z_i|]")
    return (f"{q} on KIT's bulk test events against D_train, the number of two-loop "
            f"training events, for the four KIT two-loop targets: {tg}. |M|^2 here is the trained two-loop target V, "
            f"KIT's ratio times its Born, so the measure is the same on the ratio r = V/Born.{lay} Each point is the median over "
            f"seeds {', '.join(map(str, sd))} of the {f['trials']}-trial search's best hyperparameters, each arm's points joined by "
            f"a line; bars span the smallest to the largest seed" + (f", and for the fine-tuned arms they are widened by the "
            f"parent-seed factor (the tree-parent arm's 3-seed median from a seed-43 parent over that from the seed-42 "
            f"parent, {f['factor'][0]:.1f} to {f['factor'][1]:.1f})" if f.get("widen", True) else
            "; every fine-tuned arm starts from one pretraining (seed 42) of its parent") + f". Training steps per D_train ({st}), so compute "
            f"differs between D_train values. "
            f"{legend_text()} {fl}, epsilon_i the relative MC error KIT quotes for test point i and z_i a standard "
            f"normal draw, the error a perfect model would show against KIT's noisy values. In g g -> H H, at the largest "
            f"D_train = {f['Dh']} every arm sits {span(*f['above_top'])} times above that "
            f"line ({span(*f['above'])} times over all D_train): KIT's Monte Carlo uncertainty on "
            f"the true values alone produces most of that error, so no arm can improve much there."
            + (f" {CHANGE}{moved_text(f.get('moved', {}))}" if f.get("widen", True) else
               (f" {CHANGE}{moved_text(f.get('moved', {}))}" if f.get("key") in RESCORED_UNSENT else
                " Changed points: no plotted median moved.") + " The fine-tuned arms' bars span seeds 42, 43, 44 from the one parent "
               f"(the version first sent widened them by a parent-seed factor of {f['factor'][0]:.1f} to {f['factor'][1]:.1f}); "
               "the open squares \"fine-tuned, tree parent pretrained with seed 43\" are removed (no second pretraining)."))


PEREV = r"""
import base64, io, json, os, sys, numpy as np
out = {}
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "preds_test.npz"))
    b = io.BytesIO()
    np.savez_compressed(b, raw_pred=z["raw_pred"], raw_truth=z["raw_truth"], pool_row=z["pool_row"],
                        truth_kind=np.array(str(z["truth_kind"]) if "truth_kind" in z.files else "rebuilt"))
    out[os.path.basename(d)] = base64.b64encode(b.getvalue()).decode()
print("PEREV " + json.dumps(out))
"""
NPZ = os.path.join(OUT, "perevent.npz")
NPZ_OLD = os.path.join(OUT, "perevent_rebuilt_1208.npz")   # the per-event reads on the rebuilt truth (before step 14)


def same_truth(z, a, b, tol=1e-9):
    """Do runs a and b of z score the same events against the same truth, every event within tol relative?"""
    ra, rb = np.ravel(z[f"{a}/pool_row"]), np.ravel(z[f"{b}/pool_row"])
    oa, ob = np.argsort(ra, kind="stable"), np.argsort(rb, kind="stable")
    if ra.size != rb.size or not (ra[oa] == rb[ob]).all():
        return False
    return bool(np.all(np.abs(np.ravel(z[f"{a}/raw_truth"])[oa] / np.ravel(z[f"{b}/raw_truth"])[ob] - 1) <= tol))


def truth_moved(z, zo, dirs):
    """' The true value changed on k of n events ...': per run of dirs, the events (matched by pool_row) whose truth in
    z differs from that in zo by more than 1e-6 relative; the largest such count and factor over the runs."""
    k, n, f = 0, 0, 1.0
    for d in dirs:
        if f"{d}/raw_truth" not in zo.files:
            continue
        ra, rb = np.ravel(z[f"{d}/pool_row"]), np.ravel(zo[f"{d}/pool_row"])
        oa, ob = np.argsort(ra, kind="stable"), np.argsort(rb, kind="stable")
        assert (ra[oa] == rb[ob]).all(), f"{d}: the two reads scored different events"
        r = np.abs(np.ravel(z[f"{d}/raw_truth"])[oa] / np.ravel(zo[f"{d}/raw_truth"])[ob])
        off = np.abs(r - 1) > 1e-6
        k, n = max(k, int(off.sum())), r.size
        if off.any():
            f = max(f, float(np.max(np.maximum(r[off], 1 / r[off]))))
    return (f" The true value changed on up to {k} of the {n} events of a run, by a factor up to {f:.3g}." if k else
            " No true value changed by more than 1e-6 relative.") if n else ""
# a run keeps pool_row matching the bulk_test ratio on >98% of events: the design's pool_row check (rtol 1e-5)
ROW_MATCH = 0.98
STEM = {"ggtt": "ho_gg_tt", "qqtt": "ho_uu_tt", "gghh": "ho_gg_hh", "uugg": "ho_ee_uugg"}


def largest():
    """{(process, arm): {seed: eval dir}} at each target's largest D_train (design: delta plots and kinematic
    distributions for every arm there), and {process: D}."""
    C, _ = cells("dir")
    Dmax = {p: max(D for (q, _, D) in C if q == p) for p in STEM}
    return {(p, a): v for (p, a, D), v in C.items() if D == Dmax[p]}, Dmax


def zz_dir(d):
    """The $SCRATCH dir holding run d's eval-only reads: u u~ g g's are re-read on the whole bulk_test in
    zz_delta_full (the first reads scored 10000, the inherited data.eval_subsample); the scrU2 arm's reads (whole
    test from the start) all sit in zz_delta."""
    return "zz_delta_full" if "_uugg_" in d and "_scrU2_" not in d else "zz_delta"


def perevent(L=None, npz=None, job=True, zz=None):
    """Per-event raw_pred, raw_truth, pool_row and truth kind of every run of L (default largest()), read on Jean Zay
    (its $SCRATCH/zz_delta), saved to npz (default NPZ; gitignored: KIT values, D809). job=False: a login-node read
    (a few runs, under a minute; Jean Zay's prepost queue sat over an hour, E22694)."""
    import base64, io
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    L = L or largest()[0]
    npz = npz or NPZ
    dirs = sorted(d for v in L.values() for d in v.values())
    zz = zz or zz_dir   # run d -> its $SCRATCH eval dir name (another run set's reads sit elsewhere)
    got = site_python(PEREV, [f"$SCRATCH/{zz(d)}/{d}" for d in dirs], "PEREV", site="jeanzay", timeout=900, job=job)   # a CPU job, not the login node: the first call submits, a later one reads
    have = {}
    for d, b in got.items():
        z = np.load(io.BytesIO(base64.b64decode(b)))
        have.update({f"{d}/{k}": z[k] for k in z.files})
    np.savez_compressed(npz, **have)
    print(f"perevent: {len(got)} of {len(dirs)} runs -> {npz}")


def kin_vars(proc, g, rows):
    """The two kinematic variables of a target's bulk_test rows: KIT's own beta / m_HH (singular_var) and cos theta
    for t t~ and H H; for u u~ g g (sqrt s fixed) the softest gluon's 2E_g/sqrt(s) and the smallest singular pair's
    s_ij/s (checks.pairs_y), as log10."""
    if proc != "uugg":
        x0 = r"$\beta=\sqrt{1-4m_t^2/s}$" if proc != "gghh" else r"$m_{HH}$ [GeV]"
        return [(x0, g["singular_var"][:][rows]), (r"$\cos\theta$", g["cos_theta"][:][rows])]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import pairs_y
    p = g["momenta"][:][rows]
    rs = p[:, 0, 0] + p[:, 1, 0]   # sqrt(s) in the CM frame: E_1 + E_2
    x = 2 * np.minimum(p[:, 4, 0], p[:, 5, 0]) / rs
    y = np.min(np.stack(list(pairs_y(p).values())), axis=0)
    return [(r"$\log_{10}(2E_{g,\min}/\sqrt{s})$", np.log10(x)), (r"$\log_{10}\min_{ij}(s_{ij}/s)$", np.log10(y))]


def n_bins(n):
    """The one binning rule of the delta and kinematic figures: Rice, ceil(2 N^(1/3)), N the target's bulk_test events."""
    return int(np.ceil(2 * n ** (1 / 3)))


def kin_edges(x, n):
    """n equal-width bins over x's full range; a grid variable with fewer distinct values than n (t t~ beta lines)
    gets one bin per grid value, edges halfway between."""
    u = np.unique(x)
    if u.size > n:
        return np.linspace(x.min(), x.max(), n + 1)
    return np.r_[1.5 * u[0] - 0.5 * u[1], (u[1:] + u[:-1]) / 2, 1.5 * u[-1] - 0.5 * u[-2]]


PLAIN = {"uugg": "e+e- -> u u~ g g (leading colour)", "ggtt": "g g -> t t~", "qqtt": "q q~ -> t t~", "gghh": "g g -> H H"}
KIN_PLAIN = {"ggtt": ["beta = sqrt(1-4m_t^2/s)", "cos theta"], "qqtt": ["beta = sqrt(1-4m_t^2/s)", "cos theta"],
             "gghh": ["m_HH [GeV]", "cos theta (folded to [0, 1] by KIT)"],
             "uugg": ["log10(2E_g,min/sqrt(s)), the softer gluon's energy fraction",
                      "log10 min_ij(s_ij/s), the smallest of the five singular pair invariants (u g, u~ g, g g) over s"]}
V_PART = {"ggtt": "the two-loop A2", "qqtt": "the two-loop A2", "gghh": "the finite virtual part",
          "uugg": "H2 times the leading-colour Born"}
V_TEXT = ("V is the two-loop target: KIT's ratio times its Born (for t t~ the two-loop A2, for H H the finite virtual "
          "part, for u u~ g g H2 times the leading-colour Born).")


def v_text(proc):
    """V_TEXT for one target only (a figure of one process names only its own V; cold read 2026-12-21)."""
    return f"V is the two-loop target, {V_PART[proc]}: KIT's ratio times its Born."


def lowest_line_text(f):
    """The t t~ / H H test grid's lowest line of the singular variable, where an arm's |Delta| can leave the bulk
    (cold read 2026-12-21: the isolated q q~ -> t t~ bin is that line, every seed): per arm its median |Delta| there and
    on the other lines, read from the plotted events."""
    lo = f.get("lowest")
    if not lo:
        return ""
    return (f" On the grid's lowest {lo['var']} line ({lo['var']} = {lo['value']:g}, {lo['n']} of the {f['n_events_per_run']} "
            "events per run, the same events in every seed) the median |Delta| is " + "; ".join(
                f'"{f["labels"][a]}" {v[0]:.2g} there, {v[1]:.2g} on the other lines' for a, v in lo["arms"].items()) + ".")


def events_per_run(z, L, proc):
    """The bulk test events each run of a target scored (perevent.npz), asserted equal across its runs."""
    n = {np.ravel(z[f"{d}/raw_truth"]).size for (p, _), v in L.items() if p == proc for d in v.values()}
    assert len(n) == 1, f"{proc}: runs scored different event counts {sorted(n)}"
    return n.pop()


def legend_text():
    """The arms' legend entries defined, the parents' process counts read from their recipes."""
    cnt = lambda r: sum(1 for l in open(os.path.join(ROOT, "recipes", r)) if l.startswith("  - "))
    nT, nTL = cnt("ho2_T.yaml"), cnt("ho2_TL.yaml")
    return (f'Legend: "from scratch" = trained on the target\'s two-loop rows only; "fine-tuned, tree parent" = fine-tuned '
            f'from a parent pretrained on {nT} tree-level datasets (recipes/ho2_T.yaml); "fine-tuned, tree + 1- + '
            f'2-loop parent" = from a parent pretrained on those, {nTL - nT} one-loop datasets (recipes/ho2_TL.yaml) and '
            f'the other {len(STEM) - 1} KIT two-loop sets, the target\'s own set held out.')


def rule_text(n):
    return (f"Binning rule, the same for every delta and kinematic figure: ceil(2 N^(1/3)) bins (Rice rule), N the "
            f"target's bulk test events scored per run (here N = {n}, {n_bins(n)} bins); a grid variable with fewer "
            f"distinct values gets one bin per value.")


def caption_delta(f):
    n, sd = f["n_events_per_run"], f["seeds"]
    zero = [a for a, k in f["zero"].items() if k]
    z = (" " + "; ".join(f'{f["zero"][a]} event(s) of "{f.get("labels", {}).get(a) or ARMS[a]["label"]}"' for a in zero) +
         " have |Delta| = 0 in double precision (no logarithm) and are counted in the lowest bin.") if zero else ""
    return (f"{PLAIN[f['process']]}, two-loop target, at the largest D_train = {f['D']}: the fraction of each arm's "
            f"events per unit log10|Delta|, (1/N) dN/dlog10|Delta|, against |Delta| = |ln(|V_pred|/|V_true|)| on a log "
            f"axis (as arXiv:2603.22407), over the {n} KIT bulk test events scored per run, the {len(sd)} seeds "
            f"({', '.join(map(str, sd))}) of each arm pooled ({len(sd) * n} entries per arm); {f['n_bins']} bins equally "
            f"spaced in log10|Delta| over the full range of all arms, nothing cut; linear y, so an empty bin lies on the "
            f"axis and each arm is one continuous line.{lowest_line_text(f)} {rule_text(n)}{z} {v_text(f['process'])} {f.get('legend') or legend_text()} "
            f"{f.get('change', CHANGE)}".rstrip())


def caption_kin(f):
    n, sd = f["n_events_per_run"], f["seeds"]
    b = (f"one bin per grid value ({f['n_bins']})" if f["grid"] else f"{f['n_bins']} equal-width bins over its full range")
    return (f"True against predicted distribution of {PLAIN[f['process']]} at the largest D_train = {f['D']}: upper "
            f"panel Sigma = sum over the bin of |V| against {f['variable']}, over the {n} KIT bulk test events scored "
            f"per run, the predictions of the {len(sd)} seeds ({', '.join(map(str, sd))}) of each arm pooled (truth "
            f"summed over the same events); {b}; every event inside the x range. {rule_text(n)} Lower panel "
            f"Sigma_pred/Sigma_true per bin, on an axis centred on 1 that is linear near 1 and logarithmic further out "
            f"(asinh), spanning every bin's ratio, so no bin is clipped. {v_text(f['process'])} Black "
            f"line truth: Sigma of KIT's values. {f.get('legend') or legend_text()} "
            f"{f.get('change', CHANGE + ' ' + RATIO_CHANGE)}".rstrip())


def bias_scatter(proc="qqtt"):
    """Per arm at the target's largest D_train, seeds pooled: the signed mean of Delta = ln(|V_pred|/|V_true|) (the
    coherent bias), the median and 90th percentile of |Delta| (the per-event scatter), the same on the lowest beta line,
    and Sigma_pred/Sigma_true per cos theta bin of the kinematic figure (kin_edges, n_bins). Stdout only (KIT values,
    D809). Tests whether sum |V| per bin sees the bias while the delta plot sees the scatter."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    z = np.load(NPZ)
    L, Dmax = largest()
    g = h5py.File(os.path.join(D2L, f"{STEM[proc]}.h5"), "r")["bulk_test"]["bulk"]
    tkey, bkey = {"uugg": ("H2", "born_lc"), "gghh": ("ratio_to_born", "born")}.get(proc, ("ratio_to_born", "born_A"))
    R, B, beta, cos = g[tkey][:], g[bkey][:], g["singular_var"][:], g["cos_theta"][:]
    e = kin_edges(cos, n_bins(events_per_run(z, L, proc)))
    b0 = beta.min()
    for a in ARMS:
        if len(L.get((proc, a), {})) != 3:
            continue
        ds = [L[(proc, a)][sd] for sd in (42, 43, 44)]
        pr, tr, rw = (np.concatenate([np.ravel(z[f"{d}/{k}"]) for d in ds]) for k in ("raw_pred", "raw_truth", "pool_row"))
        assert np.isclose(tr, R[rw], rtol=1e-5).mean() > ROW_MATCH
        d = np.log(np.abs(pr) / np.abs(tr))
        lo = np.isclose(beta[rw], b0)
        V, T = np.abs(pr * B[rw]), np.abs(tr * B[rw])
        ratio = np.histogram(cos[rw], e, weights=V)[0] / np.histogram(cos[rw], e, weights=T)[0]
        st = lambda m: {"mean_Delta": float(d[m].mean()), "med_absDelta": float(np.median(np.abs(d[m]))),
                        "q90_absDelta": float(np.quantile(np.abs(d[m]), 0.9)), "n": int(m.sum())}
        print("BIAS " + json.dumps({"process": proc, "D": Dmax[proc], "arm": a, "all": st(np.ones_like(lo)),
                                    f"beta_{b0:g}": st(lo), "not_lowest_beta": st(~lo),
                                    "cos_ratio": [round(float(x), 5) for x in ratio]}))


def deltakin(L=None, Dmax=None, npz=None, arm_style=None, prefix="", legend=None, change=None):
    """Per target at its largest D_train: the Delta histogram of every arm, the events of its three seeds pooled, and
    true against predicted sum |V| per bin of two kinematic variables (kin_vars), V the two-loop target (KIT's ratio
    times its Born, the trained raw quantity). Rows located through pool_row in bulk_test, checked against the truth.
    L, Dmax, npz, arm_style: another arm set (u2_read: from scratch against on V_2/B - U_2), its figures named
    <prefix>delta_..., <prefix>kin<i>_..., captions with that set's legend and change text; every arm of a figure
    scored on one truth kind."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, ROOT)
    from checks import D2L
    z = np.load(npz or NPZ)
    if L is None:
        L, Dmax = largest()
    arm_style = arm_style or ARMS
    lab = dict(PROC)
    for proc, stem in STEM.items():
        arms = [a for a in arm_style if len(L.get((proc, a), {})) == 3]
        if not arms:
            continue
        kinds = {d: str(z[f"{d}/truth_kind"]) if f"{d}/truth_kind" in z.files else None
                 for a in arms for d in L[(proc, a)].values()}
        ex = [d for d, k in kinds.items() if k == "exact"]
        # a file without the key (read before fc1ee5bb8) counts only when its truth is the exact one, event by event
        kinds.update({d: "exact" for d, k in kinds.items() if k != "exact" and ex and same_truth(z, d, ex[0])})
        one_truth_kind(list(kinds.values()), f"deltakin {proc}")
        g = h5py.File(os.path.join(D2L, f"{stem}.h5"), "r")["bulk_test"]["bulk"]
        tkey, bkey = {"uugg": ("H2", "born_lc"), "gghh": ("ratio_to_born", "born")}.get(proc, ("ratio_to_born", "born_A"))
        R, B = g[tkey][:], g[bkey][:]
        chg = change
        if npz is None and os.path.exists(NPZ_OLD):   # the scratch study redrawn on the exact truth: how far it moved
            chg = CHANGE + truth_moved(z, np.load(NPZ_OLD), [d for a in arms for d in L[(proc, a)].values()])
        ev = {}
        for a in arms:
            ds = [L[(proc, a)][sd] for sd in (42, 43, 44)]
            pr, tr, rw = (np.concatenate([np.ravel(z[f"{d}/{k}"]) for d in ds]) for k in ("raw_pred", "raw_truth", "pool_row"))
            ok = np.isclose(tr, R[rw], rtol=1e-5)   # raw = the ratio (data.target_over_born divides the Born out)
            assert ok.mean() > ROW_MATCH, f"{proc} {a}: pool_row matches the file's ratio on only {ok.mean():.3f}"
            ev[a] = (pr * B[rw], tr * B[rw], rw)   # V = ratio x Born
        lnr = {a: np.log(np.abs(pr) / np.abs(tr)) for a, (pr, tr, rw) in ev.items()}
        allv = np.abs(np.concatenate(list(lnr.values())))
        nev = events_per_run(z, L, proc)   # the target's test events per run (the rule's N), read from the runs
        nb = n_bins(nev)
        edges = np.logspace(np.log10(allv[allv > 0].min()), np.log10(allv.max()), nb + 1)   # the full range: nothing clipped
        edges[[0, -1]] *= [0.999, 1.001]   # float round-off at the ends must not lose the extreme events
        # an exact prediction (|Delta| = 0, no log) is counted in the lowest bin, its count printed for the caption
        print("ZERO " + json.dumps({"process": proc, **{a: int((v == 0).sum()) for a, v in lnr.items()}}))
        recs = [{"arm": a, "counts": np.histogram(np.maximum(np.abs(v), edges[0]), edges)[0].tolist(), "edges": edges.tolist()}
                for a, v in lnr.items()]
        assert all(sum(r["counts"]) == lnr[r["arm"]].size for r in recs)
        arms_st = {a: arm_style[a] for a in arms}
        base = os.path.join(OUT, f"{prefix}delta_{proc}_D{Dmax[proc]}")
        facts = {"process": proc, "D": Dmax[proc], "n_events_per_run": nev, "seeds": [42, 43, 44], "n_bins": nb,
                 "zero": {a: int((v == 0).sum()) for a, v in lnr.items()},
                 **({"lowest": lowest_line(proc, g, ev, lnr)} if proc in ("ggtt", "qqtt") else {}),   # a beta grid; m_HH is continuous
                 **({"legend": legend} if legend else {}), **({"change": chg} if chg is not None else {}),
                 "labels": {a: arm_style[a]["label"] for a in arms}}
        _draw({"kind": "delta", "abs": True, "out": base, "records": recs, "arms": arms_st, "process": lab[proc],
               "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)", "legend": "upper left",
               "fit_top": True, "facts": facts}, base, caption_delta(facts))
        for i, (xl, x) in enumerate(kin_vars(proc, g, np.arange(R.size))):
            e = kin_edges(x, nb)
            recs = [{"arm": a, "edges": e.tolist(), "pred": np.histogram(x[rw], e, weights=np.abs(pr))[0].tolist(),
                     "truth": np.histogram(x[rw], e, weights=np.abs(tr))[0].tolist()} for a, (pr, tr, rw) in ev.items()]
            base = os.path.join(OUT, f"{prefix}kin{i}_{proc}_D{Dmax[proc]}")
            kf = dict(facts, variable=KIN_PLAIN[proc][i], n_bins=len(e) - 1, grid=len(e) - 1 < nb)
            _draw({"kind": "truepred", "facts": kf, "out": base, "records": recs, "arms": arms_st, "process": lab[proc],
                   # a distribution falling to the right: the legend lower left under its high side (fit_top lowers the bottom to clear it)
                   **({"legend": "lower left", "process_loc": "upper right", "legend_pt": "min"} if (proc, i) in (("gghh", 0), ("uugg", 0), ("uugg", 1)) else {"legend": "upper left"}),
                   "xlabel": xl, "ylabel": r"$\Sigma=\sum_{\rm bin}|V|$",
                   "ratio_label": r"$\Sigma_{\rm pred}/\Sigma_{\rm true}$", "ratio": "bulk", "fit_top": True}, base,
                  caption_kin(kf))
        lnr_m = {a: float(np.median(np.abs(v))) for a, v in lnr.items()}
        print("DK " + json.dumps({"process": proc, "D": Dmax[proc], "pooled_med_abs_ln": lnr_m}))


def lowest_line(proc, g, ev, lnr):
    """facts["lowest"] for lowest_line_text: the singular variable's smallest test-grid value, its events per run, and
    per arm the median |Delta| on it and off it (seeds pooled)."""
    sv = g["singular_var"][:]
    v0 = float(sv.min())
    out = {"var": "beta", "value": v0, "n": int((sv == v0).sum()), "arms": {}}
    for a, (pr, tr, rw) in ev.items():
        on = sv[rw] == v0
        out["arms"][a] = (float(np.median(np.abs(lnr[a][on]))), float(np.median(np.abs(lnr[a][~on]))))
    return out


def _centre(st):
    """A hard_test stratum's position on its singular variable: the geometric centre of its bin, or its one value."""
    v = [float(t) for t in re.findall(r"\d[\d.e-]*", st.split("_", 2)[-1])]
    return float(np.sqrt(np.prod(v))) if len(v) == 2 else v[-1]


HARD = [("ggtt", "", r"$\beta=\sqrt{1-4m_t^2/s}$"), ("qqtt", "", r"$\beta=\sqrt{1-4m_t^2/s}$"),
        ("gghh", "top_threshold", r"$D_{\rm train}$"), ("uugg", "soft_x", r"$x=2E_g/\sqrt{s}$"),
        ("uugg", "coll_qg", r"$y=s_{qg}/s$"), ("uugg", "coll_gg", r"$y=s_{gg}/s$"), ("uugg", "azimuth_gg", r"$y=s_{gg}/s,\ \phi_{gg}\in\{0,\pi\}$")]


def hard():
    """Per hard_test stratum med|ln| of every arm (3-seed median, [min, max] bar), at each target's largest D_train
    against the stratum's singular variable (_centre); g g -> H H's one stratum with a Born (top threshold) against
    D_train. From the HARDREAD lines saved under OUT/hard/ (gitignored, D809); every cell printed (stdout only)."""
    C, _ = cells("strata", "hard/*.jsonl")
    Dmax = {p: max(D for (q, _, D) in C if q == p) for p in {q for q, _, _ in C}}
    O = cells("strata", f"hard/{OLD}/*.jsonl")[0] if glob.glob(os.path.join(OUT, "hard", OLD, "*.jsonl")) else {}
    plotted = lambda X: {(p, a, D, st): {sd: v[sd][st]["med_abs_ln"] for sd in v} for (p, a, D), v in X.items()
                         for st in next(iter(v.values())) if (p == "gghh" or D == Dmax[p])
                         and any(q == p and st.startswith(pre) for q, pre, _ in HARD)}
    mv = moved(plotted(C), plotted(O))
    recs = []
    for (proc, arm, D), v in sorted(C.items()):
        for st in sorted(next(iter(v.values()))):
            y = np.array([s[st]["med_abs_ln"] for s in v.values()])
            ws = [s[st]["wrong_sign"] for s in v.values()]
            print("HCELL " + json.dumps({"process": proc, "arm": arm, "D": D, "stratum": st, "seeds": sorted(v),
                                         "median": float(np.median(y)), "min": float(y.min()), "max": float(y.max()),
                                         "wrong_sign_median": float(np.median(ws)), "n": v[min(v)][st]["n"]}))
            for i, (p, pre, _) in enumerate(HARD):
                if p != proc or not st.startswith(pre) or len(v) != 3:
                    continue
                if proc == "gghh":
                    x = D
                elif D == Dmax[proc]:
                    x = _centre(st)
                else:
                    continue
                med = float(np.median(y))
                recs.append({"panel": i, "arm": arm, "x": x, "y": med, "yerr": [med - y.min(), y.max() - med]})
    lab = dict(PROC)
    arms = {a: dict(st, line="") for a, st in ARMS.items() if any(r["arm"] == a for r in recs)}
    # one figure per 2 -> 2 target, one 2x2 of the four u u~ g g families (figure-style: 1, 2 or 4 panels a canvas)
    sys.stdout.flush()
    # t t~: points fill both upper corners, the legend goes above them (make_room) and the process label lower right
    for name, idx, ncols, leg, pl in (("ggtt", [0], 1, "upper left", "lower right"), ("qqtt", [1], 1, "upper left", "lower right"),
                                      ("gghh", [2], 1, "upper right", "lower left"), ("uugg", [3, 4, 5, 6], 2, "upper right", "lower left")):
        rr = [dict(r, panel=idx.index(r["panel"])) for r in recs if r["panel"] in idx]
        spec = {"kind": "panels", "out": os.path.join(OUT, f"hard_medln_{name}"), "records": rr, "xscale": "log",
                "yscale": "log", "ncols": ncols, "legend": leg, "legend_panel": 0,
                "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
                "panels": [{"label": lab[HARD[i][0]], "xlabel": HARD[i][2]} for i in idx], "panel_loc": pl,
                # g g -> H H spans under a decade: labelled ticks only, and the y range to the bars (legend room by make_room)
                **({"yticks": [0.01, 0.02, 0.05, 0.1, 0.2], "ylim": [0.01, 0.2], "room": True, "legend_pt": "min"} if name == "gghh" else {}),
                # against D_train (g g -> H H) each arm's points joined, as every error-vs-D_train figure
                "arms": {a: dict(st, line="-") if name == "gghh" else st for a, st in arms.items() if any(r["arm"] == a for r in rr)}}
        _draw(spec, spec["out"], caption_hard(name, idx, C, Dmax, moved_text({name: mv[name]}) if name in mv else ""))


HARD_PLAIN = {"": "beta = sqrt(1-4m_t^2/s)", "soft_x": "x = 2E_g/sqrt(s), the softer gluon's energy fraction",
              "coll_qg": "y = s_qg/s", "coll_gg": "y = s_gg/s", "azimuth_gg": "y = s_gg/s, at gluon-pair azimuth phi_gg = 0 or pi"}


def caption_hard(name, idx, C, Dmax, chg=""):
    """A hard figure's caption: strata and point counts read from the HARDREAD lines, D_train from the cells."""
    if name != "gghh":
        return caption_hard_strata(name, idx, C, Dmax, chg)
    pre = HARD[idx[0]][1]
    ns = {(st, s[st]["n"]) for (p, _, _), v in C.items() if p == name for s in v.values() for st in s if st.startswith(pre)}
    assert len(ns) == 1, f"{name}: strata or counts differ across runs: {ns}"
    (st, n), = ns
    Ds = sorted({D for (p, _, D) in C if p == name})
    seeds = sorted({sd for (p, _, _), v in C.items() if p == name for sd in v})
    lo, hi = re.findall(r"\d+", st)[-2:]   # the stratum's m_HH window, from its name
    return (f"{PLAIN[name]}, KIT's hard_test top-threshold stratum ({st}: m_HH {lo}-{hi} GeV, {n} points), not the bulk "
            f"test set: med|ln(|M|^2_pred/|M|^2_true)| over the stratum's points against D_train, the number of "
            f"two-loop training events ({', '.join(map(str, Ds))}). Its errors lie above the bulk ones of the g g -> H H "
            f"panel of the D_train figure; the stratum sits at the top-pair threshold, outside the training rows. "
            f"Each marker is the median over seeds {', '.join(map(str, seeds))} of the run with the best hyperparameters "
            f"of the search, its bar the seeds' [min, max], each arm's points joined by a line. |M|^2 is the trained two-loop target "
            f"V, KIT's virtual-over-Born ratio times its Born. {legend_text()} {CHANGE}{chg}")


def caption_hard_strata(name, idx, C, Dmax, chg=""):
    """t t~ and u u~ g g hard figures: per panel the strata at the largest D_train against their singular variable."""
    D = Dmax[name]
    v = {a: s for (p, a, d), s in C.items() if p == name and d == D}
    seeds = sorted({sd for s in v.values() for sd in s})
    strata = {st: x[st]["n"] for s in v.values() for x in s.values() for st in x}
    parts = []
    for i in idx:
        pre = HARD[i][1]
        sts = sorted((st, n) for st, n in strata.items() if st.startswith(pre))
        parts.append(f"against {HARD_PLAIN[pre]} (" + "; ".join(f"{st}: {n} points" for st, n in sts) + ")")
    pan = " Panels, row by row: " if len(idx) > 1 else " "
    return (f"{PLAIN[name]}, KIT's hard_test strata, not the bulk test set: med|ln(|M|^2_pred/|M|^2_true)| over each "
            f"stratum's points at the largest D_train = {D}, {pan}" + "; ".join(parts) + ". Each stratum sits at the "
            f"geometric centre of its bin (or its one value); every stratum lies outside the training rows. Each marker "
            f"is the median over seeds {', '.join(map(str, seeds))} of the run with the best hyperparameters of the "
            f"search, its bar the seeds' [min, max]. |M|^2 is the trained two-loop target V, KIT's ratio times its Born. "
            f"{legend_text()} {CHANGE}{chg}")


def write_caption(base, caption):
    """<base>.caption.txt; a caption for Joaquin never names the matmul precision (D885, Joaquin 2026-12-08)."""
    assert "tf32" not in caption.lower(), "caption mentions the matmul precision (D885)"
    open(base + ".caption.txt", "w").write(caption + "\n")


def _draw(spec, base, caption=None):
    import subprocess
    json.dump(spec, open(base + ".spec.json", "w"))
    if caption:   # written from the facts read off the plotted data, never typed (tests/test_kit_twoloop_captions.py)
        write_caption(base, caption)
    sys.stdout.flush()   # our buffered lines out before plot.py writes to the same stdout (a CELL line was lost in between)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), base + ".spec.json"], check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["best"]:
        best()
    elif sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2:])
    elif sys.argv[1:2] == ["collect_hard"]:
        collect_hard(sys.argv[2:])
    elif sys.argv[1:2] == ["plot"]:
        plot()
    elif sys.argv[1:2] == ["transfer"]:
        transfer(*sys.argv[2:3])
    elif sys.argv[1:2] == ["pairs"]:
        pairs()
    elif sys.argv[1:2] == ["hard"]:
        hard()
    elif sys.argv[1:2] == ["perevent"]:
        perevent(job="--login" not in sys.argv)
    elif sys.argv[1:2] == ["bias"]:
        bias_scatter(*sys.argv[2:3])
    elif sys.argv[1:2] == ["deltakin"]:
        deltakin()
    else:
        sys.exit(__doc__)
