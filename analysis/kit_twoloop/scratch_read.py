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
        print("HARDREAD " + json.dumps({"dir": os.path.basename(d.rstrip("/")), "strata": st}))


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
        "ftTLL": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^"}}
DODGE = {"scr": 0.92, "ftT": 0.97, "ftTL": 1.03, "ftTLL": 1.08}   # x offsets so the bars of one D do not overlap


def cells(key="med_abs_ln", files="*.jsonl"):
    """{(process, arm, D): {seed: med|ln|}} from every SCRREAD line under OUT, and {(process, D): {seed: ...}} of arm 2
    from the seed-43 tree parent (dirs _rerunp43s<seed>). Scratch of a grid-ordered file counts only its _perm runs.
    key="dir": the run's eval directory name instead of its med|ln|; files="hard/*.jsonl", key="strata": the HARDREAD lines."""
    C, P = {}, {}
    for f in sorted(glob.glob(os.path.join(OUT, files))):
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
                P.setdefault((proc, int(n)), {})[int(pseed)] = d[key]
            else:
                C.setdefault((proc, arm, int(n)), {})[int(seed or 42)] = d[key]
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
    arms = {a: dict(st, key=True) for a, st in ARMS.items() if any(r["arm"] == a for r in recs)}   # each arm's points joined, as the one-loop study's
    arms["floor"] = {"label": "MC error of the true values", "color": "grey", "marker": "", "line": ":"}   # its formula in the caption
    spec = {"kind": "panels", "room": True, "out": os.path.join(OUT, "transfer_medln_D"), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$",
            "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
            "panels": [{"label": lab} for p, lab in PROC], "legend_panel": 3, "legend": "upper right",
            "panel_loc": "lower left", "arms": arms, "ncols": 2}   # 4 panels: 2x2 (figure-style)
    path = os.path.join(OUT, "transfer_medln_D.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    sys.stdout.flush()   # execv drops unflushed output
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


PEREV = r"""
import base64, io, json, os, sys, numpy as np
out = {}
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "preds_test.npz"))
    b = io.BytesIO()
    np.savez_compressed(b, raw_pred=z["raw_pred"], raw_truth=z["raw_truth"], pool_row=z["pool_row"])
    out[os.path.basename(d)] = base64.b64encode(b.getvalue()).decode()
print("PEREV " + json.dumps(out))
"""
NPZ = os.path.join(OUT, "perevent.npz")
# a run keeps pool_row matching the bulk_test ratio on >98% of events: the design's pool_row check (rtol 1e-5)
ROW_MATCH = 0.98
STEM = {"ggtt": "ho_gg_tt", "qqtt": "ho_uu_tt", "gghh": "ho_gg_hh", "uugg": "ho_ee_uugg"}


def largest():
    """{(process, arm): {seed: eval dir}} at each target's largest D_train (design: delta plots and kinematic
    distributions for every arm there), and {process: D}."""
    C, _ = cells("dir")
    Dmax = {p: max(D for (q, _, D) in C if q == p) for p in STEM}
    return {(p, a): v for (p, a, D), v in C.items() if D == Dmax[p]}, Dmax


def perevent():
    """Per-event raw_pred, raw_truth and pool_row of every run of largest(), read on Jean Zay (its $SCRATCH/zz_delta),
    saved to NPZ (gitignored: KIT values, D809)."""
    import base64, io
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    L, _ = largest()
    dirs = sorted(d for v in L.values() for d in v.values())
    got = site_python(PEREV, [f"$SCRATCH/zz_delta/{d}" for d in dirs], "PEREV", site="jeanzay", timeout=900, job=True)   # a CPU job, not the login node: the first call submits, a later one reads
    have = {}
    for d, b in got.items():
        z = np.load(io.BytesIO(base64.b64decode(b)))
        have.update({f"{d}/{k}": z[k] for k in z.files})
    np.savez_compressed(NPZ, **have)
    print(f"perevent: {len(got)} of {len(dirs)} runs -> {NPZ}")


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


def deltakin():
    """Per target at its largest D_train: the Delta histogram of every arm, the events of its three seeds pooled, and
    true against predicted sum |V| per bin of two kinematic variables (kin_vars), V the two-loop target (KIT's ratio
    times its Born, the trained raw quantity). Rows located through pool_row in bulk_test, checked against the truth."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checks import D2L
    z = np.load(NPZ)
    L, Dmax = largest()
    lab = dict(PROC)
    for proc, stem in STEM.items():
        arms = [a for a in ARMS if len(L.get((proc, a), {})) == 3]
        g = h5py.File(os.path.join(D2L, f"{stem}.h5"), "r")["bulk_test"]["bulk"]
        tkey, bkey = {"uugg": ("H2", "born_lc"), "gghh": ("ratio_to_born", "born")}.get(proc, ("ratio_to_born", "born_A"))
        R, B = g[tkey][:], g[bkey][:]
        ev = {}
        for a in arms:
            ds = [L[(proc, a)][sd] for sd in (42, 43, 44)]
            pr, tr, rw = (np.concatenate([np.ravel(z[f"{d}/{k}"]) for d in ds]) for k in ("raw_pred", "raw_truth", "pool_row"))
            ok = np.isclose(tr, R[rw], rtol=1e-5)   # raw = the ratio (data.target_over_born divides the Born out)
            assert ok.mean() > ROW_MATCH, f"{proc} {a}: pool_row matches the file's ratio on only {ok.mean():.3f}"
            ev[a] = (pr * B[rw], tr * B[rw], rw)   # V = ratio x Born
        lnr = {a: np.log(np.abs(pr) / np.abs(tr)) for a, (pr, tr, rw) in ev.items()}
        allv = np.abs(np.concatenate(list(lnr.values())))
        nev = lnr[arms[0]].size // 3   # the target's test events per run (the rule's N)
        nb = n_bins(nev)
        edges = np.logspace(np.log10(allv[allv > 0].min()), np.log10(allv.max()), nb + 1)   # the full range: nothing clipped
        edges[[0, -1]] *= [0.999, 1.001]   # float round-off at the ends must not lose the extreme events
        # an exact prediction (|Delta| = 0, no log) is counted in the lowest bin, its count printed for the caption
        print("ZERO " + json.dumps({"process": proc, **{a: int((v == 0).sum()) for a, v in lnr.items()}}))
        recs = [{"arm": a, "counts": np.histogram(np.maximum(np.abs(v), edges[0]), edges)[0].tolist(), "edges": edges.tolist()}
                for a, v in lnr.items()]
        assert all(sum(r["counts"]) == lnr[r["arm"]].size for r in recs)
        arms_st = {a: ARMS[a] for a in arms}
        base = os.path.join(OUT, f"delta_{proc}_D{Dmax[proc]}")
        _draw({"kind": "delta", "abs": True, "out": base, "records": recs, "arms": arms_st, "process": lab[proc],
               "delta": r"\Delta=\ln(|V_{\rm pred}|/|V_{\rm true}|)", "legend": "upper left",
               "room": proc == "uugg"}, base)
        for i, (xl, x) in enumerate(kin_vars(proc, g, np.arange(R.size))):
            e = kin_edges(x, nb)
            recs = [{"arm": a, "edges": e.tolist(), "pred": np.histogram(x[rw], e, weights=np.abs(pr))[0].tolist(),
                     "truth": np.histogram(x[rw], e, weights=np.abs(tr))[0].tolist()} for a, (pr, tr, rw) in ev.items()]
            base = os.path.join(OUT, f"kin{i}_{proc}_D{Dmax[proc]}")
            _draw({"kind": "truepred", "out": base, "records": recs, "arms": arms_st, "process": lab[proc],
                   # a distribution falling to the right keeps its upper right free: the legend there, the process lower left
                   **({"legend": "upper right", "process_loc": "lower left", "legend_pt": "min"} if (proc, i) in (("gghh", 0), ("uugg", 0), ("uugg", 1)) else {"legend": "upper left"}),
                   "xlabel": xl, "ylabel": r"$\Sigma=\sum_{\rm bin}|V|$",
                   "ratio_label": r"$\Sigma_{\rm pred}/\Sigma_{\rm true}$", "ratio": "bulk", "room": True}, base)
        lnr_m = {a: float(np.median(np.abs(v))) for a, v in lnr.items()}
        print("DK " + json.dumps({"process": proc, "D": Dmax[proc], "pooled_med_abs_ln": lnr_m}))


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
                    x = D * DODGE[arm]
                elif D == Dmax[proc]:
                    x = _centre(st) * DODGE[arm]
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
        _draw(spec, spec["out"])


def _draw(spec, base):
    import subprocess
    json.dump(spec, open(base + ".spec.json", "w"))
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
        transfer()
    elif sys.argv[1:2] == ["hard"]:
        hard()
    elif sys.argv[1:2] == ["perevent"]:
        perevent()
    elif sys.argv[1:2] == ["deltakin"]:
        deltakin()
    else:
        sys.exit(__doc__)
