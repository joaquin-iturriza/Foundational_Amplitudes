"""Training on V2/B - U2 against V2/B (plan kit_twoloop_data steps 12/13): the scrU2 arm against the scratch arm, per
KIT two-loop target, D_train and seed, read on the same bulk_test events (pred = T_pred + U2, added back by eval_delta).

    python analysis/kit_twoloop/u2_read.py collect <zz_delta dir> ...   # on the site (site run --job): one U2READ line each
    python3 analysis/kit_twoloop/u2_read.py compare ggtt qqtt           # local: paired x, verdict, figure from OUT/u2/*.jsonl
    python3 analysis/kit_twoloop/u2_read.py hard ggtt qqtt              # per hard_test stratum: paired x, figure at the largest D
    python analysis/kit_twoloop/u2_read.py same <dir a> <dir b> ...     # on the site: do two arms' truths match, and how far
(hard reads: scratch_read.py collect_hard lines, scrU2 in OUT/u2/hard.jsonl, scratch in OUT/hard/hard.jsonl)

collect prints med|ln|, MSE(ln), wrong-sign share (scratch_read.measure) with the scored pool rows and the per-event truth
(scratch_read.truth_blob), so compare and hard check both arms event by event (truth_match: same rows, every truth
within TRUTH_TOL). Values are KIT's
(D808/D809): they live only in the gitignored OUT/u2/ and on screen.
Paired x = ln(med_scrU2 / med_scr) per (D, seed); verdict per target by the design: mean x below -2 SE is yes, |mean x|
<= 2 SE level, above 2 SE worse (SE = std(x, ddof=1)/sqrt(n)).
"""
import glob, hashlib, json, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scratch_read import same_truth, one_truth_kind, HARD, HARD_PLAIN, OUT, PROC, ROOT, YLAB, _centre, _draw, measure, truth_blob   # noqa: E402

U2OUT = os.path.join(OUT, "u2")
ARMS = {"scr": {"label": r"trained on $V_2/B$", "color": "grey", "marker": "o", "key": True},
        "scrU2": {"label": r"trained on $V_2/B-U_2$", "color": "blue", "marker": "s", "key": True}}
# u u~ g g's scratch reruns are named _reruns43b/_reruns44b (scratch_read.py:100), the rest _rerun43/_rerun44
NAME = re.compile(r"ho2_(scr|scrU2|ftTU2|ftTLU2|ftTLLU2|ftTU2p43)_(\w+?)_n(\d+)(?:_perm)?__trial_(\d+)(?:_reruns?(4[34])b?)?$")
# the fine-tunes on V_2/B - U_2 (step 21): one run per seed, its trial number the seed (runs/ho2_ftTU2_ggtt_n316/trial_0043)
FT_ARMS = {"scrU2": {"label": r"from scratch", "color": "grey", "marker": "o", "key": True},
           "ftTU2": {"label": "fine-tuned, tree parent", "color": "blue", "marker": "s", "key": True},
           "ftTLLU2": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^", "key": True}}
# ftTU2p43 (the seed-43 tree parent) is read by no figure: D922 'we pretrain once and that's it'
FT_HIDDEN = {"ftTLU2"}   # scratch_read.HIDDEN: the tree + one-loop parent is out of every two-loop figure (Joaquin 2026-12-07)


def collect(dirs):
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        t = np.ravel(p["raw_truth"])
        print("U2READ " + json.dumps({"dir": os.path.basename(d.rstrip("/")), **measure(p["raw_pred"], p["raw_truth"]),
                                      "rows_sha": hashlib.sha1(np.sort(np.ravel(p["pool_row"])).tobytes()).hexdigest()[:12],
                                      "truth_med": float(np.median(np.abs(t))), **truth_blob(p)}))


def same(a, b, pool=None):
    """Why two arms' raw truths differ: the same pool rows in the same order, and how far the truths are apart, aligned
    by pool row (relative difference; no KIT value printed); pool (a V/B pool with its .born.npy): each arm against the
    pool's own V/B, so which arm is off is read, not guessed."""
    pa, pb = np.load(os.path.join(a, "preds_test.npz")), np.load(os.path.join(b, "preds_test.npz"))
    ra, rb = np.ravel(pa["pool_row"]), np.ravel(pb["pool_row"])
    ta, tb = np.ravel(pa["raw_truth"]), np.ravel(pb["raw_truth"])
    out = {"a": os.path.basename(a.rstrip("/")), "b": os.path.basename(b.rstrip("/")), "dtype": [str(ta.dtype), str(tb.dtype)],
           "n": [len(ra), len(rb)], "same_order": bool(len(ra) == len(rb) and (ra == rb).all()),
           "same_rows": bool(np.array_equal(np.sort(ra), np.sort(rb)))}
    if out["same_rows"]:
        d = np.abs(ta[np.argsort(ra)] / tb[np.argsort(rb)] - 1)
        out.update(rel_max=float(d.max()), rel_med=float(np.median(d)), n_above_1e4=int((d > 1e-4).sum()),
                   exact=int((d == 0).sum()))
        off = d > 1e-4
        if off.any():   # where the truths part: sign flips, and |truth| against the U2 offset (a ratio, no KIT value)
            out["off_sign_flip"] = float((np.sign(ta[np.argsort(ra)]) != np.sign(tb[np.argsort(rb)]))[off].mean())
            for p, r in ((pa, ra), (pb, rb)):
                if "offset" in p.files:
                    q = np.abs(tb[np.argsort(rb)]) / np.abs(np.ravel(p["offset"])[np.argsort(r)])
                    out.update(t_over_O_med_off=float(np.median(q[off])), t_over_O_med_all=float(np.median(q)))
    if pool:
        vb = np.load(pool)[:, -1].astype(np.float64) / np.load(pool[:-len(".npy")] + ".born.npy").reshape(-1)
        for k, t, r in (("a", ta, ra), ("b", tb, rb)):
            e = np.abs(t / vb[r] - 1)
            out[f"{k}_vs_pool"] = {"rel_max": float(e.max()), "n_above_1e6": int((e > 1e-6).sum()),
                                   "pool_dtype": str(np.load(pool, mmap_mode="r").dtype)}
    print("SAME " + json.dumps(out))


TRUTH_TOL = 1e-6   # per-event |t_a/t_b - 1| of two arms' scored truths (float64 exact truth: ~1e-13 measured)


def _unz(b, dt):
    import base64, zlib
    return np.frombuffer(zlib.decompress(base64.b64decode(b)), dtype=dt)


def truth_match(r, c, where):
    """Assert two arms scored the same events with the same truth, event by event: equal pool rows and every
    |t_r/t_c - 1| <= TRUTH_TOL. A median check misses a few thousand events off (the scratch arm's float32 rebuild:
    660-1003 of the u u~ g g test events, up to x300, with the median unchanged)."""
    assert "truth_z" in r and "truth_z" in c, f"{where}: a line without per-event truth (re-collect it)"
    one_truth_kind([r.get("truth_kind"), c.get("truth_kind")], where)
    assert np.array_equal(_unz(r["rows_z"], "<i8"), _unz(c["rows_z"], "<i8")), f"{where}: the arms scored different events"
    d = np.abs(_unz(r["truth_z"], "<f8") / _unz(c["truth_z"], "<f8") - 1)
    assert d.max() <= TRUTH_TOL, (f"{where}: the arms scored different truths on {int((d > TRUTH_TOL).sum())} of "
                                  f"{d.size} events (max relative difference {d.max():.3g})")


def cells(files=None, tag="U2READ", field=None, arms=("scr", "scrU2"), one_kind=True):
    """{(proc, arm, D, seed): record} from the <tag> lines of files (default every OUT/u2/*.jsonl) of the named arms;
    field: that key of each record (HARDREAD: "strata", {stratum: record})."""
    C, kinds = {}, []
    for f in files or sorted(glob.glob(os.path.join(U2OUT, "*.jsonl"))):
        for ln in open(f):
            if not ln.startswith(tag + " "):
                continue
            r = json.loads(ln.split(" ", 1)[1])
            m = NAME.match(r["dir"])
            if m and m.group(1) in arms:
                arm, proc, D, trial, seed = m.groups()
                seed = int(trial) if arm.startswith("ft") else int(seed or 42)
                C[(proc, arm, int(D), seed)] = r[field] if field else r
                kinds.append(r.get("truth_kind"))
    if one_kind:
        one_truth_kind(kinds, tag)   # every arm compared on one truth
    return C


# step 33 (D920): the fine-tunes searched on V_2/B - U_2 (kept trial = seed 42, its _reruns43/_reruns44) against step 29's
# arm K of scrU2 (the scrU2 search's kept trial rerun at seeds 42-44 with the D907 per-seed draw, _rerunkbs<seed>)
SRCH = re.compile(r"ho2_(scrU2|ftTU2srch|ftTLLU2srch)_(\w+?)_n(\d+)(?:_perm)?__trial_\d+(?:_rerun(kb)?s(4[234]))?$")
SRCHOUT = os.path.join(U2OUT, "srch")   # their reads: bulk.jsonl (U2READ), hard.jsonl (HARDREAD), arms and control in each


def srch_cells(files, tag):
    """{(proc, arm, D, seed): record} of step 33, the searched arms under the step-22 arm names (ftTU2, ftTLLU2) so the
    figures keep one arm set; scrU2 only from its K reruns, a searched arm only from its kept trial and seed reruns
    (the collect reads no other trial). Every read on one truth kind."""
    C, kinds = {}, []
    for f in files:
        for ln in open(f):
            if not ln.startswith(tag + " "):
                continue
            r = json.loads(ln.split(" ", 1)[1])
            m = SRCH.match(r["dir"])
            if not m or (m[1] == "scrU2") != bool(m[4]):
                continue
            C[(m[2], m[1].replace("srch", ""), int(m[3]), int(m[5] or 42))] = r
            kinds.append(r.get("truth_kind"))
    one_truth_kind(kinds, tag)
    return C


TOL = same_truth.__defaults__[0]   # scratch_read.same_truth's relative tolerance on two truths of one event
FTOUT = os.path.join(U2OUT, "ft")   # step 22's reads: the fine-tunes (bulk, hard) and scrU2's exact-truth re-reads (ctrl, hard_ctrl)


def ft_cells(files, tag):
    """cells() of the fine-tune arms and scrU2 from files; a scrU2 read without a truth kind (the exact-truth re-reads
    of e30cdc839, written before the key) counts as exact only when its truth equals, event by event within same_truth's tolerance, an
    exact fine-tune read of the same D_train and seed (as scratch_read.deltakin), else it is refused."""
    C = cells(files, tag, arms=("scrU2", *FT_ARMS, *FT_HIDDEN), one_kind=False)
    for (p, a, D, s), r in C.items():
        if r.get("truth_kind") == "exact":
            continue
        ref = next((C[k] for k in C if k[0] == p and k[2] == D and k[3] == s and C[k].get("truth_kind") == "exact"), None)
        assert ref is not None, f"{p} {a} D={D} seed={s}: a read on the rebuilt truth with no exact read to check it against"
        assert np.array_equal(_unz(r["rows_z"], "<i8"), _unz(ref["rows_z"], "<i8")), f"{p} {a} D={D} seed={s}: other events"
        d = np.abs(_unz(r["truth_z"], "<f8") / _unz(ref["truth_z"], "<f8") - 1)
        assert d.max() <= TOL, f"{p} {a} D={D} seed={s}: truth off the exact one by {d.max():.3g}: re-read it (eval_delta)"
        r["truth_kind"] = "exact"
    one_truth_kind([r.get("truth_kind") for r in C.values()], tag)
    return C


def paired(C, proc, key="med_abs_ln", arm="scrU2", ref="scr"):
    """[(D, seed, x)], x = ln(arm / ref) over the (D, seed) pairs both arms hold, asserting both scored the same truth."""
    out = []
    for (p, a, D, s), r in sorted(C.items()):
        if p != proc or a != arm or (p, ref, D, s) not in C:
            continue
        c = C[(p, ref, D, s)]
        truth_match(r, c, f"{proc} {arm} D={D} seed={s}")   # same events, same truth, event by event
        out.append((D, s, float(np.log(r[key] / c[key]))))
    return out


def verdict(xs):
    x = np.array(xs)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return m, se, "yes" if m < -2 * se else ("worse" if m > 2 * se else "level")


def compare(procs, key="med_abs_ln"):
    C = cells()
    recs, facts = [], {}
    for i, proc in enumerate(procs):
        xs = paired(C, proc, key)
        m, se, v = verdict([x for _, _, x in xs])
        print("PAIRED " + json.dumps({"process": proc, "key": key, "n_pairs": len(xs), "mean_x": m, "se": se,
                                      "verdict": v, "x": xs}))
        for arm in ARMS:
            for D in sorted({D for (p, a, D, _) in C if p == proc and a == arm}):
                y = np.array([C[k][key] for k in C if k[:3] == (proc, arm, D)])
                med = float(np.median(y))
                recs.append({"panel": i, "arm": arm, "x": D, "y": med, "yerr": [med - y.min(), y.max() - med]})
        ks = [k for k in C if k[0] == proc]
        facts[proc] = {"D": sorted({k[2] for k in ks}), "seeds": sorted({k[3] for k in ks}),
                       "n": sorted({C[k]["n"] for k in ks}), "pairs": len(xs)}
    lab = dict(PROC)
    base = os.path.join(U2OUT, f"u2_{key}_D_{'_'.join(procs)}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "sharey": False, "ncols": min(2, len(procs)), "legend_panel": 0, "legend": "upper right",
            "panel_loc": "lower left", "arms": ARMS, "panels": [{"label": lab[p], "ylabel": YLAB[key]} for p in procs]}
    _draw(spec, base, caption(procs, facts, key))


def hard(procs, R=None, base=None, runs=None):
    """runs: the caption's sentence on how the runs were trained (default: the 8-trial search's best trial, its own batch);
    R, base: another run set's reads {(process, arm, D, seed): HARDREAD line} and figure path (fixed_batch_read.u2_b2_hard)."""
    if R is None:
        R = cells([os.path.join(OUT, "hard", "hard.jsonl"), *sorted(glob.glob(os.path.join(U2OUT, "hard*.jsonl")))], "HARDREAD")
    for (p, a, D, s), r in R.items():   # every scrU2 hard read against its scratch twin, event by event
        if a == "scrU2" and p in procs and (p, "scr", D, s) in R:
            truth_match(r, R[(p, "scr", D, s)], f"hard {p} D={D} seed={s}")
    C = {k: r["strata"] for k, r in R.items()}
    recs, facts = [], {}
    pans = [h for h in HARD if h[0] in procs]   # (process, stratum prefix, x label): t t~ one panel, u u~ g g four
    for proc in procs:
        Ds = sorted({k[2] for k in C if k[0] == proc and k[1] == "scrU2"})
        sts = sorted({st for k, v in C.items() if k[0] == proc and k[1] == "scrU2" for st in v})
        for st in sts:
            xs = [float(np.log(C[(proc, "scrU2", D, s)][st]["med_abs_ln"] / C[(proc, "scr", D, s)][st]["med_abs_ln"]))
                  for D in Ds for s in (42, 43, 44) if (proc, "scr", D, s) in C and (proc, "scrU2", D, s) in C]
            m, se, v = verdict(xs)
            print("HPAIRED " + json.dumps({"process": proc, "stratum": st, "n_pairs": len(xs), "mean_x": m, "se": se,
                                           "reading": v}))
            for arm in ARMS:
                y = np.array([C[(proc, arm, Ds[-1], s)][st]["med_abs_ln"] for s in (42, 43, 44)
                              if (proc, arm, Ds[-1], s) in C])
                assert y.size == 3, (proc, arm, st, y.size)   # mean and std need all three seeds
                m, sd = float(y.mean()), float(y.std(ddof=1))   # his D254 (error bars, not per-seed markers) and 2026-12-21 "Why show the seeds like that instead of a result with an error bar?"
                i = next(j for j, (q, pre, _) in enumerate(pans) if q == proc and st.startswith(pre))
                recs.append({"panel": i, "arm": arm, "x": _centre(st), "y": m, "yerr": [sd, sd]})
        n = {st: C[(proc, "scrU2", Ds[-1], 42)][st]["n"] for st in sts}
        facts[proc] = {"D": Ds[-1], "strata": n}
    lab = dict(PROC)
    base = base or os.path.join(U2OUT, f"u2_hard_{'_'.join(procs)}")
    spec = {"kind": "panels", "out": base, "records": recs, "xscale": "log", "yscale": "log", "ncols": 2,
            "legend": "upper left", "legend_panel": 0, "ylabel": YLAB["med_abs_ln"], "panel_loc": "lower right",
            "arms": {a: dict(st, line="") for a, st in ARMS.items()},
            "panels": [{"label": lab[p], "xlabel": xl} for p, _, xl in pans]}
    per = "; ".join(f"{PLAIN[p]} at D_train = {f['D']}: " + ", ".join(f"{st} ({k} points)" for st, k in f["strata"].items())
                    for p, f in facts.items())
    _draw(spec, base, "med_i|ln(|M|^2_pred,i/|M|^2_true,i)| over each of KIT's hard_test strata, not the bulk test set, "
          "against the stratum's singular variable at the largest D_train, panels row by row: " + "; ".join(
              f"{PLAIN[p]} against {HARD_PLAIN[pre]}" for p, pre, _ in pans) + " (" + per + "). Each stratum "
          "sits at the geometric centre of its bin (or its one value); every stratum lies outside the training "
          "rows. Each marker is the mean over seeds 42, 43, 44 " + (runs or "of the 8-trial search's best hyperparameters") + ", its bar "
          "the seeds' standard deviation. |M|^2 is KIT's two-loop target V_2 (its ratio V_2/B times the Born B); both arms are "
          "scored on it, the V_2/B - U_2 arm with U_2 added back. " + legend(procs))


def ft(proc, key="med_abs_ln", srch=False):
    """Step 22: the fine-tunes on V_2/B - U_2 against from scratch on it (scrU2), per parent, D_train and seed, on the
    same bulk_test events: PAIRED per arm (x = ln(arm / scrU2), verdict as compare), figure OUT/u2/u2ft_<key>_D_<proc>.
    srch (step 33, D920): the fine-tunes searched on V_2/B - U_2 against step 29's scrU2 arm K (srch_cells), read (a)
    over seeds 42-44 and (b) over seeds 43-44 alone (no selection on either side), figure in OUT/u2/srch."""
    allarms = ("scrU2", *FT_ARMS, *([] if srch else FT_HIDDEN))
    C = (srch_cells([os.path.join(SRCHOUT, "bulk.jsonl")], "U2READ") if srch else
         ft_cells([os.path.join(FTOUT, "bulk.jsonl"), os.path.join(FTOUT, "ctrl.jsonl")], "U2READ"))
    recs, xs_all = [], {}
    for arm in [a for a in allarms if a != "scrU2"]:
        xs = paired(C, proc, key, arm, "scrU2")
        if xs:
            m, se, v = verdict([x for _, _, x in xs])
            xs_all[arm] = xs
            print("PAIRED " + json.dumps({"process": proc, "arm": arm, "key": key, "n_pairs": len(xs), "mean_x": m,
                                          "se": se, "verdict": v, "x": xs}))
            xb = [x for _, s, x in xs if s != 42]
            if srch and len(xb) > 1:   # read (b): the seeds no search selected, on either side
                mb, seb, vb = verdict(xb)
                print("PAIRED_B " + json.dumps({"process": proc, "arm": arm, "key": key, "n_pairs": len(xb),
                                                "mean_x": mb, "se": seb, "verdict": vb}))
    for arm in FT_ARMS:
        for D in sorted({D for (p, a, D, _) in C if p == proc and a == arm}):
            y = np.array([C[k][key] for k in C if k[:3] == (proc, arm, D)])
            med = float(np.median(y))
            recs.append({"panel": 0, "arm": arm, "x": D, "y": med, "yerr": [med - y.min(), y.max() - med]})
    ks = [k for k in C if k[0] == proc and k[1] in FT_ARMS]
    facts = {"D": sorted({k[2] for k in ks}), "seeds": sorted({k[3] for k in ks}), "n": sorted({C[k]["n"] for k in ks})}
    assert len(facts["n"]) == 1, f"{proc}: arms scored different event counts {facts['n']}"
    import yaml
    tr = {yaml.safe_load(open(g))["n_trials"] for a in ("scrU2", *(("ftTU2srch", "ftTLLU2srch") if srch else ("ftT", "ftTLL")))
          for D in facts["D"]
          for g in glob.glob(os.path.join(ROOT, "sweep",
                                          f"sweep_config_ho2_{a}_{proc}_n{D}*.yaml"))}
    assert len(tr) == 1, f"searches of different sizes: {tr}"
    facts["trials"] = tr.pop()
    base = os.path.join(SRCHOUT if srch else FTOUT, f"u2ft_{key}_D_{proc}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "ylabel": YLAB[key], "ncols": 1, "legend_panel": 0, "legend": "upper right",
            "panel_loc": "lower left", "arms": {a: st for a, st in FT_ARMS.items() if any(r["arm"] == a for r in recs)},
            "panels": [{"label": dict(PROC)[proc]}]}
    _draw(spec, base, caption_ft(proc, facts, key, srch))
    return xs_all


def ft_hard(proc):
    """Step 22 on KIT's hard_test strata: HPAIRED per fine-tune arm and stratum against scrU2 (x = ln(arm / scrU2) of
    the stratum's med|ln| over every (D, seed) pair, same truth event by event); figure at the largest D_train."""
    allarms = ("scrU2", *FT_ARMS, *FT_HIDDEN)
    R = ft_cells([os.path.join(FTOUT, "hard.jsonl"), os.path.join(FTOUT, "hard_ctrl.jsonl")], "HARDREAD")
    for (p, a, D, s), r in R.items():
        if p == proc and a != "scrU2" and (p, "scrU2", D, s) in R:
            truth_match(r, R[(p, "scrU2", D, s)], f"hard {p} {a} D={D} seed={s}")
    C = {k: r["strata"] for k, r in R.items() if k[0] == proc}
    Ds = sorted({k[2] for k in C if k[1] != "scrU2"})
    sts = sorted({st for k, v in C.items() if k[1] != "scrU2" for st in v})
    recs = []
    for st in sts:
        for arm in [a for a in allarms if a != "scrU2"]:
            xs = [float(np.log(C[(proc, arm, D, s)][st]["med_abs_ln"] / C[(proc, "scrU2", D, s)][st]["med_abs_ln"]))
                  for D in Ds for s in (42, 43, 44) if (proc, arm, D, s) in C and (proc, "scrU2", D, s) in C]
            if xs:
                m, se, v = verdict(xs)
                print("HPAIRED " + json.dumps({"process": proc, "arm": arm, "stratum": st, "n_pairs": len(xs),
                                               "mean_x": m, "se": se, "reading": v}))
        for arm in FT_ARMS:
            y = np.array([C[(proc, arm, Ds[-1], s)][st]["med_abs_ln"] for s in (42, 43, 44) if (proc, arm, Ds[-1], s) in C])
            if y.size:
                med = float(np.median(y))
                recs.append({"panel": 0, "arm": arm, "x": _centre(st), "y": med, "yerr": [med - y.min(), y.max() - med]})
    n = {st: C[(proc, "scrU2", Ds[-1], 42)][st]["n"] for st in sts}
    pan = next(xl for q, _, xl in HARD if q == proc)
    base = os.path.join(FTOUT, f"u2ft_hard_{proc}")
    spec = {"kind": "panels", "out": base, "records": recs, "xscale": "log", "yscale": "log", "ncols": 1,
            "legend": "upper left", "legend_panel": 0, "ylabel": YLAB["med_abs_ln"], "panel_loc": "lower right",
            "arms": {a: dict(st, line="") for a, st in FT_ARMS.items() if any(r["arm"] == a for r in recs)},
            "panels": [{"label": dict(PROC)[proc], "xlabel": pan}]}
    _draw(spec, base, "med_i|ln(|M|^2_pred,i/|M|^2_true,i)| over each of KIT's hard_test strata, not the bulk test set, "
          f"against {HARD_PLAIN['']} for {PLAIN[proc]} at the largest D_train = {Ds[-1]} (" +
          ", ".join(f"{st} ({k} points)" for st, k in n.items()) + "). Each stratum sits at the geometric centre of its "
          "bin (or its one value); every stratum lies outside the training rows. Each marker is the median over seeds "
          "42, 43, 44, its bar the seeds' [min, max]; every arm is trained on V_2/B - U_2 and scored on KIT's two-loop "
          "target V_2 with U_2 added back. " + legend_ft(proc))


def legend_ft(proc):
    import scratch_read as S
    return (S.legend_text().replace('"from scratch" = trained on the target\'s two-loop rows only',
                                    '"from scratch" = trained on the target\'s two-loop rows only (every arm here trains on V_2/B - U_2)') +
            ' Every fine-tuned arm starts from one pretraining (seed 42) of its parent. U_2 is ' + U2_TEXT["uugg" if proc == "uugg" else "tt"] + ".")


SRCH_TEXT = ("from scratch at the best trial of its own {t}-trial search on V_2/B - U_2, rerun at each seed with that "
             "seed's training rows; each fine-tuned arm at the best trial of its own {t}-trial search of learning rate and "
             "batch on V_2/B - U_2 (seed 42), rerun at seeds 43 and 44 with their training rows; at each D_train and seed "
             "every arm trains on the same rows")


def caption_ft(proc, f, key, srch=False):
    return (f"{MEAS[key]} on KIT's two-loop bulk test events ({f['n'][0]} per run) against D_train, the number of "
            f"two-loop training events ({', '.join(map(str, f['D']))}), {PLAIN[proc]}. |M|^2 is KIT's two-loop target "
            f"V_2 (its ratio V_2/B times the Born B); every arm is trained on V_2/B - U_2 and scored with U_2 added back "
            f"to its prediction. Each point is the median over seeds {', '.join(map(str, f['seeds']))}, its bar the "
            f"smallest to the largest seed: " + (SRCH_TEXT.format(t=f['trials']) if srch else
            f"from scratch at the best trial of its own {f['trials']}-trial search on "
            f"V_2/B - U_2, each fine-tuned arm at the learning rate and batch of the same arm's best trial in its "
            f"{f['trials']}-trial search on V_2/B (no search on V_2/B - U_2)") + "; each arm's "
            f"points joined by a line. " + legend_ft(proc))


PLAIN = {"ggtt": "g g -> t t~", "qqtt": "q q~ -> t t~", "uugg": "e+e- -> u u~ g g (leading colour)"}
MEAS = {"med_abs_ln": "med_i|ln(|M|^2_pred,i/|M|^2_true,i)|",
        "mse_ln": "MSE(ln|M|^2) = mean_i ln^2(|M|^2_pred,i/|M|^2_true,i)"}


def caption(procs, facts, key):
    per = "; ".join(f"{PLAIN[p]}: D_train {', '.join(map(str, f['D']))}, {'/'.join(map(str, f['n']))} test events "
                    f"per run" for p, f in facts.items())
    seeds = sorted({s for f in facts.values() for s in f["seeds"]})
    return (f"{MEAS[key]} on KIT's two-loop bulk test events against D_train, the number of two-loop training events, "
            f"one panel per process ({per}). |M|^2 is KIT's two-loop target V_2 (its ratio V_2/B times the Born B); "
            f"both arms are scored on V_2/B, the V_2/B - U_2 arm with U_2 added back to its prediction. Each point is "
            f"the median over seeds {', '.join(map(str, seeds))} of the 8-trial search's best hyperparameters, the bar "
            f"spans the smallest to the largest seed; same rows, steps and search space in both arms. "
            + "Each panel has its own y range. " + legend(procs))   # no TF32 mention (D885)


U2_TEXT = {"tt": "the closed-form two-loop threshold logarithms of the t t~ finite remainder",
           "uugg": "H_1^2/2 (H_1 the one-loop hard function) plus the leading-colour (LC) soft and collinear two-loop "
                   "logarithms; for u u~ g g V_2/B is KIT's two-loop hard function H_2"}


def legend(procs):
    return ("Legend: \"trained on V_2/B\" = from scratch on the two-loop target over the Born; \"trained on V_2/B-U_2\" "
            "= from scratch on it minus U_2, " + "; ".join(U2_TEXT[k] for k in dict.fromkeys("uugg" if p == "uugg" else "tt"
                                                                                    for p in procs)) + ".")


def largest(procs):
    """({(process, arm): {seed: eval dir}}, {process: D}) at each target's largest D_train, both arms, from the
    U2READ lines (the delta and kinematic figures of the design)."""
    C = cells()
    Dmax = {p: max(D for (q, _, D, _) in C if q == p) for p in procs}
    L = {}
    for (p, arm, D, s), r in C.items():
        if p in Dmax and D == Dmax[p]:
            L.setdefault((p, arm), {})[s] = r["dir"]
    return L, Dmax


def deltakin(procs):
    """Delta histograms and true-against-predicted kinematic distributions at the largest D_train, from scratch on
    V_2/B against on V_2/B - U_2 (scratch_read.deltakin on this arm set): per-event reads fetched from Jean Zay into
    OUT/u2/perevent.npz by `perevent` (a CPU job: call again to read), figures OUT/u2_delta_*, OUT/u2_kin*_*."""
    import scratch_read as S
    L, Dmax = largest(procs)
    stem = dict(S.STEM)
    for p in procs:   # one target a call: each caption's legend defines only its own U_2
        S.STEM = {p: stem[p]}
        S.deltakin(L, Dmax, os.path.join(U2OUT, "perevent.npz"), ARMS, prefix="u2/u2_", legend=legend([p]), change="")


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2:])
    elif sys.argv[1:2] == ["same"]:
        args = sys.argv[2:]
        pool = args.pop(args.index("--pool") + 1) if "--pool" in args else None
        args = [x for x in args if x != "--pool"]
        for a, b in zip(args[::2], args[1::2]):
            same(a, b, pool)
    elif sys.argv[1:2] == ["compare"]:
        compare(sys.argv[2:] or ["ggtt", "qqtt"])
        compare(sys.argv[2:] or ["ggtt", "qqtt"], "mse_ln")
    elif sys.argv[1:2] == ["hard"]:
        hard(sys.argv[2:] or ["ggtt", "qqtt"])
    elif sys.argv[1:2] == ["ft"]:
        ft("ggtt")
        ft("ggtt", "mse_ln")
        ft_hard("ggtt")
    elif sys.argv[1:2] == ["srch"]:   # step 33 (D920): the searched fine-tunes (hard strata: u2ft_hard_fig.py ggtt --srch)
        ft("ggtt", srch=True)
        ft("ggtt", "mse_ln", srch=True)
    elif sys.argv[1:2] == ["perevent"]:   # local: fetch the per-event reads of largest() (a Jean Zay CPU job)
        import scratch_read as S
        procs = [a for a in sys.argv[2:] if a != "--login"] or ["ggtt", "qqtt", "uugg"]
        S.perevent(largest(procs)[0], os.path.join(U2OUT, "perevent.npz"), job="--login" not in sys.argv)
    elif sys.argv[1:2] == ["deltakin"]:
        deltakin(sys.argv[2:] or ["ggtt", "qqtt", "uugg"])
    else:
        sys.exit(__doc__)
