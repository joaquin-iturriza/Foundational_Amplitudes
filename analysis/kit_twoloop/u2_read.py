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
from scratch_read import one_truth_kind, HARD, HARD_PLAIN, OUT, PROC, YLAB, _centre, _draw, measure, truth_blob   # noqa: E402

U2OUT = os.path.join(OUT, "u2")
ARMS = {"scr": {"label": r"trained on $V_2/B$", "color": "grey", "marker": "o", "key": True},
        "scrU2": {"label": r"trained on $V_2/B-U_2$", "color": "blue", "marker": "s", "key": True}}
# u u~ g g's scratch reruns are named _reruns43b/_reruns44b (scratch_read.py:100), the rest _rerun43/_rerun44
NAME = re.compile(r"ho2_(scr|scrU2)_(\w+?)_n(\d+)(?:_perm)?__trial_\d+(?:_reruns?(4[34])b?)?$")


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
    660-1003 of 20000 u u~ g g events, up to x300, with the median unchanged)."""
    assert "truth_z" in r and "truth_z" in c, f"{where}: a line without per-event truth (re-collect it)"
    one_truth_kind([r.get("truth_kind"), c.get("truth_kind")], where)
    assert np.array_equal(_unz(r["rows_z"], "<i8"), _unz(c["rows_z"], "<i8")), f"{where}: the arms scored different events"
    d = np.abs(_unz(r["truth_z"], "<f8") / _unz(c["truth_z"], "<f8") - 1)
    assert d.max() <= TRUTH_TOL, (f"{where}: the arms scored different truths on {int((d > TRUTH_TOL).sum())} of "
                                  f"{d.size} events (max relative difference {d.max():.3g})")


def cells(files=None, tag="U2READ", field=None):
    """{(proc, arm, D, seed): record} from the <tag> lines of files (default every OUT/u2/*.jsonl); field: that key of
    each record (HARDREAD: "strata", {stratum: record})."""
    C, kinds = {}, []
    for f in files or sorted(glob.glob(os.path.join(U2OUT, "*.jsonl"))):
        for ln in open(f):
            if not ln.startswith(tag + " "):
                continue
            r = json.loads(ln.split(" ", 1)[1])
            m = NAME.match(r["dir"])
            if m:
                arm, proc, D, seed = m.groups()
                C[(proc, arm, int(D), int(seed or 42))] = r[field] if field else r
                kinds.append(r.get("truth_kind"))
    one_truth_kind(kinds, tag)   # every arm compared on one truth
    return C


def paired(C, proc, key="med_abs_ln"):
    """[(D, seed, x)] over the (D, seed) pairs both arms hold, asserting both scored the same truth."""
    out = []
    for (p, arm, D, s), r in sorted(C.items()):
        if p != proc or arm != "scrU2" or (p, "scr", D, s) not in C:
            continue
        c = C[(p, "scr", D, s)]
        truth_match(r, c, f"{proc} D={D} seed={s}")   # same events, same truth, event by event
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


def hard(procs):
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
                med = float(np.median(y))
                i = next(j for j, (q, pre, _) in enumerate(pans) if q == proc and st.startswith(pre))
                recs.append({"panel": i, "arm": arm, "x": _centre(st), "y": med, "yerr": [med - y.min(), y.max() - med]})
        n = {st: C[(proc, "scrU2", Ds[-1], 42)][st]["n"] for st in sts}
        facts[proc] = {"D": Ds[-1], "strata": n}
    lab = dict(PROC)
    base = os.path.join(U2OUT, f"u2_hard_{'_'.join(procs)}")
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
          "rows. Each marker is the median over seeds 42, 43, 44 of the 8-trial search's best hyperparameters, its bar "
          "the seeds' [min, max]. |M|^2 is KIT's two-loop target V_2 (its ratio V_2/B times the Born B); both arms are "
          "scored on it, the V_2/B - U_2 arm with U_2 added back. " + legend(procs))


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
            f"spans the smallest to the largest seed; same rows, steps and search space in both arms; "
            # the kept u u~ g g scratch searches ran on A100 with TF32 (D830); the redone t t~ ones and every later run without
            + ("seed 42 of \"trained on V_2/B\" ran with TF32 on, every other run with it off. " if "uugg" in procs
               else "every run with TF32 off. ") + "Each panel has its own y range. " + legend(procs))


U2_TEXT = {"tt": "the closed-form two-loop threshold logarithms of the t t~ finite remainder (loop_factor.u2_tt)",
           "uugg": "H_1^2/2 plus the leading-colour soft and collinear two-loop logarithms (loop_factor.u2_uugg); for "
                   "u u~ g g V_2/B is KIT's two-loop hard function H_2"}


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
    elif sys.argv[1:2] == ["perevent"]:   # local: fetch the per-event reads of largest() (a Jean Zay CPU job)
        import scratch_read as S
        procs = [a for a in sys.argv[2:] if a != "--login"] or ["ggtt", "qqtt", "uugg"]
        S.perevent(largest(procs)[0], os.path.join(U2OUT, "perevent.npz"), job="--login" not in sys.argv)
    elif sys.argv[1:2] == ["deltakin"]:
        deltakin(sys.argv[2:] or ["ggtt", "qqtt", "uugg"])
    else:
        sys.exit(__doc__)
