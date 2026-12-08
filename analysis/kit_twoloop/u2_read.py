"""Training on V2/B - U2 against V2/B (plan kit_twoloop_data steps 12/13): the scrU2 arm against the scratch arm, per
KIT two-loop target, D_train and seed, read on the same bulk_test events (pred = T_pred + U2, added back by eval_delta).

    python analysis/kit_twoloop/u2_read.py collect <zz_delta dir> ...   # on the site (site run --job): one U2READ line each
    python3 analysis/kit_twoloop/u2_read.py compare ggtt qqtt           # local: paired x, verdict, figure from OUT/u2/*.jsonl

collect prints med|ln|, MSE(ln), wrong-sign share (scratch_read.measure) and truth_sha, a hash of the run's true values
in event order, so both arms are checked to be scored on the same events and the same quantity. Values are KIT's
(D808/D809): they live only in the gitignored OUT/u2/ and on screen.
Paired x = ln(med_scrU2 / med_scr) per (D, seed); verdict per target by the design: mean x below -2 SE is yes, |mean x|
<= 2 SE level, above 2 SE worse (SE = std(x, ddof=1)/sqrt(n)).
"""
import glob, hashlib, json, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scratch_read import OUT, PROC, YLAB, _draw, measure   # noqa: E402

U2OUT = os.path.join(OUT, "u2")
ARMS = {"scr": {"label": r"trained on $V_2/B$", "color": "grey", "marker": "o", "key": True},
        "scrU2": {"label": r"trained on $V_2/B-U_2$", "color": "blue", "marker": "s", "key": True}}
NAME = re.compile(r"ho2_(scr|scrU2)_(\w+?)_n(\d+)(?:_perm)?__trial_\d+(?:_rerun(4[34]))?$")


def collect(dirs):
    for d in dirs:
        p = np.load(os.path.join(d, "preds_test.npz"))
        t = np.ravel(p["raw_truth"]).astype(np.float32)
        print("U2READ " + json.dumps({"dir": os.path.basename(d.rstrip("/")), **measure(p["raw_pred"], p["raw_truth"]),
                                      "truth_sha": hashlib.sha1(t.tobytes()).hexdigest()[:12]}))


def cells():
    """{(proc, arm, D, seed): record} from every U2READ line under U2OUT."""
    C = {}
    for f in sorted(glob.glob(os.path.join(U2OUT, "*.jsonl"))):
        for ln in open(f):
            if not ln.startswith("U2READ "):
                continue
            r = json.loads(ln.split(" ", 1)[1])
            arm, proc, D, seed = NAME.match(r["dir"]).groups()
            C[(proc, arm, int(D), int(seed or 42))] = r
    return C


def paired(C, proc, key="med_abs_ln"):
    """[(D, seed, x)] over the (D, seed) pairs both arms hold, asserting both scored the same truth."""
    out = []
    for (p, arm, D, s), r in sorted(C.items()):
        if p != proc or arm != "scrU2" or (p, "scr", D, s) not in C:
            continue
        c = C[(p, "scr", D, s)]
        assert r["truth_sha"] == c["truth_sha"], f"{proc} D={D} seed={s}: the arms scored different truths"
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
            "xlabel": r"$D_{\rm train}$", "sharey": False, "ncols": 2, "legend_panel": 0, "legend": "upper right",
            "panel_loc": "lower left", "arms": ARMS, "panels": [{"label": lab[p], "ylabel": YLAB[key]} for p in procs]}
    _draw(spec, base, caption(procs, facts, key))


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
            f"spans the smallest to the largest seed; same rows, steps and search space in both arms; seed 42 of "
            f"\"trained on V_2/B\" ran with TF32 on, every other run with it off. Each panel has its own y range. "
            f"Legend: \"trained on V_2/B\" = from scratch on the two-loop target over the Born; \"trained on "
            f"V_2/B-U_2\" = from scratch on it minus U_2, the closed-form two-loop threshold logarithms of the t t~ "
            f"finite remainder (loop_factor.u2_tt).")


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2:])
    elif sys.argv[1:2] == ["compare"]:
        compare(sys.argv[2:] or ["ggtt", "qqtt"])
        compare(sys.argv[2:] or ["ggtt", "qqtt"], "mse_ln")
    else:
        sys.exit(__doc__)
