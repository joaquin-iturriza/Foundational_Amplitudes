"""Where fine-tuning beats training from scratch at two loops, every KIT target (Joaquin 2026-12-23, "we had seen
improvements on 2 loops from fine tune, why not here, what's happening?"): from scratch, the tree-parent and the
tree + 1- + 2-loop-parent fine-tune against D_train, each at the batch its own search kept (left) and all at the
fixed batch B2 of D904 (right). Target V_2/B - U_2 where both arms exist on it (g g -> t t~; g g -> H H has U_2 = 0),
else V_2/B, with from scratch on V_2/B - U_2 (the settled target, D963) drawn beside it: a gain over from scratch on V_2/B
alone may be the target's, not the fine-tune's. Pink, not orange: orange was the tree + one-loop parent he had taken
out (D862). Median over seeds 42-44, bar smallest to largest; a fine-tune wins where its bar lies wholly below every
from-scratch arm drawn (fixed_batch_read.verdict). No new run.

    python3 analysis/kit_twoloop/ft_gain_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixed_batch_read as fb   # noqa: E402
import scratch_read as s   # noqa: E402
import u2_read as u2   # noqa: E402

ARMS = {"scr_range": {"color": "grey", "band": True}, "u2_range": {"color": "purple", "band": True},
        "scr": {"label": "from scratch, the fine-tunes' target", "color": "grey", "marker": "o", "key": True},
        "scrU2": {"label": r"from scratch, target $V_2/B-U_2$", "color": "purple", "marker": "D", "key": True},
        "T": {"label": "fine-tuned, tree parent", "color": "blue", "marker": "s", "key": True},
        "TLL": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^", "key": True},
        "floor": {"label": "MC error of the true values", "color": "grey", "marker": "", "line": ":", "key": True}}
V, U = r"$V_2/B$", r"$V_2/B-U_2$"
PROC = {"uugg": (V, {"scr": "scr", "scrU2": "scrU2", "T": "ftT", "TLL": "ftTLL"}),
        "ggtt": (U, {"scr": "scrU2", "T": "ftTU2srch", "TLL": "ftTLLU2srch"}),
        "qqtt": (V, {"scr": "scr", "scrU2": "scrU2", "T": "ftT", "TLL": "ftTLL"}),
        "gghh": (r"$V_2/B$, $U_2=0$", {"scr": "scr", "T": "ftT", "TLL": "ftTLL"})}


MEAS = {"med_abs_ln": "Median of |ln(|M|^2_pred/|M|^2_true)|", "mse_ln": "MSE(ln|M|^2)"}
TAIL = {"med_abs_ln": " (the error on a typical event)", "mse_ln": " (dominated by the worst events)"}


def draw(key):
    recs, vals, out, pair = read(key)
    base = os.path.join(fb.FIG, f"ft_gain_two_loop_{key}")
    lab = dict(s.PROC)
    # from scratch's seed range as a band, seen behind the fine-tunes' bars; both panels of a process on one y range
    band = {"scr": "scr_range", "scrU2": "u2_range"}
    recs = [({k: v for k, v in d.items() if k != "yerr"} if d["arm"] in band else d) for d in recs] + [
        {"panel": d["panel"], "arm": band[d["arm"]], "x": d["x"], "y": d["y"], "lo": d["y"] - d["yerr"][0], "hi": d["y"] + d["yerr"][1]}
        for d in recs if d["arm"] in band]
    for i in range(len(PROC)):
        y = [v for d in recs if d["panel"] // 2 == i for e in [d.get("yerr", (0, 0))] for v in (d.get("lo", d["y"] - e[0]), d.get("hi", d["y"] + e[1]))]
        x = min(d["x"] for d in recs if d["panel"] // 2 == i)
        recs += [{"panel": 2 * i + col, "arm": "same_y", "x": x, "y": v} for col in (0, 1) for v in (min(y), max(y))]
    arms = dict(ARMS, same_y={"color": "grey", "marker": "", "line": ""})
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": arms, "ncols": 2, "sharey": False, "legend_panel": 0 if key == "mse_ln" else 2, "legend_pt": "min",
            "legend": "upper right", "panel_loc": "lower left",
            "panels": [{"label": f"{lab[p]}, {PROC[p][0]}\n{b}", "ylabel": s.YLAB[key]} for p in PROC
                       for b in ("batch: chosen for each model", "batch: same for every model")]}

    def beats(p, a, D, col, v0, ref):   # fine-tune against one from-scratch arm: "LOWER" wins, "HIGHER" loses
        return (p, ref, D, col) not in vals or fb.verdict(vals[p, a, D, col], vals[p, ref, D, col]) == v0

    def cells(col, both):   # wins over from scratch on both targets, or over the fine-tune's own target only; the factor to the lower
        t = []
        for p in PROC:
            q = []
            for a, nm in (("T", "blue"), ("TLL", "green")):
                f = []
                for D in sorted({k[2] for k in vals if k[:2] == (p, a) and k[3] == col}):
                    if beats(p, a, D, col, "LOWER", "scr") and beats(p, a, D, col, "LOWER", "scrU2") == both:
                        x = min(vals[p, c, D, col][1] for c in (("scr", "scrU2") if both else ("scr",)) if (p, c, D, col) in vals) / vals[p, a, D, col][1]
                        f.append(f"{D} ({round(100 * (1 - 1 / x))}% lower)")
                if f:
                    q.append(f"{nm} at {', '.join(f)}")
            if q:
                t.append(f"{s.PLAIN[p].replace(' (leading colour)', '')}, {' and '.join(q)}")
        return "; ".join(t) or "nowhere"

    def count(col):
        ks = [k for k in out if k[3] == col]
        w = sum(out[k] == "LOWER" and beats(*k, "LOWER", "scrU2") for k in ks)
        o = [k for k in ks if (k[0], "scrU2", k[2], col) in vals]
        return (f"{w} of {len(ks)} points win; {sum(out[k] == 'HIGHER' for k in ks)} of {len(ks)} lie wholly above the grey band, "
                f"{sum(beats(*k, 'HIGHER', 'scrU2') for k in o)} of the {len(o)} with an pink band wholly above that")

    def mean(col, v, refs):   # over all D_train and seeds, beyond two standard errors, against every (yes) or pink alone (worse)
        q = [f"{nm} in {s.PLAIN[p].replace(' (leading colour)', '')}" for p in PROC for a, nm in (("T", "blue"), ("TLL", "green"))
             if any((p, a, c, col) in pair for c in refs) and all(pair[p, a, c, col][2] == v for c in refs if (p, a, c, col) in pair)]
        return ", ".join(q) or "none"

    def side(col):
        return (f"{count(col)}. The wins, with how far the median lies below the lower from-scratch one: {cells(col, True)}. Below the grey "
                f"band but not the pink, against grey: {cells(col, False)}. Averaged over all D_train and seeds, beyond two standard "
                f"errors: better than every from-scratch model, {mean(col, 'yes', ('scr', 'scrU2'))}; worse than grey, "
                f"{mean(col, 'worse', ('scr',))}; worse than pink, {mean(col, 'worse', ('scrU2',))}.\n")
    low = {a: round(100 * (1 - vals["uugg", a, 100, 0][1] / vals["uugg", "scr", 100, 0][1])) for a in ("scrU2", "T", "TLL")}
    n = sum(k[3] == 0 for k in out)
    s._draw(spec, base, (
        "Does fine-tuning (blue, green) beat training from scratch (grey, pink) at two loops? A fine-tune wins where its "
        "whole bar lies below every from-scratch band in its panel. For e+e- -> u u~ g g at 100 events with the batch size "
        f"chosen for each model, blue is {low['T']}% and green {low['TLL']}% below grey, but so is pink, by {low['scrU2']}%, with no "
        "pretraining: it learns V_2/B - U_2 instead of V_2/B.\n"
        f"Batch size chosen for each model (left): {side(0)}"
        f"One batch size for every model (right): {side(1)}"
        f"By chance about {round(n * fb.P_CHANCE)} of {n} points would lie wholly below grey and as many above.\n"
        f"Vertical axis: {MEAS[key]} on held-out two-loop events, lower is better{TAIL[key]}. Horizontal axis: D_train, the "
        "number of two-loop training events. Grey: trained on those events only, learning what the fine-tunes learn, named in "
        "the panel. Orange: the same but learning V_2/B - U_2; not drawn for g g -> t t~, where grey already learns it, nor for "
        "g g -> H H, where U_2 is zero. No fine-tune learning V_2/B - U_2 has been run for the two processes with pink. Blue: first pretrained on 22 "
        "tree-level datasets. Green: first pretrained on those, 7 one-loop datasets (the panel's own process among them, except for g g -> H H) and the three two-loop processes other "
        "than the panel's own. Marker: median of three seeds, each with its own training draw; bar or band: lowest to highest "
        "seed. V_2/B is the two-loop finite part over the Born; U_2 its known "
        "threshold logarithms, subtracted before training and added back for scoring. LC: leading "
        "colour. Left: learning rate and batch size both from that model's own search of 8 trials. Right: the same learning "
        "rate, but one batch size per D_train for all models, the second smallest searched, so a model whose search chose "
        "another batch runs there with a learning rate not searched for it. Dotted, g g -> H H only: the error a perfect "
        "model would show, because KIT's values carry a Monte Carlo error. For e+e- -> u u~ g g, blue at 3162 and 10000 is "
        "the better of two searches, the second offering the two smallest batches only; every other point had one search. "
        f"There pink is scored on the whole test set, the others on its first half; from scratch on V_2/B scored on both "
        f"differs by at most {half_whole(key)}%."))
    return base + ".png"


def half_whole(key):
    """Largest difference (percent, over D_train) of the seed median of from scratch's u u~ g g error between the first
    half of the test set and the whole of it: its fixed-batch runs read on both (fixed_batch_read.U2B2_FULL)."""
    full = {}
    for ln in open(fb.U2B2_FULL):
        d = json.loads(ln.split(" ", 1)[1])
        full[os.path.basename(d["dir"])] = d[key]
    C, Dirs, w = fb.two_loop(key), fb.two_loop("dir"), []
    for D in sorted({c[2] for c in C["K"] if c[:2] == ("uugg", "scr")}):
        v, d = fb.at_b2(C, "uugg", "scr", D), fb.at_b2(Dirs, "uugg", "scr", D)
        w.append(abs(float(np.median([full[os.path.basename(d[x])] for x in d]) / np.median(list(v.values())) - 1)))
    print("HALF_WHOLE", key, w)
    return round(100 * max(w))


def best_val(sweep):
    st = json.load(open(os.path.join(fb.ROOT, "sweeps_local", sweep, "driver_state.json")))["trials"].values()
    return min(t["val_loss"] for t in st if isinstance(t.get("val_loss"), (int, float)))


def source(proc, arm, D):
    """The read arm behind a plotted one: the u u~ g g tree fine-tune was searched twice at D_train 3162 and 10000, and
    the search holding the trial of lowest validation loss is taken (every search's own rule, over both)."""
    a = PROC[proc][1][arm]
    if (proc, a) == ("uugg", "ftT") and D in (3162, 10000):
        a = min(("ftT", "ftTb"), key=lambda x: best_val(f"ho2_{x}_uugg_n{D}"))
        assert a == "ftTb", D   # the caption says so
    return a


def read(key="med_abs_ln"):
    C, Dirs, R = fb.two_loop(key), fb.two_loop("dir"), fb.records()
    S = {x["sweep"]: x for x in json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    own = lambda T, *c: T["K"].get(c, {})
    recs, vals, kept = [], {}, {}
    for i, (proc, (_, arms)) in enumerate(PROC.items()):
        ns, shas, nu = set(), set(), set()
        for arm, a0 in arms.items():
            for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, a0)}):
                a = source(proc, arm, D)
                x = S.get(f"ho2_{a}_{proc}_n{D}_perm") if a == "scr" and proc in s.PERM else S[f"ho2_{a}_{proc}_n{D}"]
                kept[proc, arm, D] = x["best_batch"], x["choices"][1]
                assert (proc, a, D) in C["F"] or x["best_batch"] == x["choices"][1], (proc, a, D)   # B2 is a rerun, or the kept batch
                for col, get in enumerate((own, fb.at_b2)):
                    v, d = get(C, proc, a, D), get(Dirs, proc, a, D)
                    assert sorted(v) == sorted(d) == [42, 43, 44], (proc, a, D, col, sorted(v))
                    if arm == "scrU2":
                        nu |= {R[r]["n"] for r in d.values()}
                    else:
                        ns |= {R[r]["n"] for r in d.values()}
                        shas |= {R[r].get("rows_sha") for r in d.values()}
                    y = sorted(v.values())
                    vals[proc, arm, D, col] = y
                    recs.append({"panel": 2 * i + col, "arm": arm, "x": D, "y": y[1], "yerr": [y[1] - y[0], y[2] - y[1]]})
        assert len(ns) == 1 and len(shas - {None}) <= 1, (proc, ns, shas)   # one event set per panel
        assert not nu or nu == ({2 * n for n in ns} if proc == "uugg" else ns), (proc, ns, nu)   # pink: the caption says so
    fl = s.noise_floor(key=key)
    recs += [{"panel": 6 + col, "arm": "floor", "x": D, "y": fl} for col in (0, 1) for D in sorted({k[2] for k in vals if k[0] == "gghh"})]
    out = {}
    for (proc, arm, D, col), y in vals.items():
        if arm in ("scr", "scrU2"):
            continue
        r = vals[proc, "scr", D, col]
        out[proc, arm, D, col] = fb.verdict(y, r)
        print("GAIN " + json.dumps({"process": proc, "arm": arm, "D": D, "batch": ("own", "B2")[col], "kept": kept[proc, arm, D],
                                    "scratch_kept": kept[proc, "scr", D], "median": y[1], "scratch": r[1],
                                    "scratch_over_ft": r[1] / y[1], "verdict": out[proc, arm, D, col]}))
    pair = {}
    for col in (0, 1):   # the per-target pairing of u2_read.verdict: mean of ln(ft/scratch) over (D, seed-ordered) pairs
        for proc, arm, ref in [(p, a, c) for p in PROC for a in ("T", "TLL") for c in ("scr", "scrU2") if c in PROC[p][1]]:
            a = {(D, sd): x for D in sorted({k[2] for k in vals if k[0] == proc}) for sd, x in
                 (own, fb.at_b2)[col](C, proc, source(proc, arm, D), D).items()}
            b = {(D, sd): x for D in sorted({k[2] for k in vals if k[0] == proc}) for sd, x in
                 (own, fb.at_b2)[col](C, proc, PROC[proc][1][ref], D).items()}
            m, se, v = pair[proc, arm, ref, col] = u2.verdict([float(np.log(a[k] / b[k])) for k in sorted(a)])
            print("PAIRED " + json.dumps({"process": proc, "arm": arm, "ref": ref, "batch": ("own", "B2")[col], "mean_ln": m, "se": se, "verdict": v}))
    return recs, vals, out, pair


if __name__ == "__main__":
    print("FIG", draw(*(sys.argv[1:] or ["med_abs_ln"])))
