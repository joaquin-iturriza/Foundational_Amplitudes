"""Where fine-tuning beats training from scratch at two loops, every KIT target (Joaquin 2026-12-23, "we had seen
improvements on 2 loops from fine tune, why not here, what's happening?"): from scratch, the tree-parent and the
tree + 1- + 2-loop-parent fine-tune against D_train, each at the batch its own search kept (left) and all at the
fixed batch B2 of D904 (right). Target V_2/B - U_2 where both arms exist on it (g g -> t t~; g g -> H H has U_2 = 0),
else V_2/B. Median over seeds 42-44, bar smallest to largest, so an arm beats the other where the bars do not overlap
(fixed_batch_read.verdict). No new run.

    python3 analysis/kit_twoloop/ft_gain_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixed_batch_read as fb   # noqa: E402
import scratch_read as s   # noqa: E402
import u2_read as u2   # noqa: E402

ARMS = {"scr": {"label": "from scratch", "color": "grey", "marker": "o", "key": True},
        "T": {"label": "fine-tuned, tree parent", "color": "blue", "marker": "s", "key": True},
        "TLL": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^", "key": True},
        "floor": {"label": "MC error of the true values", "color": "grey", "marker": "", "line": ":", "key": True}}
V, U = r"$V_2/B$", r"$V_2/B-U_2$"
PROC = {"uugg": (V, {"scr": "scr", "T": "ftT", "TLL": "ftTLL"}),
        "ggtt": (U, {"scr": "scrU2", "T": "ftTU2srch", "TLL": "ftTLLU2srch"}),
        "qqtt": (V, {"scr": "scr", "T": "ftT", "TLL": "ftTLL"}),
        "gghh": (r"$V_2/B$, $U_2=0$", {"scr": "scr", "T": "ftT", "TLL": "ftTLL"})}


MEAS = {"med_abs_ln": "Median of |ln(|M|^2_pred/|M|^2_true)|", "mse_ln": "MSE(ln|M|^2)"}


def draw(key):
    recs, vals, out, kept = read(key)
    base = os.path.join(fb.FIG, f"ft_gain_two_loop_{key}")
    lab = dict(s.PROC)
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": ARMS, "ncols": 2, "sharey": False, "legend_panel": 4, "legend_pt": "min",
            "legend": "upper right", "panel_loc": "lower left",
            "panels": [{"label": f"{lab[p]}, {PROC[p][0]}\n{b}", "ylabel": s.YLAB[key]} for p in PROC
                       for b in ("batch: each search's own", "batch: same for every model")]}
    def cells(col, v0):   # the D_train where all three seeds of a fine-tune lie below (LOWER) or above from scratch's
        t = []
        for p in PROC:
            q = []
            for a, nm in (("T", "tree parent"), ("TLL", "larger parent")):
                Ds = sorted(k[2] for k, v in out.items() if (k[0], k[1], k[3]) == (p, a, col) and v == v0)
                if Ds:
                    q.append(f"{nm} at {', '.join(map(str, Ds))}")
            if q:
                t.append(f"{s.PLAIN[p].replace(' (leading colour)', '')} ({', '.join(q)})")
        return "; ".join(t) or "nowhere"
    fts = ("T", "TLL")
    moved = [D for D in sorted({k[2] for k in kept if k[0] == "ggtt"})
             if all(kept["ggtt", a, D][0] != kept["ggtt", a, D][1] for a in fts) and kept["ggtt", "scr", D][0] == kept["ggtt", "scr", D][1]]
    fixed = [D for D in sorted({k[2] for k in kept if k[0] == "ggtt"}) if all(kept["ggtt", a, D][0] == kept["ggtt", a, D][1] for a in ("scr",) + fts)]
    s._draw(spec, base, (
        "Where fine-tuning beats training from scratch at two loops, counting a D_train only when all three seeds of one "
        f"lie beyond all three of the other. At each search's own batch (left) it wins for {cells(0, 'LOWER')}, and loses "
        f"for {cells(0, 'HIGHER')}. At one batch for every model (right) it wins for {cells(1, 'LOWER')}, and loses for "
        f"{cells(1, 'HIGHER')}. Elsewhere the seeds overlap. "
        "The two columns differ in the batch alone: each search chose learning rate and batch together, and the right column "
        "changes the batch but keeps that learning rate. A model whose search had already kept that batch does not move; the "
        "others run at a pair of batch and learning rate their search did not choose. For g g -> t t~ at D_train = " + ' and '.join(map(str, moved)) + " this "
        f"moves both fine-tunes and not from scratch; at D_train = {' and '.join(map(str, fixed))} all three had kept that batch "
        "and the two columns are the same runs. "
        f"{MEAS[key]} on KIT's held-out two-loop test events away from the phase-space edges, against the number of two-loop "
        "training events D_train; lower is better. Each panel names its process and what the models learn: V_2/B, the "
        "two-loop finite remainder over the Born, or V_2/B - U_2, U_2 its closed-form threshold logarithms, added back for "
        "scoring; U_2 = 0 for g g -> H H. No fine-tune on V_2/B - U_2 has been run for the other two processes. \"from scratch\" = trained on those events only; \"tree parent\" = "
        "started from a model pretrained on 22 tree-level datasets; \"tree + 1- + 2-loop parent\" (the larger parent) = from a model pretrained "
        "on those, 7 one-loop datasets and KIT's other three two-loop sets. Dotted line: the error a perfect model would "
        "show against KIT's values, which carry a Monte Carlo error for g g -> H H. Every point is one 8-trial "
        "search of learning rate and batch, except e+e- -> u u~ g g, tree parent, at D_train = 3162 and 10000: two searches, "
        "the better by validation loss shown (the first found a poor learning rate). The batch of the right column is the "
        "second-smallest each search offered. Marker = median of three seeds (42, 43, 44, each its own training draw), bar = "
        "smallest to largest seed."))
    return base + ".png"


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
        ns, shas = set(), set()
        for arm, a0 in arms.items():
            for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, a0)}):
                a = source(proc, arm, D)
                x = S.get(f"ho2_{a}_{proc}_n{D}_perm") if a == "scr" and proc in s.PERM else S[f"ho2_{a}_{proc}_n{D}"]
                kept[proc, arm, D] = x["best_batch"], x["choices"][1]
                assert (proc, a, D) in C["F"] or x["best_batch"] == x["choices"][1], (proc, a, D)   # B2 is a rerun, or the kept batch
                for col, get in enumerate((own, fb.at_b2)):
                    v, d = get(C, proc, a, D), get(Dirs, proc, a, D)
                    assert sorted(v) == sorted(d) == [42, 43, 44], (proc, a, D, col, sorted(v))
                    ns |= {R[r]["n"] for r in d.values()}
                    shas |= {R[r].get("rows_sha") for r in d.values()}
                    y = sorted(v.values())
                    vals[proc, arm, D, col] = y
                    recs.append({"panel": 2 * i + col, "arm": arm, "x": D, "y": y[1], "yerr": [y[1] - y[0], y[2] - y[1]]})
        assert len(ns) == 1 and len(shas - {None}) <= 1, (proc, ns, shas)   # one event set per panel
    fl = s.noise_floor(key=key)
    recs += [{"panel": 6 + col, "arm": "floor", "x": D, "y": fl} for col in (0, 1) for D in sorted({k[2] for k in vals if k[0] == "gghh"})]
    out = {}
    for (proc, arm, D, col), y in vals.items():
        if arm == "scr":
            continue
        r = vals[proc, "scr", D, col]
        out[proc, arm, D, col] = fb.verdict(y, r)
        print("GAIN " + json.dumps({"process": proc, "arm": arm, "D": D, "batch": ("own", "B2")[col], "kept": kept[proc, arm, D],
                                    "scratch_kept": kept[proc, "scr", D], "median": y[1], "scratch": r[1],
                                    "scratch_over_ft": r[1] / y[1], "verdict": out[proc, arm, D, col]}))
    for col in (0, 1):   # the per-target pairing of u2_read.verdict: mean of ln(ft/scratch) over (D, seed-ordered) pairs
        for proc in PROC:
            for arm in ("T", "TLL"):
                a = {(D, sd): x for D in sorted({k[2] for k in vals if k[0] == proc}) for sd, x in
                     (own, fb.at_b2)[col](C, proc, source(proc, arm, D), D).items()}
                b = {(D, sd): x for D in sorted({k[2] for k in vals if k[0] == proc}) for sd, x in
                     (own, fb.at_b2)[col](C, proc, PROC[proc][1]["scr"], D).items()}
                m, se, v = u2.verdict([float(np.log(a[k] / b[k])) for k in sorted(a)])
                print("PAIRED " + json.dumps({"process": proc, "arm": arm, "batch": ("own", "B2")[col], "mean_ln": m, "se": se, "verdict": v}))
    return recs, vals, out, kept


if __name__ == "__main__":
    print("FIG", draw(*(sys.argv[1:] or ["med_abs_ln"])))
