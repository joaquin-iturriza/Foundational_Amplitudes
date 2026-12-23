"""His 2026-12-08 question on e+e- -> u u~ g g, "from 3x10^3 onwards the tree pretrained one get worse like that,
might be bad HPs? bad luck in the sampling?", redrawn for his 2026-12-21 "No idea what you are showing here": the
tree-parent fine-tune of the first search, the one re-searched, the tree + one-loop + two-loop parent's fine-tune
(every parent of the figure he saw on 2026-12-08, his 2026-12-21 "Why are you only showing tree pretrained and scratch?")
and from scratch, at the batch each search kept (left)
and at the fixed batch B2 of D904 (right), mean over seeds 42-44 with bar = their standard deviation, against D_train.
Same runs as step34fig.

    python3 analysis/kit_twoloop/fttb_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
    python3 analysis/kit_twoloop/fttb_fig.py wall <ids.txt> <log dir>   # the fine-tune searches' trial walls from their logs
    python3 analysis/kit_twoloop/fttb_fig.py cost   # GPU-h of re-tuning every fine-tune, from those walls
    python3 analysis/kit_twoloop/fttb_fig.py cost42   # GPU-h of step 42 (u u~ g g fine-tunes on V2/B - U2), from the same walls
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixed_batch_read as fb   # noqa: E402
import scratch_read as s   # noqa: E402

ARMS = {"scr": {"label": "from scratch", "color": "grey", "marker": "o", "line": "-"},
        "ftT": {"label": "tree-pretrained, original HPs", "color": "blue", "marker": "s", "line": "-"},
        "ftTLL": {"label": "tree, 1- and 2-loop pretrained, original HPs", "color": "green", "marker": "^", "line": "-"},
        "ftTb": {"label": "tree-pretrained, re-tuned HPs", "color": "vermillion", "marker": "D", "line": "-", "open": True}}   # open: the scratch marker under it shows


def main(key="med_abs_ln"):
    T, Dirs, R = fb.two_loop(key), fb.two_loop("dir"), fb.records()
    S = {x["sweep"]: x for x in fb.json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    srch = lambda a, D: S[f"ho2_{a}_uugg_n{D}"]
    Ds = {a: sorted(c[2] for c in T["K"] if c[:2] == ("uugg", a)) for a in ARMS}
    recs, mean, vals, ns, shas = [], {}, {}, set(), set()
    for panel, get in enumerate((lambda C, a, D: C["K"].get(("uugg", a, D), {}), lambda C, a, D: fb.at_b2(C, "uugg", a, D))):
        for a in ARMS:
            for D in Ds[a]:
                v, d = get(T, a, D), get(Dirs, a, D)
                assert sorted(v) == sorted(d) == [42, 43, 44], (panel, a, D, sorted(v))   # mean and std need all three seeds
                assert not panel or ("uugg", a, D) in T["F"] or srch(a, D)["best_batch"] == srch(a, D)["choices"][1], (a, D)   # K stands for B2 only where it ran at B2
                ns |= {R[d[k]]["n"] for k in d}
                shas |= {R[d[k]].get("rows_sha") for k in d}
                y = np.array([v[k] for k in sorted(v)])
                m, sd = float(y.mean()), float(y.std(ddof=1))
                recs.append({"panel": panel, "arm": a, "x": D, "y": m, "yerr": [sd, sd]})
                mean[panel, a, D], vals[panel, a, D] = m, list(y)
                print(f"ARM panel={panel} {a} D={D} mean={m:.4g} std={sd:.2g}")
    # one event set: one count, and one hash of the scored rows where a read records it; reads before rows_sha scored
    # the same rows because data.eval_subsample keeps a prefix of the test pool, with no seed (data_mmap.py docstring)
    assert len(ns) == 1 and len(shas - {None}) == 1, (ns, shas)
    gap = sorted(Ds["ftT"], key=lambda D: -mean[0, "ftT", D] / mean[0, "scr", D])
    assert key != "med_abs_ln" or sorted(gap[:len(Ds["ftTb"])]) == Ds["ftTb"], (gap, Ds["ftTb"])   # the caption's "where the gap was largest" (on the median measure, the one the re-search was chosen on)
    trials = {srch(a, D)["n_trials"] for a in ARMS for D in Ds[a]}
    assert len(trials) == 1, trials
    nt = trials.pop()
    base = os.path.join(fb.FIG, f"tree_ft_research_uugg_v3_{key}")
    proc = dict(s.PROC)["uugg"]
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": ARMS, "ncols": 3, "sharey": True, "legend_spare": True, "ylabel": s.YLAB[key],
            "panels": [{"label": proc + "\nbatch: each search's own"},
                       {"label": proc + "\nbatch: same for every model"}], "panel_loc": "lower left"}
    meas = "Median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)"
    orig = {D: srch("ftT", D)["choices"] for D in Ds["scr"]}
    B2 = {D: {srch(a, D)["choices"][1] for a in ARMS if D in Ds[a]} for D in Ds["scr"]}
    assert all(len(b) == 1 for b in B2.values()), B2   # right panel: one batch for every model at a D_train
    assert all(srch(a, D)["choices"] == orig[D] for a in ("scr", "ftT", "ftTLL") for D in Ds[a]), "one first-search grid per D_train"
    assert all(srch("ftTb", D)["choices"] == orig[D][:2] for D in Ds["ftTb"]), "the re-search offered the first grid's two smallest"
    V = lambda p, a, b, D: fb.verdict(vals[p, a, D], vals[p, b, D])   # the seed-range rule (all three seeds of one arm beyond the other's)
    ans = lambda p: "; ".join(f"D_train = {D}: original {mean[p, 'ftT', D]:.3g}, re-tuned {mean[p, 'ftTb', D]:.3g}, "
                              f"from scratch {mean[p, 'scr', D]:.3g}" for D in Ds["ftTb"])
    hi = [D for D in Ds["ftTb"] if V(0, "ftT", "scr", D) == "HIGHER"]
    level = [D for D in Ds["ftTb"] if V(0, "ftTb", "scr", D) != "HIGHER"]
    stays = [D for D in Ds["ftTb"] if V(1, "ftT", "ftTb", D) == "HIGHER"]
    assert stays == Ds["ftTb"], (key, stays)   # the caption's "bad hyperparameters" answer rests on every re-tuned D_train
    word = lambda L: " and ".join(map(str, L)) if L else "neither"
    untested = [f"{ARMS[a]['label'].rsplit(', original HPs', 1)[0]} at D_train = {D} ({'left' if p == 0 else 'right'})"
                for p in (0, 1) for a in ("ftT", "ftTLL") for D in Ds[a]
                if V(p, a, "scr", D) == "HIGHER" and not (a == "ftT" and D in Ds["ftTb"])]
    grid = "; ".join(f"{D}: {orig[D]}" for D in Ds["scr"])
    s._draw(spec, base, (
        "Answer to \"might be bad HPs? bad luck in the sampling?\": bad hyperparameters. At the fixed batch (right, "
        f"{ans(1)}) the original-HP tree-pretrained model stays above the re-tuned one at D_train = {word(stays)} with "
        "every seed (all three seeds of one beyond all three of the other), and there the two differ only in learning "
        "rate; each seed is its own draw of training events, so the gap is not the sample. At each search's own batch "
        f"(left, {ans(0)}) the original-HP model is above from scratch with every seed at D_train = {word(hi)}, and "
        f"re-tuned it is level with or below from scratch at D_train = {word(level)}. "
        f"It was re-tuned only at D_train = {word(Ds['ftTb'])}, where its ratio to from scratch on the left was largest "
        "(read on the median measure), hence the two re-tuned points; no other model was re-tuned. Gaps above from "
        "scratch by the same rule that were not re-tuned: " + ("; ".join(untested) or "none") + ". "
        f"{meas} on {ns.pop()} held-out two-loop test events of e+e- -> u u~ g g at leading colour (LC), from KIT, "
        "away from the phase-space edges, against the number of two-loop training events D_train; lower is better. "
        "Every model learns the two-loop finite remainder over the Born, V_2/B, and for each model and D_train its "
        f"learning rate and batch were picked by a search of {nt} trials. \"from scratch\" = trained on the target's "
        "two-loop events only. \"tree-pretrained\" = fine-tuned, started from a model pretrained on 22 tree-level "
        "datasets. \"tree, 1- and 2-loop pretrained\" = fine-tuned from a model pretrained on those, 7 one-loop "
        "datasets and KIT's three other two-loop sets (u u~ g g's own held out); these are the starting points of "
        "the u u~ g g panel sent on 2026-12-08. \"original HPs\" = the hyperparameters (HPs) found by the first "
        f"search, offered the batches (per D_train) {grid}; \"re-tuned HPs\" = found by a new search of {nt} trials "
        "offered only the two smallest of them. Left: each model trained at the batch its own search kept, so batch "
        "and learning rate both differ between models. Right: every model at a given D_train trained at one batch, "
        "the second-smallest offered (" + ", ".join(f"{b.pop()} at {D}" for D, b in B2.items()) + "), each with its own search's "
        "learning rate, so the two tree-pretrained models differ only in learning rate. Three seeds per point (42, 43, 44, each its own training draw); marker = mean "
        "over the three, bar = their standard deviation (hidden behind the marker where smaller). Each run is scored "
        "at its checkpoint of lowest validation loss, after a last stage that fits only the per-event uncertainty "
        "and leaves the prediction unchanged."))
    return base + ".png"

WALL = os.path.join(fb.ROOT, "backups", "kit_2026-12-04", "ft_trial_wall.json")   # durable, gitignored with the other KIT-study files (the two-loop guard refuses decimals under analysis/kit_twoloop)


def wall(ids_file, log_dir):
    """WALL: {trial job id: {sweep, total_s}} from tools/job_wall_split.py on each trial's site log
    (`site logs <id> -n 3000000 > <log_dir>/<id>.log`), ids_file lines "<id> <sweep>". Timings only, no KIT value."""
    import subprocess
    ids = dict(ln.split() for ln in open(ids_file) if ln.strip())
    out = os.path.join(log_dir, "split.json")
    subprocess.run([sys.executable, os.path.join(fb.ROOT, "tools", "job_wall_split.py"),
                    *[os.path.join(log_dir, f"{i}.log") for i in ids], "--json", out], check=True, stdout=subprocess.DEVNULL)
    W = {os.path.basename(r["log"])[:-4]: {"sweep": ids[os.path.basename(r["log"])[:-4]], "total_s": r["total_s"]}
         for r in fb.json.load(open(out))}
    assert len(W) == len(ids) and all(isinstance(w["total_s"], (int, float)) for w in W.values()), "a log without its timing"
    os.makedirs(os.path.dirname(WALL), exist_ok=True)
    fb.json.dump(W, open(WALL, "w"), indent=0)
    print("WALL", len(W), "->", WALL)


def cost(runs_per_cell=14):
    """GPU-h to re-tune every two-loop fine-tune (ftT, ftTL, ftTLL of each target, at each D_train of its grid) as ftTb
    was: a search of 8 trials plus 3 seeds at the kept batch and 3 at B2 (runs_per_cell = 8 + 3 + 3; 3 fewer where
    the search keeps B2, not known before it runs, so the B2 reruns are counted). Hours per cell are its own first
    search's 8 trials' job wall (WALL, read from their logs: start to last line, data, training, evaluation; one GPU
    each), the 6 reruns at that search's median trial. The two cells ftTb already re-tuned are left out."""
    import statistics
    W = fb.json.load(open(WALL))
    S = fb.json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]
    done = {x["sweep"].replace("ftTb", "ftT") for x in S if x["family"].startswith("ho2_ftTb_")}
    tot, per, n, lo = 0, {}, 0, 0
    for x in S:
        f = x["family"]
        if not any(f == f"ho2_{a}_{f.rsplit('_', 1)[1]}" for a in ("ftT", "ftTL", "ftTLL")) or x["sweep"] in done:
            continue
        h = [w["total_s"] / 3600 for w in W.values() if w["sweep"] == x["sweep"]]
        assert len(h) == x["n_trials"] == 8, (x["sweep"], len(h))
        c = sum(h) + (runs_per_cell - len(h)) * statistics.median(h)
        lo += sum(h) + 3 * statistics.median(h)
        tgt = f.rsplit("_", 1)[1]
        per[tgt] = per.get(tgt, 0) + c
        tot, n = tot + c, n + 1
    print("COST per target GPU-h:", {k: round(v, 1) for k, v in sorted(per.items())},
          f"total {tot:.1f} GPU-h over {n} cells ({lo:.1f} if every new search kept B2)")


def cost42():
    """GPU-h of step 42: the u u~ g g fine-tunes of the tree and the tree + 1L + 2L parent on V2/B - U2 at every
    D_train, each 8 trials + 3 seeds at the kept batch + 3 at B2 (none where the search keeps B2: the lower total), from
    the V2/B searches' job walls (WALL, V100). Per D_train the median and the longest (what a time limit must hold) of
    both arms' trials at a batch up to twice B2 (the new trials' batches are at most B2), pooled: the arms share network, data and steps,
    and the tree arm's walls at 3162 and 10000 were never fetched."""
    import statistics
    W = fb.json.load(open(WALL))
    S = {x["sweep"]: x for x in fb.json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    hi = lo = search = scr = 0
    for D in (100, 316, 1000, 3162, 10000, 90000):
        h = []
        for sw in (f"ho2_ftT_uugg_n{D}", f"ho2_ftTLL_uugg_n{D}"):
            st = fb.json.load(open(os.path.join(fb.ROOT, "sweeps_local", sw, "driver_state.json")))["trials"].values()
            h += [W[t["rid"]]["total_s"] / 3600 for t in st if t["rid"] in W
                  and int(t["hp"]["training.batchsize"]) <= 2 * S[sw]["choices"][1]]
        m = statistics.median(h)
        print(f"COST42 D={D}: {len(h)} trials, median {60 * m:.0f} min, longest {60 * max(h):.0f} min; both arms, 28 runs {28 * m:.1f} GPU-h")
        hi, lo, search = hi + 28 * m, lo + 22 * m, search + 16 * m
        scr += 11 * m * (D != 3162)   # from scratch searched again at B2 but where its search kept it; the fine-tunes' walls assumed
    print(f"COST42 total {hi:.1f} GPU-h ({lo:.1f} if every search keeps B2; the 96 search trials alone {search:.1f})")
    print(f"COST42 at the fixed batch: fine-tunes {lo:.1f}, from scratch at five D_train {scr:.1f}, total {lo + scr:.1f} GPU-h, 187 runs")


if __name__ == "__main__":
    if sys.argv[1:2] == ["cost"]:
        cost()
    elif sys.argv[1:2] == ["cost42"]:
        cost42()
    elif sys.argv[1:2] == ["wall"]:
        wall(*sys.argv[2:4])
    else:
        print("FIG", main(*(sys.argv[1:] or ["med_abs_ln"])))
