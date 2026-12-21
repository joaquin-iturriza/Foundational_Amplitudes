"""His 2026-12-08 question on e+e- -> u u~ g g, "from 3x10^3 onwards the tree pretrained one get worse like that,
might be bad HPs? bad luck in the sampling?", redrawn for his 2026-12-21 "No idea what you are showing here": the
tree-parent fine-tune of the first search, the one re-searched, the tree + one-loop + two-loop parent's fine-tune
(every parent of the figure he saw on 2026-12-08, his 2026-12-21 "Why are you only showing tree pretrained and scratch?")
and from scratch, at the batch each search kept (left)
and at the fixed batch B2 of D904 (right), mean over seeds 42-44 with bar = their standard deviation, against D_train.
Same runs as step34fig.

    python3 analysis/kit_twoloop/fttb_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
    python3 analysis/kit_twoloop/fttb_fig.py cost <job_wall_split.json of the ftTb reruns' logs>   # re-tune cost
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
    recs, mean, ns = [], {}, set()
    for panel, get in enumerate((lambda C, a, D: C["K"].get(("uugg", a, D), {}), lambda C, a, D: fb.at_b2(C, "uugg", a, D))):
        for a in ARMS:
            for D in Ds[a]:
                v, d = get(T, a, D), get(Dirs, a, D)
                assert sorted(v) == sorted(d) == [42, 43, 44], (panel, a, D, sorted(v))   # mean and std need all three seeds
                assert not panel or ("uugg", a, D) in T["F"] or srch(a, D)["best_batch"] == srch(a, D)["choices"][1], (a, D)   # K stands for B2 only where it ran at B2
                ns |= {R[d[k]]["n"] for k in d}
                y = np.array([v[k] for k in sorted(v)])
                m, sd = float(y.mean()), float(y.std(ddof=1))
                recs.append({"panel": panel, "arm": a, "x": D, "y": m, "yerr": [sd, sd]})
                mean[panel, a, D] = m
                print(f"ARM panel={panel} {a} D={D} mean={m:.4g} std={sd:.2g}")
    assert len(ns) == 1, ns   # every read on one event set
    gap = sorted(Ds["ftT"], key=lambda D: -mean[0, "ftT", D] / mean[0, "scr", D])
    assert sorted(gap[:len(Ds["ftTb"])]) == Ds["ftTb"], (gap, Ds["ftTb"])   # the caption's "where the gap was largest"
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
    B2 = {D: {srch(a, D)["choices"][1] for a in ARMS if D in Ds[a]} for D in Ds["scr"]}
    assert all(len(b) == 1 for b in B2.values()), B2   # right panel: one batch for every model at a D_train
    ans = "; ".join(f"D_train = {D}: original {mean[0, 'ftT', D]:.3f}, re-tuned {mean[0, 'ftTb', D]:.3f}, from scratch "
                    f"{mean[0, 'scr', D]:.3f}" for D in Ds["ftTb"])
    s._draw(spec, base, (
        "The tree-pretrained model's excess over from scratch at large D_train was its hyperparameters, not the "
        f"training sample: re-tuned, it comes down onto from scratch (left, {ans}), with seed bars far smaller than "
        "the gap. It was re-tuned only at those two D_train, where its gap was largest on the left, hence the two "
        "re-tuned points; no other model and no other D_train was re-tuned, so its gap at D_train = 1000 and the "
        "tree, 1- and 2-loop pretrained model's gap on the right at D_train = 3162 are not tested. "
        f"{meas} on {ns.pop()} held-out two-loop test events of e+e- -> u u~ g g at leading colour (LC), from KIT, "
        "away from the phase-space edges, against the number of two-loop training events D_train; lower is better. "
        "Every model learns the two-loop finite remainder over the Born, V_2/B, and for each model and D_train its "
        f"learning rate and batch were picked by a search of {nt} trials. \"from scratch\" = trained on the target's "
        "two-loop events only. \"tree-pretrained\" = fine-tuned, started from a model pretrained on 22 tree-level "
        "datasets. \"tree, 1- and 2-loop pretrained\" = fine-tuned from a model pretrained on those, 7 one-loop "
        "datasets and KIT's three other two-loop sets (u u~ g g's own held out); these are the starting points of "
        "the u u~ g g panel sent on 2026-12-08. \"original HPs\" = the hyperparameters (HPs) found by the first "
        f"search, offered four batches; \"re-tuned HPs\" = found by a new search of {nt} trials offered only the two "
        "smallest of them. Left: each model trained at the batch its own search kept, so batch and learning rate "
        "both differ between models. Right: every model at a given D_train trained at one batch, the second-smallest "
        "of the four (" + ", ".join(f"{b.pop()} at {D}" for D, b in B2.items()) + "), each with its own search's "
        "learning rate, so the two tree-pretrained models differ only in learning rate; the gap stays, so the "
        "learning rate is the cause. Three seeds per point (42, 43, 44, each its own training draw); marker = mean "
        "over the three, bar = their standard deviation (hidden behind the marker where smaller). Each run is scored "
        "at its checkpoint of lowest validation loss, after a last stage that fits only the per-event uncertainty "
        "and leaves the prediction unchanged."))
    return base + ".png"

def cost(split_json, runs_per_cell=14):
    """GPU-h to re-tune every two-loop fine-tune (ftT, ftTL, ftTLL of each target, at each D_train of its grid) as ftTb
    was: an 8-trial search plus 3 seeds at the kept batch and 3 at B2 (runs_per_cell = 8 + 3 + 3), each run costing
    t_steps x the measured s/step plus the measured per-job overhead. Rate and overhead are the ftTb reruns' own
    (tools/job_wall_split.py on their site logs, `split_json`). shortcut: one rate for all four targets and batches
    (measured only on u u~ g g, B 78-312, V100), check on another target's logs before quoting it as more than an estimate."""
    J = fb.json.load(open(split_json))
    rate = np.mean([r["stages"][0]["avg_s_per_step_incl_val"] for r in J])
    over = np.mean([r["total_s"] - r["stages"][0]["iterations"] * r["stages"][0]["avg_s_per_step_incl_val"] for r in J])
    assert {r["stages"][0]["iterations"] for r in J} == {16000}, "rate measured at 16000 steps"
    S = fb.json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]
    h = lambda x: (x["t_steps"] * rate + over) / 3600
    done = {x["family"].replace("ftTb", "ftT") + f"_{int(x['D_train'])}" for x in S if x["family"].startswith("ho2_ftTb_")}
    tot, per = 0, {}
    for x in S:
        f = x["family"]
        if not any(f.startswith(f"ho2_{a}_") for a in ("ftT", "ftTL", "ftTLL")) or f"{f}_{int(x['D_train'])}" in done:
            continue
        assert x["n_trials"] == 8, x["sweep"]
        c = runs_per_cell * h(x)
        tgt = f.rsplit("_", 1)[1]
        per[tgt] = per.get(tgt, 0) + c
        tot += c
    print(f"COST rate={rate:.4f} s/step overhead={over:.0f} s jobs={len(J)}; per 16000-step run {16000 * rate / 3600 + over / 3600:.3f} GPU-h")
    print("COST per target GPU-h:", {k: round(v, 1) for k, v in sorted(per.items())}, f"total {tot:.1f} GPU-h,",
          sum(1 for x in S if any(x["family"].startswith(f"ho2_{a}_") for a in ("ftT", "ftTL", "ftTLL"))) - len(done), "cells")


if __name__ == "__main__":
    if sys.argv[1:2] == ["cost"]:
        cost(sys.argv[2])
    else:
        print("FIG", main(*(sys.argv[1:] or ["med_abs_ln"])))
