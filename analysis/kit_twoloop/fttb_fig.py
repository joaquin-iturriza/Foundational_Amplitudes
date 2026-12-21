"""His 2026-12-08 question on e+e- -> u u~ g g, "from 3x10^3 onwards the tree pretrained one get worse like that,
might be bad HPs? bad luck in the sampling?", redrawn for his 2026-12-21 "No idea what you are showing here": the
tree-parent fine-tune of the first search, the one re-searched, and from scratch, at the batch each search kept (left)
and at the fixed batch B2 of D904 (right), mean over seeds 42-44 with bar = their standard deviation, against D_train.
Same runs as step34fig.

    python3 analysis/kit_twoloop/fttb_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixed_batch_read as fb   # noqa: E402
import scratch_read as s   # noqa: E402

ARMS = {"scr": {"label": "from scratch", "color": "grey", "marker": "o", "line": "-"},
        "ftT": {"label": "tree-pretrained, original HPs", "color": "blue", "marker": "s", "line": "-"},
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
    base = os.path.join(fb.FIG, f"tree_ft_research_uugg_v2_{key}")
    proc = dict(s.PROC)["uugg"]
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": ARMS, "ncols": 3, "sharey": True, "legend_spare": True, "ylabel": s.YLAB[key],
            "panels": [{"label": proc + "\nbatch: each search's own"},
                       {"label": proc + "\nbatch: one for all, per D_train"}], "panel_loc": "lower left"}
    bt = lambda i: "; ".join(f"{ARMS[a]['label']}: " + ", ".join(f"{D}: {srch(a, D)['choices'][1] if i else srch(a, D)['best_batch']}"
                             for D in Ds[a]) for a in ARMS)
    meas = "Median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)"
    same = [D for D in Ds["ftTb"] if srch("ftT", D)["best_batch"] == srch("ftTb", D)["best_batch"]]
    s._draw(spec, base, (
        f"{meas} on {ns.pop()} of KIT's bulk two-loop test events (held out, away from the phase-space edges) of "
        "e+e- -> u u~ g g (leading colour), against the number of two-loop training events D_train; lower is better. "
        "Every model learns the two-loop finite remainder over the Born, V_2/B; for each model and D_train its "
        f"learning rate and batch were picked by a search of {nt} trials. \"from scratch\" = trained on the target's "
        "two-loop events only. \"tree-pretrained\" = fine-tuned, started from a model pretrained on 22 tree-level "
        "datasets. \"original HPs\" = the hyperparameters (HPs) found by the first search, which was offered every "
        f"batch; \"re-tuned HPs\" = found by a new search of {nt} trials offered only the two smallest batches, run "
        f"only at the {len(Ds['ftTb'])} D_train where the original-HPs gap to from scratch was largest. Left: each model "
        "trained at the batch its search kept (per D_train: " + bt(0) + "). Right: each model trained at its search's "
        "learning rate with the batch fixed to the second-smallest its search was offered (per D_train: " + bt(1)
        + "), so at a given D_train the two tree-pretrained models share one batch and differ only in learning rate"
        + (f"; on the left they already share it at D_train = {', '.join(map(str, same))}" if same else "") + ". Three "
        "seeds per point (42, 43, 44, each its own training draw); marker = mean over the three, bar = their standard "
        "deviation (hidden behind the marker where smaller). Each run is scored at its lowest-val_loss_no_reg "
        "checkpoint after the sigma fit (a last stage fitting only the per-event uncertainty head, which leaves the "
        "prediction unchanged)."))
    return base + ".png"

if __name__ == "__main__":
    print("FIG", main(*(sys.argv[1:] or ["med_abs_ln"])))
