"""His 2026-12-08 question on e+e- -> u u~ g g, "from 3x10^3 onwards the tree pretrained one get worse like that,
might be bad HPs? bad luck in the sampling?", redrawn for his 2026-12-21 "No idea what you are showing here": the
tree-parent fine-tune of the first search, the one re-searched, and from scratch, each at the batch its own search
kept, mean over seeds 42-44 with bar = their standard deviation, against D_train. Same runs as step34fig.

    python3 analysis/kit_twoloop/fttb_fig.py [med_abs_ln|mse_ln]   # figure under OUT/fixed_batch; KIT values, gitignored
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixed_batch_read as fb   # noqa: E402
import scratch_read as s   # noqa: E402

ARMS = {"scr": {"label": "from scratch", "color": "grey", "marker": "o", "line": "-"},
        "ftT": {"label": "tree-pretrained, original HPs", "color": "blue", "marker": "s", "line": "-"},
        "ftTb": {"label": "tree-pretrained, re-tuned HPs", "color": "vermillion", "marker": "D", "line": "-"}}


def main(key="med_abs_ln"):
    C = fb.two_loop(key)["K"]
    recs, txt = [], {}
    for a in ARMS:
        for D in sorted(c[2] for c in C if c[:2] == ("uugg", a)):
            v = C[("uugg", a, D)]
            assert sorted(v) == [42, 43, 44], (a, D, sorted(v))   # mean and std need all three seeds
            y = np.array([v[k] for k in sorted(v)])
            m, sd = float(y.mean()), float(y.std(ddof=1))
            recs.append({"panel": 0, "arm": a, "x": D, "y": m, "yerr": [sd, sd]})
            txt[a, D] = (m, sd)
            print(f"ARM {a} D={D} mean={m:.4g} std={sd:.2g}")
    base = os.path.join(fb.FIG, f"tree_ft_research_uugg_{key}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": ARMS, "ncols": 2, "sharey": False, "legend_spare": True,
            "panels": [{"label": dict(s.PROC)["uugg"], "ylabel": s.YLAB[key]}], "panel_loc": "lower left"}
    S = {x["sweep"]: x for x in fb.json.load(open(os.path.join(fb.ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    bt = "; ".join(f"{ARMS[a]['label']}: " + ", ".join(f"{D}: {S[f'ho2_{a}_uugg_n{D}']['best_batch']}" for D in
                   sorted(c[2] for c in C if c[:2] == ("uugg", a))) for a in ARMS)
    meas = "Median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)"
    s._draw(spec, base, (
        f"{meas} on KIT's held-out two-loop test events of e+e- -> u u~ g g (leading colour), against the number of "
        "two-loop training events D_train; lower is better. Every model learns the two-loop finite remainder over the "
        "Born, V_2/B; for each model and D_train the learning rate and batch were picked by a search of 8 trials. "
        "\"from scratch\" = trained on the target's two-loop events only. \"tree-pretrained\" = fine-tuned, "
        "started from a model pretrained on 22 tree-level datasets. \"original HPs\" = the hyperparameters (HPs) found by the first search, which was offered every batch; \"re-tuned HPs\" "
        "= found by a new search of 8 trials offered only the two smallest batches, run only at the two D_train where the gap was largest. Each model is trained at the "
        "batch its search kept (per D_train: " + bt + "), at three seeds (42, 43, 44, each its own training "
        "draw); marker = mean over the three, bar = their standard deviation (hidden behind the marker where smaller). Each run "
        "is scored at its lowest validation-loss checkpoint."))
    return base + ".png"


if __name__ == "__main__":
    print("FIG", main(*(sys.argv[1:] or ["med_abs_ln"])))
