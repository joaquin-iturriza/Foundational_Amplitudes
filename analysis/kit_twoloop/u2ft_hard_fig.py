"""Step 22's hard_test figure pair for g g -> t t~ (plan kit_twoloop_data): the fine-tunes on V_2/B - U_2 against from
scratch on it, per KIT hard_test stratum.

    python3 analysis/kit_twoloop/u2ft_hard_fig.py [ggtt]

u2ft_hard_<proc>: absolute med|ln| per stratum at the largest D_train (median over seeds, bar min-max), arms set
side by side in x by a fixed factor so no marker hides another. u2ft_hard_ratio_<proc>: per stratum and arm,
exp(mean x) with x = ln(m_arm / m_scratch) over every (D_train, seed) pair, bar exp(mean x +- 2 SE), the band
u2_read.verdict reads (yes below 1, worse above). The reads and their event-by-event truth checks are u2_read.ft_cells
and truth_match; values are KIT's (D808/D809) and stay in the gitignored OUT.
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_read import (FT_ARMS, FT_HIDDEN, FTOUT, SRCH_TEXT, SRCHOUT, HARD, HARD_PLAIN, PLAIN, PROC, YLAB, _centre, _draw,   # noqa: E402
                     ft_cells, legend_ft, srch_cells, truth_match, verdict)

SEEDS = (42, 43, 44)
DODGE = 1.08   # x factor between neighbouring arms on the log beta axis (layout only, named in the caption)


def main(proc="ggtt", srch=False):
    """srch: step 33 (D920), the fine-tunes searched on V_2/B - U_2 against step 29's scrU2 arm K, into OUT/u2/srch."""
    R = (srch_cells([os.path.join(SRCHOUT, "hard.jsonl")], "HARDREAD") if srch else
         ft_cells([os.path.join(FTOUT, "hard.jsonl"), os.path.join(FTOUT, "hard_ctrl.jsonl")], "HARDREAD"))
    out = SRCHOUT if srch else FTOUT
    how = (" Arms: " + SRCH_TEXT.format(t=8) + "." if srch else "")
    for (p, a, D, s), r in R.items():
        if p == proc and a != "scrU2" and (p, "scrU2", D, s) in R:
            truth_match(r, R[(p, "scrU2", D, s)], f"hard {p} {a} D={D} seed={s}")
    C = {k: r["strata"] for k, r in R.items() if k[0] == proc and k[1] not in FT_HIDDEN}
    Ds = sorted({k[2] for k in C if k[1] != "scrU2"})
    sts = sorted({st for k, v in C.items() if k[1] != "scrU2" for st in v}, key=_centre)
    arms = [a for a in FT_ARMS if any(k[1] == a for k in C)]
    shift = {a: DODGE ** (i - (len(arms) - 1) / 2) for i, a in enumerate(arms)}
    ft = [a for a in arms if a != "scrU2"]
    abs_recs, rat_recs, npairs = [], [], set()
    for st in sts:
        for arm in arms:
            y = np.array([C[(proc, arm, Ds[-1], s)][st]["med_abs_ln"] for s in SEEDS if (proc, arm, Ds[-1], s) in C])
            if y.size:
                med = float(np.median(y))
                abs_recs.append({"panel": 0, "arm": arm, "x": _centre(st) * shift[arm], "y": med,
                                 "yerr": [med - y.min(), y.max() - med]})
        for arm in ft:
            xs = [float(np.log(C[(proc, arm, D, s)][st]["med_abs_ln"] / C[(proc, "scrU2", D, s)][st]["med_abs_ln"]))
                  for D in Ds for s in SEEDS if (proc, arm, D, s) in C and (proc, "scrU2", D, s) in C]
            m, se, v = verdict(xs)
            npairs.add(len(xs))
            y = float(np.exp(m))
            rat_recs.append({"panel": 0, "arm": arm, "x": _centre(st) * shift[arm], "y": y,
                             "yerr": [y - float(np.exp(m - 2 * se)), float(np.exp(m + 2 * se)) - y], "reading": v})
            print("HRATIO", proc, arm, st, f"n={len(xs)} ratio={y:.3f} [{np.exp(m - 2 * se):.3f}, {np.exp(m + 2 * se):.3f}] {v}")
    assert len(npairs) == 1, f"strata with different pair counts {npairs}"
    n = {st: C[(proc, "scrU2", Ds[-1], 42)][st]["n"] for st in sts}
    pan = next(xl for q, _, xl in HARD if q == proc)
    st_text = ", ".join(f"{st} ({k} points)" for st, k in n.items())
    dodge = (f"The arms of one stratum are set side by side in x, each a factor {DODGE} from the next, around the "
             "stratum's geometric centre (or its one value). ")
    style = {a: dict(st, line="") for a, st in FT_ARMS.items() if a in arms}

    base = os.path.join(out, f"u2ft_hard_{proc}")
    _draw({"kind": "panels", "out": base, "records": abs_recs, "xscale": "log", "yscale": "log", "ncols": 1,
           "legend": "upper left", "legend_panel": 0, "ylabel": YLAB["med_abs_ln"], "panel_loc": "lower right",
           "arms": style, "panels": [{"label": dict(PROC)[proc], "xlabel": pan}]}, base,
          f"med_i|ln(|M|^2_pred,i/|M|^2_true,i)| over each of KIT's hard_test strata, not the bulk test set, against "
          f"{HARD_PLAIN['']} for {PLAIN[proc]} at the largest D_train = {Ds[-1]} ({st_text}). " + dodge +
          "Every stratum lies outside the training rows. Each marker is the median over seeds 42, 43, 44, its bar the "
          "seeds' [min, max]; every arm is trained on V_2/B - U_2 and scored on KIT's two-loop target V_2 with U_2 "
          "added back. The arms' differences, under 20% against values spanning more than three decades, are read on "
          "the companion figure of each fine-tuned arm's ratio to from scratch. " + legend_ft(proc) + how)

    base = os.path.join(out, f"u2ft_hard_ratio_{proc}")
    xs = [r["x"] for r in rat_recs]   # from scratch: its own ratio 1, a dotted line across the strata (kind panels has no hline)
    rat_recs += [{"panel": 0, "arm": "scrU2", "x": x, "y": 1.0} for x in (min(xs) / DODGE, max(xs) * DODGE)]
    lo = min(r["y"] - r.get("yerr", [0, 0])[0] for r in rat_recs)
    hi = max(r["y"] + r.get("yerr", [0, 0])[1] for r in rat_recs)
    ticks = [t for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0) if lo / 1.05 <= t <= hi * 1.05]
    _draw({"kind": "panels", "out": base, "records": rat_recs, "xscale": "log", "yscale": "log", "ncols": 1,
           "legend": "upper left", "legend_panel": 0, "panel_loc": "lower right",
           "ylabel": r"$\exp\langle\ln(m/m_{\rm scratch})\rangle_{D_{\rm train},\,{\rm seed}}$",
           "ylim": [lo / 1.15, hi * 1.25], "yticks": ticks,
           "arms": {"scrU2": dict(style["scrU2"], marker="", line=":"), **{a: s for a, s in style.items() if a != "scrU2"}},
           "panels": [{"label": dict(PROC)[proc], "xlabel": pan}]}, base,
          f"Each fine-tuned arm's error over from scratch's on KIT's hard_test strata of {PLAIN[proc]}, against "
          f"{HARD_PLAIN['']} ({st_text}). m = med_i|ln(|M|^2_pred,i/|M|^2_true,i)| of one run on one stratum, "
          f"m_scratch the same for from scratch at the same D_train and seed; each marker is exp(mean of "
          f"ln(m/m_scratch)) over the {npairs.pop()} pairs (D_train = {', '.join(map(str, Ds))}; seeds 42, 43, 44), "
          "its bar exp(mean +- 2 standard errors of that mean). Below the dotted line at 1 (from scratch) the fine-tuned arm has the "
          "smaller error; a bar wholly below 1 is a gain beyond two standard errors. " + dodge +
          "Every arm is trained on V_2/B - U_2 and scored on KIT's two-loop target V_2 with U_2 added back. "
          + legend_ft(proc) + how)


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:2] if a != "--srch"], srch="--srch" in sys.argv)
