"""The catalog zero-shot reads of preproc_settle restricted to the held-out classes without a coloured particle
(Joaquin 2026-11-30: "without any coloured leg suprios target does nothing ... Does emission scales do something in
those cases? is it useful? we should check in those cases too"), beside the same read over the coloured classes.

Per axis (H1 coloured held out at trained multiplicities, H2 legs, H2.5 2 -> 5) and arm: the median over the axis's
colourless (resp. coloured) held-out classes of each class's median |ln(|M|^2_pred/|M|^2_true)| (score.py lnmed),
from data/score_zs_pre6.json, score_zs_pre_a6l1.json, score_zs_pre_l3s44.json, score_zs_pre_a7.json, score_zs_pre_a2.json; the A1 seed-43 / seed-44 ratio over the
same classes is the run-to-run bar. Colourless: no quark or gluon among the process's pdg_ids (mg5_pipeline_final).
The Laplace-loss arms are left out (D656).
    python analysis/preproc_settle/colourless_read.py   # -> data/colourless_read.json, figs/colourless_read
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
AXES = [("H1", "held out, trained multiplicities"), ("H2", r"held out, $2\to4$"), ("H2p5", r"held out, $2\to5$")]
ARMS = ["A0", "A1", "A5a", "A5b", "A2", "A3", "A4", "A6", "A7"]   # verdict_figs.ORDER without the Laplace arms (D656)
# and A5c (one loop over Born: no zero-shot read); an arm without a score yet is left out and named
NAME = {"A2": "$R$ as in eq. 3", "A7": "Maitre and mass dimension removed", "A0": "no preprocessing", "A1": "eikonal and couplings removed", "A5a": "eikonal and symmetry factors removed",
        "A5b": "eikonal and propagators removed", "A3": "Maitre", "A4": "Maitre and eikonal", "A6": "Maitre, eikonal, propagators removed"}


def colourless(c):
    import mg5_pipeline_final as mg
    return not any(1 <= abs(int(x)) <= 6 or int(x) == 21 for x in mg.PROCESSES[c]["pdg_ids"])


def main():
    zs = {}
    for f in ("score_zs_pre6.json", "score_zs_pre_a6l1.json", "score_zs_pre_l3s44.json", "score_zs_pre_a7.json", "score_zs_pre_a2.json"):
        zs.update(json.load(open(os.path.join(HERE, "data", f)))["agg"])
    out = {}
    have = [a for a in ARMS if a in zs]
    print("COLOURLESS_UNSCORED", [a for a in ARMS if a not in zs], "SCORED_NOT_DRAWN",
          [a for a in zs if a not in ARMS and a != "A1s44"])
    for ax, _ in AXES:
        cls = zs["A1"][ax]["classes"]
        grp = {"colourless": [c for c in cls if colourless(c)], "coloured": [c for c in cls if not colourless(c)]}
        o = out[ax] = {"classes": grp}
        for g, cs in grp.items():
            med = lambda a: float(np.median([zs[a][ax]["classes"][c]["lnmed"] for c in cs]))   # noqa: E731
            o[g] = {a: med(a) for a in ARMS + ["A1s44"] if a in zs and ax in zs[a]}
            o[g + "_bar"] = max(o[g]["A1"], o[g]["A1s44"]) / min(o[g]["A1"], o[g]["A1s44"])
            o[g + "_per_class"] = {a: {c: zs[a][ax]["classes"][c]["lnmed"] for c in cs} for a in ARMS if a in zs} \
                if g == "colourless" else None
    json.dump(out, open(os.path.join(HERE, "data", "colourless_read.json"), "w"), indent=1)
    print("COLOURLESS " + json.dumps({ax: {g: out[ax][g] for g in ("colourless", "coloured", "colourless_bar", "coloured_bar")}
                                      for ax, _ in AXES}))
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    import plot_style as ps
    fig, axs = ps.figure(1, 3)
    axs = np.ravel(axs)
    y = np.arange(len(have))[::-1]
    for i, (ax, lab) in enumerate(AXES):
        a_ = axs[i]
        for g, mk, fc, dy in (("colourless", "o", None, 0.12), ("coloured", "s", "none", -0.12)):
            a_.plot([out[ax][g][a] for a in have], y + dy, ls="none", marker=mk, ms=5, mfc=fc,
                    color=ps.C.blue if g == "colourless" else ps.C.vermillion,
                    label="%s, %d classes" % (g, len(out[ax]["classes"][g])))
        a_.set_xscale("log")
        a_.xaxis.set_major_locator(mt.LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))   # labels within a short decade
        a_.xaxis.set_major_formatter(mt.FormatStrFormatter("%g")); a_.xaxis.set_minor_formatter(mt.NullFormatter())
        a_.set_yticks(y, [NAME[a] for a in have])
        a_.set_xlabel("median $|\\ln(|\\mathcal{M}|^2_{\\rm pred}/|\\mathcal{M}|^2_{\\rm true})|$\n%s" % lab)
        ps.legend(a_, "upper right")
    ps.save(fig, os.path.join(HERE, "figs", "colourless_read"))
    plt.close(fig)


if __name__ == "__main__":
    main()
