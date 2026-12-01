"""The preprocessing comparison in one figure (Joaquin 2026-12-01: "condense the plots you show for the preprocessing
comparison ... drop the 'pass the curve test' distinction"): every target (one row each, best to worst by mean rank
over all probes) against every probe in median |ln(|M|^2_pred/|M|^2_true)|, log x; one panel per probed setting
(pretraining; KIT u u~ g and u u~ g g by stratum; Z+4g, the catalogue one-loop processes and t t~ one loop by training
size), marker = how the probe's network was trained (from scratch, fine-tuned, pretrained, no training), colour = the
stratum, the training size or the pretraining process. Replaces verdict_figs.py's and effect_figs.py's sets for sending.
Data: data/read.json (read.py) and effect_figs.pretraining(); an arm identical to another in a setting shows that arm's
number (verdict_figs.SAME), except on the KIT fine-tunes, whose catalogue parents differ.
    python analysis/preproc_settle/compare_fig.py   # -> figs/compare_targets, data/compare_targets.json
"""
import json, math, os, sys

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402
from verdict_figs import ARMS, ORDER  # noqa: E402
ARMS = {**ARMS, "A5c": "one-loop virtual over Born"}   # the blind reader could not read V/B
from effect_figs import arm_val, pretraining  # noqa: E402

TMARK = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "*"]
MARK = {"from scratch": "s", "fine-tuned": "o", "pretrained": "D", "no training": "^"}
D3, D4 = r"$D_{\rm train}=10^3$", r"$D_{\rm train}=10^4$"
# rows by the singular variable of the stratum (kit_zoom.VLAB): its lowest bin; bulk = every singular variable above its cut
KITS = {"ee_uug_me2": [("bulk core", "bulk"), ("deepest coll_y", r"smallest $s_{qg}/s$"), ("deepest soft_x", r"smallest $2E_g/\sqrt{s}$")],
        "ee_uugg_me2": [("bulk core", "bulk"), ("deepest coll_gg_y", r"smallest $s_{gg}/s$"),
                        ("deepest coll_qg_y", r"smallest $s_{qg}/s$"), ("deepest soft_x", r"smallest $2E_g/\sqrt{s}$")]}
H5 = "catalog H5 D_ft {} per class (median over 28 classes)"
TT = "t tbar one-loop bulk core D_ft {}"
TRAIN = {"legs": (("from scratch", "legs, from scratch (control)"), ("fine-tuned", "legs, fine-tuned")),
         "loops": (("from scratch", "loops, from scratch (control)"), ("fine-tuned", "loops, fine-tuned"))}


def panels():
    """[(process label, [(legend entry, training kind, {arm: value})])], one entry per panel"""
    reads = json.load(open(os.path.join(HERE, "data", "read.json")))["reads"]

    def val(axis, read):
        r = next(r for r in reads if r["axis"] == axis and r["read"] == read)
        v = {a: (arm_val(r, a, copy=not axis.startswith("phase space, fine-tuned")) or [None])[0] for a in ORDER}
        return {a: x for a, x in v.items() if x is not None}

    pre = {"catalogue parents": r"tree $2\to\leq4$ processes, pretrained",
           r"$Zg$, $n\leq3$ parent": r"$q\bar q\to Zg$, trained on $Z+\leq3g$",
           r"$Zgg$, $n\leq3$ parent": r"$q\bar q\to Zgg$, trained on $Z+\leq3g$",
           r"$Zggg$, $n\leq3$ parent": r"$q\bar q\to Zggg$, trained on $Z+\leq3g$"}
    out = [(None, [(pre[k], "pretrained", {a: v[0] for a, v in d.items() if a in ORDER})
                   for k, d in pretraining().items()])]
    ax = {("from scratch", True): "training region", ("from scratch", False): "phase space, from scratch",
          ("fine-tuned", True): "phase space, fine-tuned (bulk core)", ("fine-tuned", False): "phase space, fine-tuned"}
    for p, lab in (("ee_uug_me2", r"$e^+e^-\to u\bar ug$"), ("ee_uugg_me2", r"$e^+e^-\to u\bar ugg$")):
        out.append((lab, [(f"{name}, {how}", how, val(ax[how, s == "bulk core"], f"{p} {s}"))
                          for s, name in KITS[p] for how in ("from scratch", "fine-tuned")]))
    out.append((None, [(r"$q\bar q\to Z+4g$, no training", "no training", val("legs, zero-shot", "Z+4g zero-shot from n<=3 raw")),
                       (r"held-out tree $2\to4$, no training", "no training", val("legs, zero-shot", "catalog H2 zero-shot (lnmed, median over classes)")),
                       (r"tree $2\to5$, no training", "no training", val("legs, zero-shot", "catalog H2p5 zero-shot (lnmed, median over classes)"))]))
    out.append((r"$q\bar q\to Z+4g$", [(f"{d}, {how}", how, val(ax, f"Z+4g D_ft {n}")) for d, n in ((D3, 1000), (D4, 10000))
                                       for how, ax in TRAIN["legs"]]))
    out.append(("one loop, 28 processes", [("no training", "no training", val("loops, zero-shot", "catalog H5 zero-shot (lnmed_all, median over classes)"))]
                + [(f"{d}, {how}", how, val(ax, H5.format(n))) for d, n in ((D3, 1000), (D4, 10000)) for how, ax in TRAIN["loops"]]))
    out.append((r"$e^+e^-\to t\bar t$ one loop", [(f"{d}, {how}", how, val(ax, TT.format(n))) for d, n in ((D3, 1000), (D4, 10000))
                                                  for how, ax in TRAIN["loops"]]))
    return out


def main():
    P = panels()
    # mean rank over every probe where the target ran, normalised to the targets present there (0 best, 1 worst)
    rank = {a: [] for a in ORDER}
    for _, probes in P:
        for _, _, d in probes:
            order = sorted(d, key=d.get)
            for i, a in enumerate(order):
                rank[a].append(i / max(len(order) - 1, 1))
    arms = sorted((a for a in ORDER if rank[a]), key=lambda a: np.mean(rank[a]))
    # within a probe's row the targets sit one below the other, best (by mean rank) on top
    off = {a: 0.36 - 0.72 * i / (len(arms) - 1) for i, a in enumerate(arms)}
    cols = ps.CYCLE + ["black", "#8C510A", "#999933"]   # ten targets, ten colours: no colour shared
    sty = {a: (TMARK[i], cols[i]) for i, a in enumerate(arms)}
    fig, axs = ps.figure(2, 4)
    fig._ps_scaled = True   # read on screen and included scaled to the page (as Figs. 16-19, Joaquin 2026-11-17): the probe names need the width
    for ax, (proc, probes) in zip(axs.flat, P):
        n = len(probes)
        for k, (lab, how, d) in enumerate(probes):
            for a, v in d.items():
                ax.plot([v], [n - 1 - k + off[a]], sty[a][0], color=sty[a][1], ms=3, ls="none")
            if k:
                ax.axhline(n - k - 0.5, color=ps.C.grey, lw=0.3)
        ax.set_yticks(range(n)); ax.set_yticklabels([lab for lab, _, _ in probes][::-1])
        ax.set_ylim(-0.5, n - 0.5 + (0.9 if proc else 0))   # an empty band on top holds the process label
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        xs = [v for _, _, d in probes for v in d.values()]
        ax.set_xlim(10 ** math.floor(math.log10(0.8 * min(xs))), 10 ** math.ceil(math.log10(1.25 * max(xs))))
        ax.set_xlabel(r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        if proc:
            ps.process_label(ax, proc, loc="upper right")
    lg = axs.flat[-1]   # the spare cell holds the one legend: the targets, best to worst
    for a in arms:
        lg.plot([], [], sty[a][0], color=sty[a][1], ms=4, ls="none", label=ARMS[a])
    lg.set_xticks([]); lg.set_yticks([])
    for sp in lg.spines.values():
        sp.set_visible(False)
    ps.legend(lg, "upper left")
    ps.save(fig, os.path.join(HERE, "figs", "compare_targets"))
    json.dump({"arms_best_to_worst": [ARMS[a] for a in arms], "mean_rank": {ARMS[a]: float(np.mean(rank[a])) for a in arms},
               "panels": [[proc, [[c, {ARMS[a]: v for a, v in d.items()}] for c, _, d in probes]] for proc, probes in P]},
              open(os.path.join(HERE, "data", "compare_targets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
