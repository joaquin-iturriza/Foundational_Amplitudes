"""The preprocessing comparison (Joaquin 2026-12-01: "condense the plots you show for the preprocessing comparison ...
drop the 'pass the curve test' distinction"; the dot-plot version: "No, this is not readable"): one panel per test
group, the tests along x, the median |ln(|M|^2_pred/|M|^2_true)| up (log), one line per target preprocessing (D663
names, ordered best to worst by mean tie-averaged rank over the tests). The annotated number grid is not drawn
(CLAUDE.md: never a grid of numbers in place of a plot).
Data: data/read.json (read.py) and effect_figs.pretraining(); an arm identical to another in a setting shows that arm's
number (verdict_figs.SAME), except on the KIT fine-tunes, whose catalogue parents differ; a target not run on a test
(one-loop virtual over Born on tree tests) is a blank cell.
    python analysis/preproc_settle/compare_fig.py   # -> figs/compare_targets_plot, data/compare_targets.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402
from verdict_figs import ARMS, ORDER  # noqa: E402
from effect_figs import arm_val, pretraining  # noqa: E402

ARMS = {**ARMS, "A5c": "one-loop virtual over Born"}   # the blind reader could not read V/B
UUG, UUGG, Z4, TT = r"$e^+e^-\to u\bar ug$", r"$e^+e^-\to u\bar ugg$", r"$q\bar q\to Z+4g$", r"$e^+e^-\to t\bar t$ one loop"
REGION = {"bulk core": "bulk", "deepest coll_y": "quark and gluon nearly collinear",
          "deepest coll_gg_y": "gluons nearly collinear", "deepest coll_qg_y": "quark and gluon nearly collinear",
          "deepest soft_x": "soft gluon"}
KIT = {"ee_uug_me2": (UUG, ["bulk core", "deepest coll_y", "deepest soft_x"]),
       "ee_uugg_me2": (UUGG, ["bulk core", "deepest coll_gg_y", "deepest coll_qg_y", "deepest soft_x"])}
H5 = "catalog H5 D_ft {} per class (median over 28 classes)"
TTR = "t tbar one-loop bulk core D_ft {}"
HOW = (("from scratch", "{} (control)"), ("fine-tuned", "{}"))
EV = {1000: "$10^3$", 10000: "$10^4$"}

STY = {"A0": ("blue", "o"), "A1": ("orange", "s"), "A2": ("green", "D"), "A3": ("sky", "^"), "A4": ("vermillion", "v"),
       "A5a": ("purple", "P"), "A5b": ("grey", "X"), "A6": ("black", "<"), "A7": ("yellow", ">"), "A5c": ("#8B4513", "*")}
_SF = ["bulk, scratch", "bulk, fine-tuned", "coll. qg, scratch", "coll. qg, fine-tuned", "soft, scratch", "soft, fine-tuned"]
TICKS = [["tree, pretrained", "$Z$+1g", "$Z$+2g", "$Z$+3g"], _SF[:2] + _SF[2:4] + _SF[4:],
         ["bulk, scratch", "bulk, fine-tuned", "coll. gg, scratch", "coll. gg, fine-tuned", "coll. qg, scratch",
          "coll. qg, fine-tuned", "soft, scratch", "soft, fine-tuned"],
         ["$Z$+4g", "held-out $2\\to4$", "$2\\to5$"],
         ["$10^3$, scratch", "$10^3$, fine-tuned", "$10^4$, scratch", "$10^4$, fine-tuned"],
         ["28 proc., no train"] + [f"28 p., ${n}$, {h}" for n in ("10^3", "10^4") for h in ("scratch", "fine-tuned")]
         + [f"$t\\bar t$, ${n}$, {h}" for n in ("10^3", "10^4") for h in ("scratch", "fine-tuned")]]
PANEL = [r"training processes", r"$e^+e^-\to u\bar ug$", r"$e^+e^-\to u\bar ugg$", "more particles", r"$q\bar q\to Z+4g$", "one loop"]


def plot_main(G, arms):
    """compare_targets_plot: one panel per test group, tests along x, the median error (log) up, one line per target"""
    ps.PLOT_W_IN = 7.2   # ten ticks of one line each need the width
    fig, axs = ps.figure(1, len(G))
    fig._ps_scaled = True   # read on screen, as the grid
    for ax, (_, g), tk, pl in zip(axs, G, TICKS, PANEL):
        assert len(g) == len(tk), (pl, len(g), len(tk))
        for a in arms:
            pts = [(i, d[a]) for i, (_, d) in enumerate(g) if a in d]
            if pts:
                c, m = STY[a]
                ax.plot(*zip(*pts), color=getattr(ps.C, c, c), marker=m, lw=0.8, ms=4, label=HEAD_FLAT.get(ARMS[a], ARMS[a]))
        ax.set_yscale("log")
        ax.set_xticks(range(len(tk)))
        ax.set_xticklabels(tk, fontsize=6.5)
        ax.set_ylabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ps.process_label(ax, pl)
    hl = {l: h for a in axs for h, l in zip(*a.get_legend_handles_labels())}   # the one-loop target only runs in the last panel
    ps.legend(axs[0], handles=list(hl.values()), labels=list(hl), loc="upper left", ncol=2, fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(HERE, "figs", "compare_targets_plot"))


HEAD_FLAT = {"$R$ as in eq. 3": "$R$ as in eq. 3", "one-loop virtual over Born": "one-loop virtual over Born"}


def rows():
    """[(group name, [(row label, {arm: value})])] top to bottom"""
    reads = json.load(open(os.path.join(HERE, "data", "read.json")))["reads"]

    def val(axis, read):
        r = next(r for r in reads if r["axis"] == axis and r["read"] == read)
        v = {a: (arm_val(r, a, copy=not axis.startswith("phase space, fine-tuned")) or [None])[0] for a in ORDER}
        return {a: x for a, x in v.items() if x is not None}

    P = pretraining()
    pre = [(r"tree $2\to2$, $2\to3$, $2\to4$ processes, network pretrained on them", P["catalogue parents"])]
    pre += [(rf"$q\bar q\to Z+{n}g$, network trained on $Z$ + 1, 2, 3 gluons", P[rf"$Z{'g' * n}$, $n\leq3$ parent"]) for n in (1, 2, 3)]
    out = [("accuracy on the training processes", [(l, {a: v[0] for a, v in d.items() if a in ORDER}) for l, d in pre])]
    for p, (proc, strata) in KIT.items():
        g = []
        for s in strata:
            for how in ("from scratch", "fine-tuned"):
                ax = ("training region" if s == "bulk core" else "phase space, from scratch") if how == "from scratch" else \
                     ("phase space, fine-tuned (bulk core)" if s == "bulk core" else "phase space, fine-tuned")
                g.append((f"{proc}, {REGION[s]}, {how} on $10^5$ events", val(ax, f"{p} {s}")))
        out.append((f"{proc}: phase space and its singular limits", g))
    out.append(("more final-state particles than trained on, no training", [
        (rf"{Z4}, network trained on $Z$ + 1, 2, 3 gluons", val("legs, zero-shot", "Z+4g zero-shot from n<=3 raw")),
        (r"tree $2\to4$ processes held out of pretraining", val("legs, zero-shot", "catalog H2 zero-shot (lnmed, median over classes)")),
        (r"tree $2\to5$ processes, pretrained on up to $2\to4$", val("legs, zero-shot", "catalog H2p5 zero-shot (lnmed, median over classes)"))]))
    out.append((f"{Z4}: more final-state particles", [(f"{Z4}, {how} on {EV[n]} events", val(ax.format(f"legs, {how}"), f"Z+4g D_ft {n}"))
                                                      for n in (1000, 10000) for how, ax in HOW]))
    out.append(("one loop", [("one loop, 28 processes, tree network with no training", val("loops, zero-shot", "catalog H5 zero-shot (lnmed_all, median over classes)"))]
                + [(f"one loop, 28 processes, {how} on {EV[n]} events each", val(ax.format(f"loops, {how}"), H5.format(n)))
                   for n in (1000, 10000) for how, ax in HOW]
                + [(f"{TT}, {how} on {EV[n]} events", val(ax.format(f"loops, {how}"), TTR.format(n)))
                   for n in (1000, 10000) for how, ax in HOW]))
    return out


def main():
    from scipy.stats import rankdata
    G = rows()
    flat = [r for _, g in G for r in g]
    # Order: targets with the most rows are ranked only over the rows all of them have (comparable); targets with
    # fewer rows (e.g. V/B, one-loop only) are placed after them, in their own mean-rank order (fixed, stated position).
    n = {a: sum(a in d for _, d in flat) for a in ORDER}
    main_arms = [a for a in ORDER if n[a] == max(n.values())]
    rank = {a: [] for a in ORDER}   # mean rank, 0 best, 1 worst
    for _, d in flat:
        if all(a in d for a in main_arms):
            o = main_arms
        else:
            continue
        r = rankdata([d[a] for a in o])   # tied values (verdict_figs.SAME copies) share their mean rank
        for a, x in zip(o, r):
            rank[a].append((x - 1) / max(len(o) - 1, 1))
    rest = [a for a in ORDER if a not in main_arms and n[a]]
    for a in rest:   # own rank among its rows, versus the main arms there
        for _, d in flat:
            if a in d:
                o = [b for b in main_arms + [a] if b in d]
                r = rankdata([d[b] for b in o])
                rank[a].append((r[-1] - 1) / max(len(o) - 1, 1))
    arms = sorted(main_arms, key=lambda a: np.mean(rank[a])) + sorted(rest, key=lambda a: np.mean(rank[a]))
    plot_main(G, arms)
    json.dump({"arms_best_to_worst": [ARMS[a] for a in arms], "mean_rank": {ARMS[a]: float(np.mean(rank[a])) for a in arms},
               "rows": [[gname, [[l, {ARMS[a]: float(d[a]) for a in arms if a in d}] for l, d in g]] for gname, g in G]},
              open(os.path.join(HERE, "data", "compare_targets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
