"""The preprocessing comparison as one grid (Joaquin 2026-12-01: "condense the plots you show for the preprocessing
comparison ... drop the 'pass the curve test' distinction"; the dot-plot version: "No, this is not readable"): rows the
tests, grouped, columns the ten target preprocessings (D663 names, ordered best to worst by mean rank over the tests),
each cell the median |ln(|M|^2_pred/|M|^2_true)| written in it and coloured by log10 of it over the row's best, the
row's best outlined. Replaces verdict_figs.py's and effect_figs.py's sets for sending.
Data: data/read.json (read.py) and effect_figs.pretraining(); an arm identical to another in a setting shows that arm's
number (verdict_figs.SAME), except on the KIT fine-tunes, whose catalogue parents differ; a target not run on a test
(one-loop virtual over Born on tree tests) is a blank cell.
    python analysis/preproc_settle/compare_fig.py   # -> figs/compare_targets, data/compare_targets.json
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
HEAD = {"$R$ as in eq. 3": "$R$ as in\neq. 3", "Maitre and mass dimension removed": "Maitre and\nmass dimension\nremoved",
        "eikonal and couplings removed": "eikonal and\ncouplings\nremoved", "Maitre and eikonal": "Maitre\nand eikonal",
        "eikonal and symmetry factors removed": "eikonal and\nsymmetry\nfactors removed",
        "Maitre, eikonal, propagators removed": "Maitre,\neikonal,\npropagators\nremoved",
        "no preprocessing": "no pre-\nprocessing", "one-loop virtual over Born": "one-loop\nvirtual\nover Born",
        "eikonal and propagators removed": "eikonal and\npropagators\nremoved"}   # column headings on lines that fit a cell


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
        ax.set_ylabel(r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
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
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    G = rows()
    flat = [r for _, g in G for r in g]
    rank = {a: [] for a in ORDER}   # mean rank over the tests where the target ran, 0 best, 1 worst
    for _, d in flat:
        o = sorted(d, key=d.get)
        for i, a in enumerate(o):
            rank[a].append(i / max(len(o) - 1, 1))
    arms = sorted((a for a in ORDER if rank[a]), key=lambda a: np.mean(rank[a]))
    labels, M, Z = [], [], []
    for gname, g in G:
        labels.append(gname); M.append([np.nan] * len(arms)); Z.append(None)   # a group header row
        for lab, d in g:
            v = np.array([d.get(a, np.nan) for a in arms], float)
            labels.append(lab); M.append(v); Z.append(np.log10(v / np.nanmin(v)))
    M = np.array(M)
    C = np.array([z if z is not None else [np.nan] * len(arms) for z in Z])
    n, m = M.shape
    cw, ch, left, top = 1.2, 0.30, 5.2, 1.5   # cell width and height, row-label and column-label room (inches)
    W, H = left + cw * m + 1.6, top + ch * n + 0.2
    fig, ax = ps.figure(1, 1, figsize=(W, H))
    fig._ps_scaled = True   # read on screen and included scaled to the page (as Figs. 16-19, Joaquin 2026-11-17)
    # a grid, not a plot box: cells sized for their numbers (a fixed aspect, so ps.layout leaves the axes where they are)
    fig.subplots_adjust(left=left / W, right=(left + cw * m) / W, top=1 - top / H, bottom=0.2 / H)
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("white")
    im = ax.imshow(C, cmap=cmap, vmin=0, vmax=2, aspect=ch / cw)
    for i in range(n):
        if Z[i] is None:
            continue
        b = int(np.nanargmin(M[i]))
        for j in range(m):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2g}", ha="center", va="center", fontsize=10,
                        color="black" if C[i, j] > 1.2 else "white")
        ax.add_patch(Rectangle((b - 0.5, i - 0.5), 1, 1, fill=False, ec=ps.C.vermillion, lw=2))
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    for t, z in zip(ax.get_yticklabels(), Z):
        if z is None:
            t.set_color(ps.C.vermillion)
    ax.set_xticks(range(m))
    ax.set_xticklabels([HEAD.get(ARMS[a], ARMS[a]) for a in arms])
    ax.grid(False)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for k, z in enumerate(Z):
        if z is None and k:
            ax.axhline(k - 0.5, color="black", lw=1)
    cb = fig.colorbar(im, cax=fig.add_axes([(left + cw * m + 0.15) / W, 0.2 / H, 0.15 / W, ch * n / H]), extend="max")
    cb.set_label(r"$\log_{10}$ of the median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$ over the row's lowest")
    ps.save(fig, os.path.join(HERE, "figs", "compare_targets"))
    plot_main(G, arms)
    json.dump({"arms_best_to_worst": [ARMS[a] for a in arms], "mean_rank": {ARMS[a]: float(np.mean(rank[a])) for a in arms},
               "rows": [[l, None if z is None else {ARMS[a]: float(x) for a, x in zip(arms, r) if np.isfinite(x)}]
                        for l, r, z in zip(labels, M, Z)]},
              open(os.path.join(HERE, "data", "compare_targets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
