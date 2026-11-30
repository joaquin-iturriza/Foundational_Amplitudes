"""Transfer study, the fine-tune grid: each probe's loss against D, from scratch and fine-tuned from each pretraining
(ee->uu, 64k steps, as rung 0, and ladder rungs 1-9; tp3_<parent>fte: training.lr searched over [1e-3, 1e-2],
lr_scale = layer_decay = 1; docs/results.tex sec:ladder), the study's final setup only. A cell's value is its search's
best (MSE of log|M|^2 at the best checkpoint). With cells.USE_32K off (now) every cell is the 8k grid, every
pretraining at equal compute; on, the 32k cells at D = 10^3.5, 10^4 replace them (cells.final), a cell still at 8k drawn open. ee->WW on the mixture pool.
  <base>_ee_a..f, <base>_qcd_a..f
    python analysis/transfer/rung_grid.py      -> figs/rung_grid
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import ROOT, ARM, USE_32K, SUFFIX, YLAB, best, scratch, final  # noqa: E402
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402

LAB = {"ee_ddbar": r"$e^+e^-\to d\bar d$", "ee_nnbar": r"$e^+e^-\to\nu_e\bar\nu_e$", "ee_ttbar": r"$e^+e^-\to t\bar t$",
       "ee_WW": r"$e^+e^-\to W^+W^-$", "ee_dd_nlo": r"$e^+e^-\to d\bar d$ (1-loop)",
       "ee_bb_nlo": r"$e^+e^-\to b\bar b$ (1-loop)", "ee_Za": r"$e^+e^-\to Z\gamma$", "ud_ud": r"$ud\to ud$",
       "uubar_gg": r"$u\bar u\to gg$", "uubar_Zg": r"$u\bar u\to Zg$", "uubar_Zgg": r"$u\bar u\to Zgg$",
       "uubar_Zggg": r"$u\bar u\to Zggg$",
       "ee_ddbarg": r"$e^+e^-\to d\bar dg$", "ee_ttbarg": r"$e^+e^-\to t\bar tg$",
       "ee_ttbar_nlo_thr": r"$e^+e^-\to t\bar t$ (1-loop, threshold)", "ee_dd_nlo_hi": r"$e^+e^-\to d\bar d$ (1-loop, high)",
       "udbar_enu": r"$u\bar d\to e^+\nu_e$", "ee_dd_ew_nlo": r"$e^+e^-\to d\bar d$ (EW 1-loop)"}
P = ["ee_ddbar", "ee_nnbar", "ee_ttbar", "ee_WW", "ee_dd_nlo", "ee_bb_nlo", "ee_Za", "ud_ud", "uubar_gg",
     "uubar_Zg", "uubar_Zgg", "uubar_Zggg"]
# what each ladder rung adds (recipes/transfer_ladder_r*.yaml headers); the rungs are cumulative
RUNG_ADDS = {1: r"massless $s$-channel ($\gamma/Z$)", 2: r"+ EW $t$-channel", 3: "+ external photons",
             4: "+ QCD exchange, colour", 5: "+ masses", 6: r"+ $W$+jet, $2\to2$", 7: r"+ $2\to3$",
             8: r"+ $2\to4$", 9: "+ one loop"}
NEW = ["ee_ddbarg", "uubar_Zg", "ee_ttbarg", "ee_ttbar_nlo_thr", "udbar_enu", "ee_dd_ew_nlo"]   # the star arms' probes
S = __import__("cells").S
RUNGS = sorted({r for r in range(1, 10) for n in S if n.startswith(f"tp3_r{r}fte_")})
cols = dict(zip(RUNGS, ps.sequence(len(RUNGS))))


def curve(f):
    D, L = [], []
    for k in range(2, 9):
        v = f(k)
        if v is not None:
            D.append(10 ** (k / 2)); L.append(v)
    return D, L


def draw(ax, f, *a, **kw):
    """One series, left out (and out of the legend) where it has no cell yet."""
    D, L = curve(f)
    if D:
        ax.plot(D, L, *a, **kw)


# probe -> the first rung adding its structure (the rung below is one less; 0 = ee_uu alone)
FOCUS = {"ee_ddbar": 1, "ee_nnbar": 2, "ee_ttbar": 5, "ee_WW": 6, "ee_dd_nlo": 9, "ee_bb_nlo": 9, "ee_Za": 3,
         "ud_ud": 4, "uubar_gg": 6, "uubar_Zg": 6, "uubar_Zgg": 7, "uubar_Zggg": 8}


def fam(r):
    """A pretraining's fine-tune family: rung 0 is the ee->uu pretraining (64k steps, as every rung)."""
    return "tp3_uu64fte" if r == 0 else f"tp3_r{r}fte"


def draw_final(ax, f, p, *a, **kw):
    """One series at the final horizons (cells.final): a line through every cell, a cell still at 8k where the study
    runs 32k drawn open in the series' colour. Returns the cells drawn open."""
    pts = [(10 ** (k / 2),) + final(f, p, k) for k in range(2, 9)]
    pts = [x for x in pts if x[1] is not None]
    if not pts:
        return None
    ax.plot([x[0] for x in pts], [x[1] for x in pts], *a, **kw)
    op = [x for x in pts if not x[2]]
    if op:
        col = kw.get("color")
        ax.plot([x[0] for x in op], [x[1] for x in op], "o", color=col, mfc="white", ms=kw.get("ms"), zorder=kw.get("zorder", 2) + 3)
    return op


def grid(base, probes, panel, own, whole=False):
    """Joaquin 2026-11-17 ('combined into a big 3x4 grid', 'why not merge 18 and 19 as I asked?'): the twelve probes
    in one file, the e+e- probes in the top two rows and the others in the bottom two, included scaled to the page.
    `panel(ax, p)` draws a probe; the curves every panel has share one legend strip on top, each panel's own curves
    (labels in `own(p)`) a legend in the corner that covers the fewest points, inside the range the data already
    has (Joaquin: 'there is enough space for the legends')."""
    # three across and four down (Joaquin 2026-11-17, fifth round: 'I said 3x4, not 4x3'): the e+e- probes in the top
    # two rows, the others in the bottom two
    fig, axs = ps.figure(ncols=3, nrows=4)
    fig._ps_scaled = True
    cells = list(axs.flat)
    for ax, p in zip(cells, probes):
        panel(ax, p)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YLAB)
        ps.process_label(ax, LAB[p])
    if whole:   # Joaquin 2026-11-27: 'each panel to have a legend that is self contained': every panel names all its curves
        ps.layout(fig); ps.apply_headroom(fig)
        for ax in cells:
            ps.legend_free(ax, fontsize=ps.LEGEND_MIN_PT)
        ps.save(fig, base)
        return
    hl = {l: h for ax in cells for h, l in zip(*ax.get_legend_handles_labels())}
    mine = {p: own(p) for p in probes}
    common = [l for l in hl if not any(l in m for m in mine.values())]
    ps.layout(fig); ps.apply_headroom(fig)
    rend = fig.canvas.get_renderer()
    own = {}
    for ax, p in zip(cells, probes):
        h, l = ax.get_legend_handles_labels()
        own[ax] = ps.legend_free(ax, handles=[h[l.index(x)] for x in mine[p]], labels=mine[p], fontsize=ps.LEGEND_MIN_PT)
        ax.add_artist(own[ax]); ax.legend_ = None
    # no legend outside the axes (Joaquin 2026-11-17: 'I already told you we don't do that'): the curves every panel has
    # get one legend inside the panel and corner that covers the fewest points, clear of that panel's own legend and label
    # ranked by the decades clear_legends must then open the panel's y by, beyond what its own legend needs (Joaquin:
    # y kept to the data; ranking by points covered put it where clearing opened y to 1e-7 for data 1e-1..1e-4)
    own_need = {ax: opening(ax) for ax in cells}
    best = None
    for ax in cells:
        for loc in ps.LEGEND_LOCS:
            leg = ps.legend(ax, loc, handles=[hl[l] for l in common], labels=common, fontsize=ps.LEGEND_MIN_PT)
            bb = leg.get_window_extent(rend)
            clash = bb.overlaps(own[ax].get_window_extent(rend)) or bb.overlaps(ax._ps_label.get_window_extent(rend))
            n = (round(opening(ax) - own_need[ax], 6), ps.covered(ax, leg))
            leg.remove(); ax.legend_ = None
            if not clash and (best is None or n < best[0]):
                best = (n, ax, loc)
    merged = best is None   # no corner clears a panel's own legend: one panel's own legend takes the common entries too
    if merged:
        for ax, p in zip(cells, probes):
            names = common + mine[p]
            for loc in ps.LEGEND_LOCS:
                leg = ps.legend(ax, loc, handles=[hl[l] for l in names], labels=names, fontsize=ps.LEGEND_MIN_PT)
                clash = leg.get_window_extent(rend).overlaps(ax._ps_label.get_window_extent(rend))
                n = (round(opening(ax), 6), ps.covered(ax, leg))
                leg.remove(); ax.legend_ = None
                if not clash and (best is None or n < best[0]):
                    best = (n, ax, loc)
        own[best[1]].remove()
    names = common + (mine[probes[cells.index(best[1])]] if merged else [])
    # the panel's own handles: one label ('ladder steps 1-2') is a different curve in different panels, so `hl` (last
    # panel wins) gave the merged legend another panel's marker
    ph = {l: h for h, l in zip(*best[1].get_legend_handles_labels())}
    ps.legend(best[1], best[2], handles=[ph.get(l, hl[l]) for l in names], labels=names, fontsize=ps.LEGEND_MIN_PT)
    print(f"{os.path.basename(base)}: common legend in panel {cells.index(best[1])} {best[2]}, opens y by {best[0][0]:.1f} decades, covers {best[0][1]} points before clearing")
    for ax in cells:
        clear_legends(ax)
    ps.save(fig, base)


def opening(ax):
    """Decades clear_legends would add to ax's y range with the legends it has now; the range is left as it was."""
    lim = ax.get_ylim()
    added = clear_legends(ax, report=False)
    ax.set_ylim(lim)
    return added


def clear_legends(ax, step=0.1, cap=3.0, report=True):
    """Open the y range on each legend's side until no legend covers a point (Joaquin 2026-11-30: legends inside the
    axes, never on the data; the best corner of a 12-panel grid still covered up to 88 points). Log y only; at most
    `cap` decades added, then it reports what is still covered. Returns the decades added."""
    from matplotlib.legend import Legend
    legs = [a for a in ax.artists if isinstance(a, Legend)] + ([ax.legend_] if ax.legend_ else [])
    rend, added = ax.figure.canvas.get_renderer(), 0.0
    ax.figure.canvas.draw()   # once: only the y limits change below, and legends sit in axes coordinates
    while added < cap:
        hit = [g for g in legs if ps.covered(ax, g, draw=False)]
        if not hit:
            return added
        lo, hi = ax.get_ylim()
        ab = ax.get_window_extent(rend)
        for g in hit:
            if g.get_window_extent(rend).y0 + g.get_window_extent(rend).height / 2 > ab.y0 + ab.height / 2:
                hi *= 10 ** step
            else:
                lo /= 10 ** step
        ax.set_ylim(lo, hi)
        added += step
    if report:
        print(f"clear_legends: {ax._ps_label.get_text()}: legends still cover {sum(ps.covered(ax, g, draw=False) for g in legs)} points")
    return added + 1.0   # still covered at the cap: ranks below any corner that clears


if __name__ == "__main__":
    for part, order in (("ee", P[:6]), ("qcd", P[6:])):
        figs = ps.panels(len(order))
        for (fig, ax), p in zip(figs, order):
            draw_final(ax, "scr", p, "o-", color="k", label="from scratch", zorder=10, lw=2.2, ms=6)   # D362: on top of every rung and heavier, so it stays visible
            draw_final(ax, fam(0), p, "o-", color=ps.C.blue, label=r"rung 0")
            for r in RUNGS:
                draw_final(ax, fam(r), p, "o-", color=cols[r], label=f"rung {r}")     # the structures: the text's table
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"training events $D$"); ax.set_ylabel(YLAB)
            ps.process_label(ax, LAB[p])
            ps.make_room(ax)
        a0 = figs[0][1]
        if USE_32K:
            a0.plot([], [], "o", color="k", mfc="white", label="open: 8k steps where the study runs 32k (for now)")
        ps.legend_strip(a0, os.path.join(ROOT, "analysis", "transfer", "figs", f"rung_grid_{part}_legend"), ncol=4)   # eleven series: no panel has a clear corner
        ps.save_panels(figs, os.path.join(ROOT, "analysis", "transfer", "figs", f"rung_grid_{part}"))
    # the star arms' probes, from scratch, ee->uu and rung 1 (all at their grid horizons)
    figs = ps.panels(len(NEW))
    for (fig, ax), p in zip(figs, NEW):
        draw(ax, lambda k: scratch(p, k, steered=False)[0], "o-", color="k", label="from scratch")
        draw(ax, lambda k: best(f"{fam(0)}_{p}_d{k}")[0], "o-", color=ps.C.blue, label=r"rung 0: $ee\to u\bar u$")
        draw(ax, lambda k: best(f"{fam(1)}_{p}_d{k}")[0], "o-", color=cols[1], label=f"rung 1: {RUNG_ADDS[1]}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D$"); ax.set_ylabel(YLAB)
        ps.process_label(ax, LAB[p])
        ps.make_room(ax)
    ps.shared_legend(figs[0][0], figs[0][1], ncol=2)
    ps.save_panels(figs, os.path.join(ROOT, "analysis", "transfer", "figs", "rung_grid_new"))
