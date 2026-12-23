"""Shared figure style for Foundational_Amplitudes.

Every plotting script in this repo imports this module and uses `figure()` + `save()`.
Importing it applies the style; you do not need to call `use()` yourself.

    import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plot_style as ps

    fig, (axL, axR) = ps.figure(ncols=2)
    axL.plot(x, y, color=ps.C.blue, label="base")
    axL.legend()
    ps.process_label(axL, r"$e^+e^-\to u\bar u gg$")
    ps.save(fig, "analysis/divergences/figs/l2_uugg_perdecade")

WHY THESE CHOICES

Size. THE PLOT BOX IS THE FIXED QUANTITY. Every axes is drawn at exactly PLOT_W_IN x
PLOT_H_IN, in every figure, whatever grid it sits in; the CANVAS is then computed from the
measured decorations. So a colourbar, a long y-label, rotated ticks, an outside legend or
scientific-notation tick labels all grow the canvas and none of them can shrink a plot. A
1-column figure is a ~3.4in-wide canvas centred on the page, not a stretched 6.5in one.

Do not use tight_layout or constrained_layout for sizing. They distribute a FIXED canvas
among the axes, which makes the plot box a residual: add a colourbar and the plot shrinks.
`layout()` (called by `save()`) does the opposite and is what keeps the set coherent.

Because the saved width varies, figures are included in LaTeX at their NATURAL size
(`\includegraphics{f.pdf}`, no `width=`). That keeps the scale factor exactly 1.000, so 11pt
in the figure prints as 11pt on the page. Forcing `width=\textwidth` on a 3.4in figure would
blow it up 2x and print its labels at 21pt.

Font. cmr10 is Computer Modern Roman, the document's own body font, so figure text is
typographically identical to the surrounding prose. cmr10 has no glyph for U+2212 MINUS,
hence `axes.unicode_minus = False`.

One size everywhere. Titles, labels, ticks, legend and annotations are all BASE_PT. Crowded
tick labels are fixed by using fewer ticks, not by shrinking the font.

THE STYLE RULES THESE FIGURES FOLLOW (see .claude/skills/figure-style/SKILL.md)

The figures are minimal and self-contained. No titles or suptitles: the explanation lives in
the LaTeX caption and body text, never in the figure. The only text allowed inside the axes
is the process label (`process_label`), and, very rarely, a label for a line that cannot go
in the legend. Everything drawn must be identifiable from the legend, which means no
unlabeled guide lines, no unlabeled shaded bands, no arrows or circles pointing at features,
and no parenthetical reading instructions like "(higher = better)" or "(IR<->bulk)" in axis
labels. If a metric needs explaining, put its formula on the axis instead of prose.
"""
from __future__ import annotations

import json
import os
import sys
import re
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# --- geometry ---------------------------------------------------------------

#: \textwidth of docs/results.tex, in inches (11pt article, margin=1in -> 469.755pt).
TEXTWIDTH_IN = 6.5

#: How wide a figure may actually be. NOT \textwidth: a figure is allowed to overhang the
#: MARGINS, which are 1in of blank paper on each side of an 8.5in page, and it is centred on
#: the text block so it overhangs both equally. What it may not do is run off the PAPER, which
#: is where content is genuinely lost. 8.2in leaves ~0.15in of paper each side.
#:
#: This is the trade, chosen deliberately: two panels side by side, each at the standard plot
#: box, come to ~7.9in once both carry a colourbar. Holding them to 6.5in would mean either
#: shrinking the plots (which the invariant forbids) or stacking them one per line (which makes
#: a set of maps three pages long). Overhanging the margin costs nothing but white space.
MAX_FIG_IN = 8.2

#: Body font size of docs/results.tex. Figures use this everywhere.
BASE_PT = 11

#: Width:height every DATA PANEL is drawn at, whatever grid it sits in. This is the number
#: that makes the figures look like a set: one cell of a 3x2 has the same shape as a lone 1x1.
PANEL_ASPECT = 1.25

# --- THE INVARIANT ----------------------------------------------------------
#
# THE PLOT BOX IS A CONSTANT. Every axes in every figure is drawn at exactly
# PLOT_W_IN x PLOT_H_IN, and the CANVAS is computed from it: canvas = plot boxes + whatever
# the decorations measure. Decorations are therefore free -- a colourbar, a long y-label,
# rotated ticks, an outside legend, scientific-notation tick labels all grow the canvas and
# NONE of them can change the size of a plot.
#
# This is the third attempt at this and the first one that can actually hold, so it is worth
# being explicit about why the other two could not:
#
#   v1: figure pinned at \textwidth, panel = whatever was left after decorations.
#   v2: panel "enforced" by measuring and solving for the figure size -- but the solve was
#       CAPPED at \textwidth, so the instant the decorations did not fit, the cap bound and
#       the plot box silently absorbed the difference again. Same bug, one level down: fig 2
#       (no colourbars) got 2.35in plots and fig 3 (a colourbar per panel) got 1.95in plots,
#       on the same page.
#
# Both failed the same way: the plot box was a RESIDUAL. Anything competing for width won,
# and the plot paid. Worse, the workaround for a cramped figure was always to move a
# decoration somewhere else (legend outside, colourbar to the bottom, colourbar to an inset on
# top), which traded a size inconsistency for a PLACEMENT inconsistency -- and made both
# visible in the same document.
#
# Here the plot box is an input, not an output. Nothing negotiates with it.
#
# The value is set by the worst case that must still fit \textwidth: a 2-column figure whose
# columns each carry their own y-label and scientific-notation tick labels. Measured, that
# leaves ~2.25-2.4in per plot; see _fits_textwidth() which asserts it rather than trusting
# this comment. A 1-column figure is then a ~3.4in-wide canvas centred on the page, NOT a
# stretched 6.5in one -- that is the price of a plot being the same size wherever it appears.
PLOT_W_IN = 2.40
PLOT_H_IN = PLOT_W_IN / PANEL_ASPECT

#: A colourbar is allocated its own strip beside the plot; it never comes out of the plot box.
CBAR_W_IN = 0.13
CBAR_GAP_IN = 0.12

#: Gap between adjacent plot boxes, on top of whatever tick labels each one needs.
COL_GAP_IN = 0.10
ROW_GAP_IN = 0.10

#: Minimum outer margin, so the axes frame is never clipped by the canvas edge.
SPINE_PAD_IN = 0.03

def figsize(ncols: int = 1, nrows: int = 1, width: float | str = "full",
            shared_y: bool = False) -> tuple[float, float]:
    """Provisional canvas for an `ncols` x `nrows` grid of standard plot boxes.

    Only a STARTING size: `layout()` measures the real decorations and sets the final canvas.
    Nothing downstream depends on this being right, which is the point -- the previous design
    had a fitted decoration model here and every figure the model did not anticipate came out
    at the wrong plot size.
    """
    frac = {"full": 1.0, "half": 0.49}.get(width, width)
    w = ncols * PLOT_W_IN + (0.35 if shared_y else 0.85) * ncols + 0.30
    h = nrows * PLOT_H_IN + 0.60 * nrows + 0.15
    return (round(min(w, TEXTWIDTH_IN * float(frac)), 2), round(h, 2))


def _is_3d(ax) -> bool:
    """A 3-D axes. Its window extent is the projection's bounding square, not a plot box."""
    return hasattr(ax, "get_proj")


def _is_cbar(ax) -> bool:
    return ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None


def _data_axes(fig):
    """The axes that hold data: everything except colourbars, spacers and empty cells."""
    out = []
    for ax in fig.axes:
        if _is_cbar(ax) or not ax.get_visible():
            continue
        if not (ax.lines or ax.collections or ax.images or ax.patches or ax.get_legend()):   # a legend cell is a cell
            continue
        out.append(ax)
    return out


def _decor_in(ax, renderer, dpi):
    """Inches of decoration (ticks, labels) on each side of the plot box: L, R, B, T."""
    ab = ax.get_window_extent()
    try:
        tb = ax.get_tightbbox(renderer)
    except Exception:
        return (0.0, 0.0, 0.0, 0.0)
    if tb is None:
        return (0.0, 0.0, 0.0, 0.0)
    return (max(0.0, (ab.x0 - tb.x0)) / dpi, max(0.0, (tb.x1 - ab.x1)) / dpi,
            max(0.0, (ab.y0 - tb.y0)) / dpi, max(0.0, (tb.y1 - ab.y1)) / dpi)


def _cbar_owner_map(fig, data_axes, dpi):
    """Map each colourbar axes to the data axes it sits beside, and its width in inches."""
    out = {}
    for cb in fig.axes:
        if not _is_cbar(cb) or not cb.get_visible():
            continue
        cbb = cb.get_window_extent()
        bar = getattr(cb, "_colorbar", None)
        horiz = getattr(bar, "orientation", "vertical") == "horizontal"
        best, bestd = None, None
        for ax in data_axes:
            ab = ax.get_window_extent()
            if horiz:
                # A horizontal bar belongs to the axes ABOVE it, in the same column. Scoring it
                # with the vertical rule (bar's left edge vs the axes' right edge) systematically
                # picked the column to the LEFT, which put all three of heldout_resid's bars
                # under column 0 and left the right column bare.
                d = (abs(0.5 * (cbb.x0 + cbb.x1) - 0.5 * (ab.x0 + ab.x1))
                     + abs(ab.y0 - cbb.y1))
            else:
                d = abs(cbb.x0 - ab.x1) + abs(cbb.y0 - ab.y0)
            if bestd is None or d < bestd:
                best, bestd = ax, d
        if best is None:
            continue
        try:
            tb = cb.get_tightbbox(fig.canvas.get_renderer())
            extent = ((tb.y1 - tb.y0) if horiz else (tb.x1 - tb.x0)) / dpi
        except Exception:
            extent = CBAR_W_IN
        out.setdefault(best, []).append((cb, max(CBAR_W_IN, extent), horiz))
    return out


def layout(fig, max_iter: int = 3) -> None:
    """Give every plot box exactly PLOT_W_IN x PLOT_H_IN and size the canvas around it.

    This replaces tight_layout/constrained_layout for sizing. Those engines distribute a FIXED
    canvas among the axes, which is precisely the behaviour that made the plot box a residual:
    add a colourbar and the plot shrinks. Here the plot boxes are placed at a fixed physical
    size and the canvas is whatever the measured decorations require.

    Skipped for 3-D and fixed-aspect axes, whose extent is not a data rectangle.
    """
    # Clear first: layout() returns early for 3-D, fixed-aspect and empty figures, and a
    # stale grid left over from an earlier call would be read by the empty-cell check as
    # if it described this one.
    fig._ps_grid = None
    if any(_is_3d(ax) for ax in fig.axes):
        return
    axes = _data_axes(fig)
    if not axes:
        return
    for ax in axes:
        try:
            if ax.get_aspect() != "auto":
                return
        except Exception:
            return

    dpi = fig.dpi
    pad = [0.0, 0.0, 0.0, 0.0]      # extra outer margin L,R,B,T discovered from overhang
    for _ in range(max_iter):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        cbars = _cbar_owner_map(fig, axes, dpi)

        # Grid from the SUBPLOTSPEC where there is one. Inferring it from positions is not
        # safe: `fig.colorbar(ax=...)` shrinks its parent before layout runs, which moved one
        # panel of a 1x2 down and made this read a 2-row grid. Position is kept only as the
        # fallback for hand-placed axes, which have no spec to ask.
        spec = {}
        for ax in axes:
            cell = getattr(ax, "_ps_cell", None)
            if cell is not None:
                spec[ax] = cell
                continue
            try:
                ss = ax.get_subplotspec()
                spec[ax] = (ss.rowspan.start, ss.colspan.start) if ss is not None else None
            except Exception:
                spec[ax] = None
        # All-identical specs mean the colourbar re-parenting above has flattened them; that is
        # not a 1x1 grid, it is a destroyed one. Fall through to positions.
        if len(axes) > 1 and len(set(spec.values())) == 1:
            spec = {ax: None for ax in axes}
        if all(v is not None for v in spec.values()):
            rs = sorted({v[0] for v in spec.values()})
            cs = sorted({v[1] for v in spec.values()})
            row_of = {ax: rs.index(spec[ax][0]) for ax in axes}
            col_of = {ax: cs.index(spec[ax][1]) for ax in axes}
            nrows, ncols = len(rs), len(cs)
        else:
            xs = sorted({round(ax.get_window_extent().x0 / dpi, 1) for ax in axes})
            ys = sorted({round(ax.get_window_extent().y0 / dpi, 1) for ax in axes}, reverse=True)
            col_of = {ax: xs.index(round(ax.get_window_extent().x0 / dpi, 1)) for ax in axes}
            row_of = {ax: ys.index(round(ax.get_window_extent().y0 / dpi, 1)) for ax in axes}
            ncols, nrows = len(xs), len(ys)

        L = [0.0] * ncols; R = [0.0] * ncols
        B = [0.0] * nrows; T = [0.0] * nrows
        dec = {}
        for ax in axes:
            l, r, b, t = _decor_in(ax, rend, dpi)
            # a y label taller than its box sets the row's edge itself: its glyphs reach past its text extent, so
            # it gets the spine pad beyond it (cold read 2026-12-14: paper_target_med's label clipped at the top)
            try:
                yl, ab = ax.yaxis.label.get_window_extent(rend), ax.get_window_extent()
                if ax.yaxis.label.get_text() and yl.y1 > ab.y1:
                    t, b = t + SPINE_PAD_IN, b + SPINE_PAD_IN
                # the same on its own side: a rotated label's superscripts reach past its measured extent
                # (D941 cold read: the ^2 of |M|^2_pred cut at the canvas's left edge in paper_target_med)
                if ax.yaxis.label.get_text():
                    l = l + SPINE_PAD_IN
                # the x label's descenders likewise (fgft_target_best_val 2026-12-15: the g of "training step" on the
                # canvas's bottom edge in a scaled two-row grid)
                if ax.xaxis.label.get_text():
                    b = b + SPINE_PAD_IN
                # a tick label at the top of the box (a log axis ending on 10^k): its superscript reaches past its
                # extent too (fifth cold read of storyline4b 2026-12-14: 10^5 cut at the canvas's top edge)
                if any(tl.get_text() and tl.get_window_extent(rend).y1 > ab.y1 for tl in ax.get_yticklabels()):
                    t = t + SPINE_PAD_IN
            except Exception:
                pass
            dec[ax] = (l, r, b, t)
            mine = cbars.get(ax, [])
            ex_r = sum(w + CBAR_GAP_IN for _, w, hz in mine if not hz)
            ex_b = sum(w + CBAR_GAP_IN for _, w, hz in mine if hz)
            c, rw = col_of[ax], row_of[ax]
            L[c] = max(L[c], l); R[c] = max(R[c], r + ex_r)
            B[rw] = max(B[rw], b + ex_b); T[rw] = max(T[rw], t)

        # A figure-level legend is paid for by the canvas, never by the plots.
        # Which SIDE a figure legend is on is measured, not declared. Trusting
        # A declared side (the old `_ps_legend_side`, set only by ps.shared_legend) reserved
        # a top strip for
        # make_ir.py's raw `fig.legend(loc="outside lower center")`, leaving 0.36in of dead
        # white space at the top and printing the legend over the bottom colourbar.
        fh_now = fig.get_size_inches()[1]
        top_leg = bot_leg = 0.0
        for lg in fig.legends:
            try:
                lb = lg.get_window_extent(rend)
            except Exception:
                continue
            h = lb.height / dpi + 0.10
            if 0.5 * (lb.y0 + lb.y1) / dpi >= 0.5 * fh_now:
                top_leg = max(top_leg, h)
            else:
                bot_leg = max(bot_leg, h)
        leg_h = top_leg + bot_leg

        # Floor the OUTER margins: with nothing decorating that side the plot box lands
        # exactly on the canvas edge and the deliberate full-box frame (axes.spines.top) is
        # clipped away -- measured as a missing top spine on hpo_optima_summary.
        L[0] = max(L[0], SPINE_PAD_IN) + pad[0]
        R[ncols - 1] = max(R[ncols - 1], SPINE_PAD_IN) + pad[1]
        B[nrows - 1] = max(B[nrows - 1], SPINE_PAD_IN) + pad[2]
        T[0] = max(T[0], SPINE_PAD_IN) + pad[3]
        col_w = [L[c] + PLOT_W_IN + R[c] for c in range(ncols)]
        hm = {ax: PLOT_H_IN * getattr(ax, "_ps_h_mult", 1.0) for ax in axes}   # a box plot's taller plot, one row per group
        rh = [max(hm[a] for a in axes if row_of[a] == r) for r in range(nrows)]
        row_h = [B[r] + rh[r] + T[r] for r in range(nrows)]
        W = sum(col_w) + COL_GAP_IN * (ncols - 1)
        H = sum(row_h) + ROW_GAP_IN * (nrows - 1) + leg_h
        if not (0.5 < W < 40 and 0.5 < H < 40):
            return
        fig.set_size_inches(W, H, forward=True)

        # Place every plot box explicitly, in figure fractions of the new canvas.
        x_off = [sum(col_w[:c]) + COL_GAP_IN * c for c in range(ncols)]
        y_off = [sum(row_h[:r]) + ROW_GAP_IN * r for r in range(nrows)]
        for ax in axes:
            c, rw = col_of[ax], row_of[ax]
            x0 = x_off[c] + L[c]
            y0 = H - top_leg - (y_off[rw] + row_h[rw]) + B[rw]
            ax.set_position([x0 / W, y0 / H, PLOT_W_IN / W, hm[ax] / H])
            # Colourbars ride alongside in their allocated strip.
            cx = x0 + PLOT_W_IN + CBAR_GAP_IN
            # Below this axes' OWN x tick labels and xlabel, not below its box -- otherwise
            # the bar lands on top of them and its label hangs off the canvas, which the
            # overhang pass then "fixes" by growing the figure on every iteration.
            cy = y0 - dec[ax][2] - CBAR_GAP_IN - CBAR_W_IN
            for cb, w, hz in cbars.get(ax, []):
                if hz:
                    # A horizontal bar belongs UNDER its plot, spanning it, and is paid for out
                    # of the row's bottom margin. Forcing it into the vertical strip turned it
                    # into a 0.13x0.01in sliver floating above the panels and blew the canvas
                    # out to 10.85in.
                    cb.set_position([x0 / W, cy / H, PLOT_W_IN / W, CBAR_W_IN / H])
                    cy -= w + CBAR_GAP_IN
                else:
                    cb.set_position([cx / W, y0 / H, CBAR_W_IN / W, PLOT_H_IN / H])
                    cx += w + CBAR_GAP_IN
        fig._ps_grid = (nrows, ncols, len(axes))
        # Anything still hanging off the canvas becomes outer margin on the next pass. The
        # plot boxes are never touched: an overhang costs canvas, like every other decoration.
        # (A colourbar's tick labels can reach a little above the bar, which the per-axes
        # tightbbox does not see because the colourbar is a separate axes.)
        fig.canvas.draw()
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        over = [max(0.0, -tb.x0), max(0.0, tb.x1 - W), max(0.0, -tb.y0), max(0.0, tb.y1 - H)]
        if max(over) < 0.01:
            return
        pad = [pad[i] + over[i] for i in range(4)]


def _fits_textwidth(verbose: bool = True) -> bool:
    """Assert the standard plot box still fits \textwidth in the WORST 2-column case.

    The worst case is two columns each carrying their own y-label and 4-character
    scientific-notation tick labels. If this fails, PLOT_W_IN is too big and SOME figure would
    have to break the invariant -- which is exactly how the previous two designs died, so it
    is checked rather than asserted in a comment.
    """
    import matplotlib.pyplot as _plt
    import numpy as _np
    fig, axes = _plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax in axes:
        ax.plot([1e-6, 1e-1], [1e-9, 1e-2])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$y_{\min}$")
        ax.set_ylabel(r"MSE$(\Delta\log|\mathcal{M}|^2)$")
    layout(fig)
    w = fig.get_size_inches()[0]
    _plt.close(fig)
    if verbose:
        print(f"worst-case 2-column canvas: {w:.2f}in (limit {MAX_FIG_IN})"
              f" -> {'OK' if w <= MAX_FIG_IN + 0.01 else 'TOO WIDE, reduce PLOT_W_IN'}")
    return w <= MAX_FIG_IN + 0.01


def _measure_panels(grids=((1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2))) -> None:
    """Print the achieved plot box per grid. Every row must read PLOT_W_IN x PLOT_H_IN."""
    import matplotlib.pyplot as _plt
    print(f"target {PLOT_W_IN:.2f}x{PLOT_H_IN:.2f}in")
    for nc, nr in grids:
        fig, _ = figure(ncols=nc, nrows=nr, squeeze=False)
        for ax in fig.axes:
            ax.plot([1, 2], [1, 2])
            ax.set_xlabel("x"); ax.set_ylabel("y")
        layout(fig)
        fig.canvas.draw()
        bb = fig.axes[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fw, fh = fig.get_size_inches()
        print(f"  {nc}x{nr}: canvas={fw:.2f}x{fh:.2f}  plot={bb.width:.2f}x{bb.height:.2f}")
        _plt.close(fig)


# --- colour -----------------------------------------------------------------

# Okabe-Ito, the standard colourblind-safe qualitative palette. Ordered so the first
# two (blue, vermillion) carry the usual baseline-vs-treatment contrast and stay
# distinguishable in greyscale.
C = SimpleNamespace(
    blue="#0072B2",
    vermillion="#D55E00",
    green="#009E73",
    orange="#E69F00",
    sky="#56B4E9",
    purple="#CC79A7",
    yellow="#F0E442",
    grey="#555555",
)

#: Cycle order for successive plot calls.
CYCLE = [C.blue, C.vermillion, C.green, C.orange, C.purple, C.sky, C.grey]

#: Sequential colormap for heatmaps / 2-D surfaces.
CMAP = "viridis"

#: Diverging colormap, for quantities with a meaningful zero (e.g. log ratios).
CMAP_DIV = "RdBu_r"


def sequence(n: int, cmap: str = "viridis", lo: float = 0.10, hi: float = 0.88) -> list:
    """`n` colours along a perceptually-ordered ramp, for series with a natural ORDER.

    Use for an ordered sweep (gamma = 1, 2, 3, 5, 10; dataset size; fraction f), where the
    qualitative palette `C` would hide the ordering. Endpoints are trimmed to keep both ends
    readable on white.
    """
    cm = plt.get_cmap(cmap)
    if n == 1:
        return [cm(0.5)]
    return [cm(lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def use() -> None:
    """Apply the style. Called automatically on import."""
    mpl.rcParams.update({
        # --- typography: one family, one size, matching 11pt Computer Modern body text
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,          # cmr10 lacks U+2212
        "font.size": BASE_PT,
        "axes.titlesize": BASE_PT,
        "axes.labelsize": BASE_PT,
        "xtick.labelsize": BASE_PT,
        "ytick.labelsize": BASE_PT,
        "legend.fontsize": BASE_PT,
        "figure.titlesize": BASE_PT,

        # --- geometry
        "figure.figsize": figsize(1, 1),
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "figure.constrained_layout.use": False,   # layout() owns the geometry, not an engine

        # --- axes: light, unobtrusive frame; grid is a reading aid, not a feature
        "axes.prop_cycle": mpl.cycler(color=CYCLE),
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.linewidth": 0.8,
        # Full box frame, as in the reference paper: all four spines drawn. The reference
        # draws the enclosing LINES only -- tick marks stay on the left and bottom, where the
        # numbers are. Mirroring ticks onto the top and right edges is a different choice and
        # was never asked for; it just adds clutter to every panel.
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.top": False,
        "ytick.right": False,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,

        # --- lines and markers
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "errorbar.capsize": 2.5,

        # --- ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # --- legend: no frame, so it sits on the plot without boxing it in
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.4,
        "legend.labelspacing": 0.3,

        # --- output
        # NOT "tight". bbox="tight" crops the canvas to its content, so a figure built at
        # 6.5in saves at ~6.19in; \includegraphics[width=\textwidth] then scales it back UP to
        # 6.5in and its 11pt text prints at 11.6pt. A figure whose legend overhangs saves at
        # 7.28in and is scaled DOWN to 9.8pt. Measured across the included set, that was a 19%
        # spread in effective font size -- which is exactly what "figures should look like a
        # set, text the same size as the body" rules out. Saving the full canvas makes the
        # scale factor exactly 1.000, and makes overhang show up as visible clipping instead
        # of a silent rescale on the page.
        "savefig.bbox": None,
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


use()


# --- construction and output -------------------------------------------------

def figure(ncols: int = 1, nrows: int = 1, width: float | str = "full", **kwargs):
    """`plt.subplots` at the repo's standard width and aspect for this grid.

    `width="half"` for a figure that LaTeX will include at 0.49\textwidth beside another.
    Returns whatever `plt.subplots` returns: `(fig, ax)` for a single panel,
    `(fig, axes)` otherwise.
    """
    # sharey changes the width budget, so the derived height must know about it.
    kwargs.setdefault("figsize", figsize(ncols, nrows, width,
                                         shared_y=bool(kwargs.get("sharey"))))
    fig, axes = plt.subplots(nrows, ncols, **kwargs)
    tag_grid(fig, nrows, ncols)
    return fig, axes


def panels(n: int, **kwargs):
    """`n` INDEPENDENT one-plot figures, to be included side by side in one LaTeX figure.

    Use this whenever the panel count does not fill a rectangle -- in practice, any 3. A 3-panel
    set forced into a 2x2 leaves a hole where the fourth would go, and that hole is the single
    most-remarked-on defect in this document's figures. Emitting three separate files and
    letting LaTeX pack them (two on the first line, the third centred under them) is what the
    same three plots would have looked like had they been written as three figures, which is
    what they are.

        figs = ps.panels(3)
        for (fig, ax), d in zip(figs, datasets):
            ax.plot(...)
        ps.save_panels(figs, "analysis/divergences/figs/my_set")

    Each panel carries its own axis labels, its own legend and its own colourbar; nothing is
    shared, because sharing is what forced them into one canvas in the first place.
    """
    return [figure(**kwargs) for _ in range(n)]


#: Suffixes for the files `save_panels` writes. `_a`, `_b`, ... so the LaTeX include order is
#: obvious and a caption can say "(a)", "(b)", "(c)" without counting.
PANEL_SUFFIXES = "abcdefghij"


def save_panels(figs, base: str, repo: str | None = None) -> list:
    """Save each of `figs` as `<base>_a`, `<base>_b`, ... and print the LaTeX to include them.

    `figs` is what `panels()` returned (a list of `(fig, ax)`), or a plain list of figures.
    """
    out = []
    for i, item in enumerate(figs):
        fig = item[0] if isinstance(item, tuple) else item
        fig._ps_extra_warns = [ONE_FILE_WARN]   # recorded in the legend file: send_check refuses a panel file
        out.append(save(fig, f"{base}_{PANEL_SUFFIXES[i]}", repo=repo))
    stem = os.path.basename(base)
    rows = [PANEL_SUFFIXES[i:min(i + 2, len(figs))] for i in range(0, len(figs), 2)]
    body = " \\\\[1ex]\n  ".join(
        "\\hfill".join(f"\\includegraphics{{{stem}_{s}.pdf}}" for s in row) for row in rows)
    print(f"  LaTeX:\n  \\centering\n  {body}")
    return out


def tag_grid(fig, nrows: int, ncols: int) -> None:
    """Record each axes' (row, col) on the axes itself, for `layout()`.

    Necessary because `fig.colorbar(ax=...)` RE-PARENTS its parent axes into a fresh 1x1
    gridspec: after adding a colourbar to each cell of a 2x2, all four report subplotspec
    (0, 0), and any grid inferred from the spec collapses to a single cell. Positions are no
    better -- a colourbar shrinks and shifts its parent before layout ever runs. The only
    reliable moment is creation, so the grid is recorded there.

    Producers that build their own GridSpec should call this after adding their subplots.
    """
    for i, ax in enumerate(fig.axes[:nrows * ncols]):
        ax._ps_cell = (i // ncols, i % ncols)


def process_label(ax, text: str, loc: str = "upper right", **kwargs):
    """Put the process label inside the axes: the one annotation a figure may carry.

    This replaces the title. Use it to say WHICH process is shown, e.g.
    `process_label(ax, r"$e^+e^-\\to u\\bar u gg$")`. Do not use it to explain the plot.
    """
    xy = {
        "upper left": (0.03, 0.97, "left", "top"),
        "upper right": (0.97, 0.97, "right", "top"),
        "lower left": (0.03, 0.03, "left", "bottom"),
        "lower right": (0.97, 0.03, "right", "bottom"),
    }[loc]
    kwargs.setdefault("fontsize", BASE_PT)
    lbl = ax.text(xy[0], xy[1], text, transform=ax.transAxes,
                  ha=xy[2], va=xy[3], **kwargs)
    ax._ps_label = lbl          # make_room() keeps data out from under it
    return lbl


def hist_ratio(ax, h=0.25):
    """The ratio panel under a histogram, `h` of the plot box's height (a quarter, the papers' layout:
    analysis/catalog_v4/paper_sec3_figs, analysis/data_saving/example_reruns, tools/kit_vs_mlp), sharing its x axis.
    The histogram keeps no x tick labels; set the x label on the returned ratio axes."""
    r = ax.inset_axes([0, -(h + 0.06), 1, h], sharex=ax)
    r._ps_ratio = True          # save() warns on any other axes labelled as a ratio to the truth
    ax.tick_params(labelbottom=False)
    return r


def ratio_range(rats):
    """The pred/true range its own data sets: the smallest to the largest ratio over every bin with true events, and 1
    (Joaquin 2026-12-08: "The y lims of the ratio plots again make it impossible to read anything"; a fixed or rounded-up
    width flattened deviations of a few per mille). true_pred_hist adds a small margin."""
    d = np.concatenate([np.asarray(r, float).ravel() for r in rats] + [np.ones(1)])
    d = d[np.isfinite(d)]
    lo, hi = float(d.min()), float(d.max())
    if hi - lo < 2e-4:   # every ratio at 1: a span the tick labels can still tell apart
        lo, hi = min(lo, 1 - 1e-4), max(hi, 1 + 1e-4)
    return (lo, hi)


#: the legend entry of the frame-edge markers of a log ratio panel (bins with true events and no predicted one)
NO_PRED_LABEL = "arm predicting none in the bin"
#: the legend entry of a ratio bin drawn as a dot (no ratio bin on either side of it; check_caption refuses "ratio" in a label)
LONE_LABEL = "isolated bin"   # final cold read 2026-12-14: "bin with no bin beside it" did not read
#: a log ratio panel is drawn at RATIO_TALL_H of its axes, a tick per decade
#: (cold read 2026-12-14: on a quarter-height 1..1e4 panel with ticks 1 and 1e3 a factor-of-3 drift read flat)
RATIO_TALL_H = 0.5


def log_ticks(lo, hi, most=5):
    """The ticks of a log ratio axis over [lo, hi] (true_pred_hist extends it to powers of ten): the powers of ten
    inside it, 1 among them, every k-th past `most` (cold read 2026-12-14: edge ticks '811', '146357.5'; third cold
    read: 1-2-5 ticks on a one-decade panel read linear)."""
    dec = [10.0 ** k for k in range(int(np.ceil(np.log10(lo) - 1e-9)), int(np.floor(np.log10(hi) + 1e-9)) + 1)]
    if len(dec) > most:   # every k-th power, 1 kept
        k = -(-(len(dec) - 1) // (most - 1))
        dec = [v for v in dec if round(np.log10(v)) % k == 0]
    return sorted(set(dec) | {1.0})


def _spread(ticks, fwd, gap=0.25, span=None):
    """The ticks in priority order, each kept only if its position fwd(t) is a `gap` share of their span (or of
    `span`, in fwd units) from every kept one (a quarter-height ratio panel has room for about three labels)."""
    z = {t: float(fwd(t)) for t in ticks}
    span = span or (max(z.values()) - min(z.values())) or 1.0
    kept = []
    for t in ticks:
        if t not in kept and all(abs(z[t] - z[u]) >= gap * span for u in kept):
            kept.append(t)
    return sorted(kept)


def _log_tick_labels(ticks, pow_ticks=False):
    """One style per axis (cold read 2026-12-14: '1, 10, 100' beside '10^3, 10^5'): every tick a power of ten and one
    outside 0.01..100 (or `pow_ticks`: one style across a figure set) -> all written 10^k; otherwise each as
    _log_tick_label."""
    pw = all(v > 0 and np.isclose(10 ** round(np.log10(v)), v) for v in ticks)
    if pw and (pow_ticks or any(not 1e-2 <= v <= 1e2 for v in ticks)):
        return [rf"$10^{{{round(np.log10(v))}}}$" for v in ticks]
    return [_log_tick_label(v) for v in ticks]


def _log_tick_label(v):
    if v == 0 or 1e-2 <= v <= 1e2:
        return f"{v:g}"
    return rf"$10^{{{round(np.log10(v))}}}$" if np.isclose(10 ** round(np.log10(v)), v) else f"{v:.2g}"


def ratio_width(rats, q=90):
    """The bulk's width b that scales the asinh ratio axis: the q-th percentile over every bin of |pred/true - 1|,
    rounded up to 1, 2 or 5 x 10^k (Joaquin 2026-11-17: the bulk of the bins sets the scale, one large bin must not
    flatten the rest)."""
    d = np.abs(np.concatenate([np.asarray(r, float).ravel() for r in rats]) - 1)
    d = d[np.isfinite(d)]
    w = max(float(np.percentile(d, q)) if d.size else 0.0, 1e-4)
    k = 10.0 ** np.floor(np.log10(w))
    return next(m * k for m in (1, 2, 5, 10) if m * k >= w * (1 - 1e-9))


#: true_pred_hist: a ratio range more than this many times wider than its data (1 included) is flagged on save
RATIO_SPAN_MAX = 2.5


def ratios_of(models):
    """Per-bin pred/true ratios of `models` (true_pred_hist's dicts), in every bin with true events."""
    out = []
    for m in models:
        q, t = np.asarray(m["pred"], float), np.asarray(m["truth"], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.where(t > 0, q / t, np.nan))
    return out


def true_pred_hist(ax, models, truth=None, ratio="auto", log_ratio=False, xlabel=None, ratio_label=r"$N_{\rm pred}/N_{\rm true}$",
                   beyond="edge", shared_ratios=None, pow_ticks=False, ratio_h=None):
    """True against predicted histograms with the pred/true ratio directly under them on the same x axis
    (hist_ratio): the one layout of the papers' true-vs-predicted figures (analysis/data_saving/example_reruns,
    analysis/catalog_v4/paper_sec3_figs, tools/kit_vs_mlp). `models`: dicts {label, edges, pred, truth, style, n}: one
    model's predicted and true counts on its own edges (the true counts of the same events; the ratio is pred/truth
    per bin, drawn in every bin with true events); `n` its event count, default sum(pred). `truth` = (edges, counts)
    of the truth line, default the first model's. The x range is the union of every filled bin of the truth and of
    every model, and every model is drawn (Joaquin 2026-11-16: "the range should be set to the largest of the two
    ... picking one would hide a problem in the data or prediction"). ratio="auto": an asinh axis centred on 1, linear
    within the bulk's width (ratio_width) and logarithmic beyond, spanning every bin's ratio (ratio_range), so no bin
    is clipped and none flattens the rest; with log_ratio, a log axis over the same bins unless one is 0 (then asinh).
    An explicit `ratio` = (lo, hi) is a linear (or log) axis whose out-of-range ratios are drawn at its edge
    (beyond="edge") or left out (beyond="hide", Joaquin 2026-12-07: edge markers "make it hard to read").
    `shared_ratios`: the per-bin ratios of every panel of a figure (a list of arrays, `ratios_of`); with ratio="auto"
    each panel then takes the same axis, range and ticks (cold read 2026-12-14: Muon figure ticks 0.2, 0, 3.9).
    `pow_ticks`: a log ratio axis labels every tick 10^k, so a set of figures shares one tick style (third cold read
    2026-12-14 of storyline4b).
    Returns the ratio axes."""
    te, tc = truth if truth is not None else (models[0]["edges"], models[0]["truth"])
    # the upper panel is log: an empty bin and the outer edges would drop to the frame floor (cold read 2026-12-18)
    _pos = lambda v: np.where(np.asarray(v, float) > 0, np.asarray(v, float), np.nan)
    te, tc = np.asarray(te, float), np.asarray(tc, float)
    filled = np.flatnonzero(tc)
    lo, hi = te[filled[0]], te[filled[-1] + 1]
    for m in models:
        e, q = np.asarray(m["edges"], float), np.flatnonzero(np.asarray(m["pred"], float))
        if q.size:
            lo, hi = min(lo, e[q[0]]), max(hi, e[q[-1] + 1])
    own = {}   # models with a truth_label carry their own truth (two processes in one figure): one black line each,
    for m in models:   # in the model's line style, in place of the single truth line
        if m.get("truth_label"):
            own.setdefault(m["truth_label"], m)
    if own:
        for lab, m in own.items():
            e, t = np.asarray(m["edges"], float), np.asarray(m["truth"], float)
            f = np.flatnonzero(t)
            lo, hi = min(lo, e[f[0]]), max(hi, e[f[-1] + 1])
            ax.stairs(_pos(t), e, color="k", label=lab, zorder=5, baseline=None,   # solid: a process is told by line width (storyline4b)
                      **({"lw": m["style"]["lw"]} if "lw" in m.get("style", {}) else {}))   # a process told by line width
    else:
        ax.stairs(_pos(tc), te, color="k", label="truth", zorder=5, baseline=None)   # first in the legend, on top of the predictions
    rats = []
    for m in models:
        e, q, t = np.asarray(m["edges"], float), np.asarray(m["pred"], float), np.asarray(m["truth"], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rats.append(np.where(t > 0, q / t, np.nan))   # every bin with true events
    auto = ratio == "auto"
    pos = np.concatenate([x[np.isfinite(x)] for x in rats])
    # a bin with true events and no prediction: on a log axis a marker on the frame's bottom edge, named in the legend
    # (cold read 2026-12-14: a "0" tick on a log axis reads as a broken axis)
    zero = log_ratio and (pos <= 0).any()
    if zero:
        auto, ratio = True, "auto"
    # a model's "pred_lo"/"pred_hi" (e.g. the lowest and highest seed's counts, D254): a shaded ratio band under its line
    with np.errstate(divide="ignore", invalid="ignore"):
        bands = [(np.where(np.asarray(m["truth"], float) > 0, np.asarray(m[k], float) / np.asarray(m["truth"], float), np.nan))
                 for m in models if "pred_lo" in m for k in ("pred_lo", "pred_hi")]
    if auto:
        ratio = ratio_range(shared_ratios or rats + bands)    # every bin with true events inside the frame
        if log_ratio:   # the positive ratios and 1, no mirrored half (cold read 2026-12-14: an empty 1e-5..1 band)
            p = np.concatenate([x[np.isfinite(x) & (x > 0)] for x in (shared_ratios or rats)] + [np.ones(1)])
            # out to the enclosing powers of ten, so every panel carries a tick per decade on each side of 1 its data
            # reaches (third cold read 2026-12-14: a 1..3.7 panel ticked 1, 2 read linear; 0.024 had no tick below 1)
            # a side whose data stays within half a decade of 1 keeps its data edge (no empty decade below a
            # 0.95..3.7 panel); a panel with neither side past it goes to 10 so it carries a tick besides 1
            # a side that already holds a power of ten between its data edge and 1 keeps its data edge (cold read
            # 2026-12-15: 0.073 widened to 0.01 left the 10^-2 decade empty); one that holds none goes out to the next
            # power, so it still carries a tick besides 1 (less than a decade without data)
            def ext(v, below):
                if abs(np.log10(v)) <= 0.5:
                    return v
                inner = 10.0 ** (np.ceil(np.log10(v) - 1e-9) if below else np.floor(np.log10(v) + 1e-9))
                if (inner < 1.0) if below else (inner > 1.0):
                    return v
                return 10.0 ** (np.floor(np.log10(v) + 1e-9) if below else np.ceil(np.log10(v) - 1e-9))
            ratio = (ext(float(p.min()), True), ext(max(ratio[1], 1.0), False))
            if ratio[0] > 10 ** -0.5 and ratio[1] < 10 ** 0.5:
                ratio = (ratio[0], 10.0)
    # every log ratio panel at RATIO_TALL_H (third cold read 2026-12-14: one tick style and height across a set, a
    # quarter-height panel under a tall histogram read squeezed)
    tall = log_ratio and auto
    rh = ratio_h or (RATIO_TALL_H if tall else 0.25)   # ratio_h: one panel height across a set mixing linear and log ratios
    r = hist_ratio(ax, rh)
    any_lone, thin = False, []
    for m, rat in zip(models, rats):
        st = m.get("style", {})
        ax.stairs(_pos(m["pred"]), np.asarray(m["edges"], float), label=m["label"], baseline=None, **st)
        # beyond explicit limits: drawn at the edge ("edge"), or left out ("hide": the caller names those bins)
        rr = np.where(rat > 0, rat, np.nan) if zero else rat if auto else np.clip(rat, *ratio) if beyond == "edge" else np.where((rat < ratio[0]) | (rat > ratio[1]), np.nan, rat)
        r.stairs(rr, np.asarray(m["edges"], float), baseline=None, **st)
        if "pred_lo" in m:   # the band in the line's colour, behind the lines
            tt = np.asarray(m["truth"], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                blo, bhi = (np.where(tt > 0, np.asarray(m[k], float) / tt, np.nan) for k in ("pred_lo", "pred_hi"))
            r.stairs(bhi, np.asarray(m["edges"], float), baseline=blo, fill=True, alpha=0.25, lw=0,
                     color=st.get("color", "k"), zorder=0)
        e = np.asarray(m["edges"], float)
        f = np.isfinite(rr) & ((rr > 0) if log_ratio else True)
        lone = f & ~np.r_[False, f[:-1]] & ~np.r_[f[1:], False]   # a bin with no ratio either side: a marker, so a lone
        if lone.any():                                            # segment reads as one bin, not a clipped line
            any_lone = True
            r.plot((e[:-1][lone] + e[1:][lone]) / 2, rr[lone], ls="None", marker="o", ms=2.5,
                   color=st.get("color", "k"), zorder=st.get("zorder", 2))
    if any_lone:
        ax.plot([], [], ls="None", marker="o", ms=2.5, color=C.grey, label=LONE_LABEL)   # in that arm's colour
    r.axhline(1, color="k", lw=0.8)                     # the truth line, as thin as the papers' ratio reference
    if not auto:
        dlo, dhi = ratio_range(rats)
        wide = (np.log(ratio[1] / ratio[0]) / max(np.log(dhi / dlo), 1e-12) if log_ratio and ratio[0] > 0 and dlo > 0
                else (ratio[1] - ratio[0]) / (dhi - dlo))
        if wide > RATIO_SPAN_MAX:   # a fixed range far wider than the data flattens it (Joaquin 2026-12-08)
            ax.figure._ps_extra_warns = getattr(ax.figure, "_ps_extra_warns", []) + [
                f"ratio panel {ratio[0]:g}-{ratio[1]:g} is {wide:.0f}x wider than its data ({dlo:.4g}-{dhi:.4g}): "
                "leave ratio='auto' so the range follows the data"]
        fin = np.concatenate([x[np.isfinite(x)] for x in rats])
        cut = int(((fin < ratio[0]) | (fin > ratio[1])).sum())
        if cut and beyond == "edge":   # every bin inside the frame, no edge markers (Joaquin 2026-12-07)
            ax.figure._ps_extra_warns = getattr(ax.figure, "_ps_extra_warns", []) + [
                f"ratio panel {ratio[0]:g}-{ratio[1]:g} puts {cut} bin(s) on its edge (data {fin.min():.4g}-"
                f"{fin.max():.4g}): leave ratio='auto' so every bin is inside the frame"]
    if log_ratio:
        r.set_yscale("log")
        # past the enclosing powers by 8% of the span (at least a fifth of a decade), so a bin on the end value clears the
        # frame (final cold read 2026-12-14: on a 6-decade panel a fifth of a decade put ratios of 1.02 on the frame, read as clipped)
        pad = min(3.0, max(1.6, 10.0 ** (0.08 * np.log10(ratio[1] / ratio[0]))))   # under half a decade: no empty decade
        lo_f = ratio[0] / pad
        if zero:   # a band under the lowest ratio, one marker row per arm empty somewhere (fourth cold read 2026-12-14:
            # rows inside the data range read as ratio values); its share of the panel from the panel's height
            k = int(sum((x == 0).any() for x in rats))
            h_pt = (ax.get_position().height * ax.figure.get_figheight() * 72 * getattr(ax, "_ps_h_mult", 1.0)
                    * rh)
            F = min(0.3, (3 + 3.2 * k) / max(h_pt, 1.0))
            # the band ends a pad under the lowest ratio, cut off from the ratio axis by a line, with no ratio tick in it
            # (final cold read 2026-12-14: a marker at 1e-3.5 read as a ratio value)
            L, H = np.log10(ratio[0] / pad), np.log10(ratio[1] * pad)
            lo_f = 10.0 ** ((L - F * H) / (1 - F))
            r.axhline(10.0 ** L, color="0.4", lw=0.6, zorder=5)
        r.set_ylim(lo_f, ratio[1] * pad)
        ticks = log_ticks(*ratio, most=7)   # the range ends on powers of ten: one tick per decade
        thin = []
        if len(ticks) > 5:   # past five decades every other one labelled, 10^0 among them, the rest unlabelled minor
            # ticks (fourth cold read 2026-12-14: seven labels overlapped in a ratio panel)
            thin = [v for v in ticks if round(np.log10(v)) % 2]
            ticks = [v for v in ticks if v not in thin]
        labels = _log_tick_labels(ticks, pow_ticks)
        if zero:   # each arm's markers one row up from the frame's bottom edge, so arms empty in one bin do not cover each other
            from matplotlib.transforms import offset_copy
            hit = [(m, rat) for m, rat in zip(models, rats) if (rat == 0).any()]
            for j, (m, rat) in enumerate(hit):
                e = np.asarray(m["edges"], float)
                z = np.flatnonzero(rat == 0)
                r.plot((e[z] + e[z + 1]) / 2, np.full(z.size, lo_f), ls="None", marker="v", ms=3, clip_on=False,
                       zorder=6, color=m.get("style", {}).get("color", "k"),
                       transform=offset_copy(r.transData, fig=r.figure, y=1.5 + 3.2 * j, units="points"))
            ax.plot([], [], ls="None", marker="v", ms=4, color=C.grey, label=NO_PRED_LABEL)   # marked in that arm's colour
    elif auto:
        # asinh axis centred on 1: linear within the bulk's width w, logarithmic beyond, so one large bin keeps its
        # place in the frame without flattening the bulk (Joaquin 2026-11-17 and 2026-12-08; repo reviewer 2026-12-08)
        b = ratio_width(shared_ratios or rats)
        w = b / 4                                    # linear core inside the bulk, so the bulk spans a fair share of the panel
        fwd = lambda y: np.arcsinh((np.asarray(y, float) - 1) / w)
        inv = lambda z: 1 + w * np.sinh(z)
        r.set_yscale("function", functions=(fwd, inv))
        zl, zh = float(fwd(ratio[0])), float(fwd(ratio[1]))
        pad = 0.1 * (zh - zl)
        r.set_ylim(float(inv(zl - pad)), float(inv(zh + pad)))
        # ordinary round ticks inside the data range, 1 among them, spread so labels do not collide (cold read
        # 2026-12-15: ticks at 1 and the rounded edge alone, e.g. "3.8", read as an unlabelled axis)
        # candidates on each side of 1 apart (cold read 2026-12-18 of storyline4b: one locator over 0.44-3.8 stepped by
        # 1 and offered nothing below 1, so the bulk at 0.5-0.7 had no label); after 1, per side the one nearest that
        # side's median ratio (the bulk), then the farthest (the range), then the rest nearest 1 first
        fin = np.concatenate([np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in (shared_ratios or rats)])   # a figure's panels: one set of ticks
        loc = mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        side = {s: [float(t) for t in loc.tick_values(a, b) if a - 1e-12 <= t <= b + 1e-12 and 0 < t != 1.0]
                for s, (a, b) in (("lo", (ratio[0], 1.0)), ("hi", (1.0, ratio[1]))) if b > a}
        prio = [1.0]
        for s, c in side.items():
            q = fin[fin < 1] if s == "lo" else fin[fin > 1]
            if c and q.size:
                prio.append(min(c, key=lambda t: abs(float(fwd(t)) - float(fwd(np.median(q))))))
        for c in side.values():
            if c:
                prio.append(max(c, key=lambda t: abs(float(fwd(t)))))
        prio += sorted(sum(side.values(), []), key=lambda t: abs(t - 1))
        prio = list(dict.fromkeys(prio))
        ticks = _spread(prio, fwd, gap=0.18)
        # and a label's height apart on the panel as laid out (cold read 2026-12-16: "60" over "20" on
        # dan_on_v4_dist_PP4): the box ps.layout gives it, the plot's height times its h_mult times the ratio share
        h_pt = ax.get_position().height * ax.figure.get_figheight() * 72 * getattr(ax, "_ps_h_mult", 1.0) * rh
        fs = mpl.font_manager.FontProperties(size=mpl.rcParams["ytick.labelsize"]).get_size_in_points()
        g = min(1.0, 1.3 * fs / h_pt) * (zh - zl + 2 * pad)
        ticks = _spread([t for t in prio if t in ticks], fwd, gap=g / (zh - zl + 2 * pad), span=zh - zl + 2 * pad)
        labels = [f"{v:.6f}".rstrip("0").rstrip(".") for v in ticks]
        # the middle half of the ratios outside the labelled span cannot be read off the axis; no picker can label a
        # bulk that sits under a label's height from 1 on a short panel: said on save (a quarter label height of slack)
        zq, zt = fwd(np.percentile(fin, [25, 75])), [float(fwd(t)) for t in ticks]
        inside = any(zq[0] - g / 4 <= z <= zq[1] + g / 4 for z in zt)   # a label at the bulk reads it as well
        if not inside and (zq[0] < min(zt) - g / 4 or zq[1] > max(zt) + g / 4):
            ax.figure._ps_extra_warns = getattr(ax.figure, "_ps_extra_warns", []) + [
                f"ratio panel labels {', '.join(labels)} miss the middle half of its ratios ({np.percentile(fin, 25):.3g}-"
                f"{np.percentile(fin, 75):.3g}): give the ratio panel more height (ratio_h)"]
    else:
        pad = 0.1 * (ratio[1] - ratio[0])   # a small margin: every bin inside the frame, none on its edge
        r.set_ylim(ratio[0] - pad, ratio[1] + pad)
        span = ratio[1] - ratio[0]
        nd = max(1, int(np.ceil(-np.log10(span))) + 1)   # decimals that tell the ticks apart
        ticks = [ratio[0], 1.0, ratio[1]]
        if min(abs(1 - ratio[0]), abs(ratio[1] - 1)) < 0.25 * span:   # 1 next to an edge: its label would collide
            ticks = [ratio[0], ratio[1]]
        labels = [f"{v:.{nd}f}".rstrip("0").rstrip(".") for v in ticks]
    r.set_yticks(ticks, labels)
    r.yaxis.set_minor_locator(mpl.ticker.FixedLocator(thin) if log_ratio and thin else
                              mpl.ticker.LogLocator(subs=np.arange(2, 10), numticks=100) if log_ratio and not zero
                              else mpl.ticker.NullLocator())   # unlabelled 2..9 x 10^k: the axis reads as log
    r.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(lo, hi)
    ax.set_yscale("log"); ax.set_ylim(bottom=0.5); ax.set_ylabel("events")   # one-event bins above the frame
    if xlabel:
        r.set_xlabel(xlabel)
    if ratio_label:
        r.set_ylabel(ratio_label)
    return r


#: The only legend positions allowed. A legend at `center left` / `center right` / `center`
#: floats in the middle of the plot with data on both sides of it, and it reads as a mistake
#: even when it happens not to overlap anything -- two of them ("weirdly placed") were spotted
#: on sight in the compiled document. A corner is always either clear or made clear by
#: `make_room`, which grows the axis; the middle of a plot cannot be cleared at all.
LEGEND_LOCS = ("upper left", "upper right", "lower left", "lower right")


def legend(ax, loc: str = "upper left", **kwargs):
    """The one way to put a legend on an axes: inside it, in a corner.

    `loc` must be a corner (see LEGEND_LOCS). `make_room`, called by `save`, then grows the
    y-range until the legend is clear of the data, so the corner does not have to be chosen to
    suit this particular dataset -- which is what made every script pick a different one.

    If the legend comes out wider than the plot box, its font comes down (never below
    LEGEND_MIN_PT) and only then are columns dropped. A legend that overhangs the axes is
    the "pops out horizontally" failure.
    """
    if loc not in LEGEND_LOCS:
        raise ValueError(f"legend loc {loc!r} is not a corner; use one of {LEGEND_LOCS}")
    kwargs.setdefault("loc", loc)
    leg = ax.legend(**kwargs)
    # RETURN the rebuilt legend: _shrink_wide_legend draws a new one and the old is no
    # longer a child of the axes, so handing back the pre-shrink object would give the
    # caller an orphan that silently ignores set_title / get_window_extent.
    return _shrink_wide_legend(ax, leg, kwargs)


def covered(ax, artist, per_segment: int = 20, lines: bool = True, draw: bool = True) -> int:
    """How many drawn points `artist` (a legend) covers: every marker, and each line sampled `per_segment` times
    between its vertices (a line crossing a legend between two markers covers it too; `lines=False`: markers only).
    `draw=False` skips the figure redraw: right only when nothing but axis limits changed since the last one."""
    import numpy as np
    if draw:
        ax.figure.canvas.draw()
    bb = artist.get_window_extent(ax.figure.canvas.get_renderer())
    pts = [] if (P := _data_points(ax)) is None else [P]
    t = np.linspace(0, 1, per_segment)[:, None]
    for ln in (ax.get_lines() if lines else []):
        if ln.get_transform() is not ax.transData or ln.get_linestyle() in ("None", "", " "):
            continue
        xy = ax.transData.transform(ln.get_xydata())
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) > 1:
            pts.append((xy[:-1, None, :] * (1 - t) + xy[1:, None, :] * t).reshape(-1, 2))
    if not pts:
        return 0
    P = np.vstack(pts)
    return int(np.sum((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)))


def legend_free(ax, locs=LEGEND_LOCS, **kwargs):
    """`legend` in the corner of `locs` that covers the fewest drawn points (Joaquin 2026-11-17: use the free space
    a panel already has before its range is stretched). Call after the figure's layout and headroom
    (`layout(fig)`, `apply_headroom(fig)`): the plot box must have its final size for the test to mean anything."""
    best, lab = None, getattr(ax, "_ps_label", None)
    for loc in locs:
        leg = legend(ax, loc, **kwargs)
        rend = ax.figure.canvas.get_renderer()
        n = covered(ax, leg)
        on_label = lab is not None and leg.get_window_extent(rend).overlaps(lab.get_window_extent(rend))
        if best is None or (on_label, n) < best[0]:   # the process label first: on it only when every corner is
            best = ((on_label, n), loc)
        if not on_label and n == 0:
            break
    leg = legend(ax, best[1], **kwargs)
    leg._ps_on_label = best[0][0]
    return leg


#: How far the legend font may drop below BASE_PT to fit a legend inside its plot box.
#: Only the legend, only as a last resort. 7.5pt since the legends moved inside every figure in plain words
#: (Joaquin 2026-11-17: "we can slightly go against the rules and make the fontsize of the legend slightly smaller").
LEGEND_MIN_PT = 7.5


def _legend_fits(ax, leg):
    try:
        ax.figure.canvas.draw()
        rend = ax.figure.canvas.get_renderer()
        return leg.get_window_extent(rend).width <= ax.get_window_extent().width
    except Exception:
        return True


def _shrink_wide_legend(ax, leg, kwargs):
    """Make a legend fit inside its plot box: smaller font first, fewer columns only if that
    is not enough.

    Font FIRST, deliberately. Dropping columns looks free but it is not: it trades width for
    HEIGHT, and a six-entry legend at ncol=1 is six rows tall, which lands on the curves in a
    1.92in box. That is what happened here -- the column drop "fitted" the legend by every
    width test while making the overlap worse. Half a point off the legend, keeping the
    author's chosen column count, is the smaller change and the one that actually helps.

    The font floor is LEGEND_MIN_PT; past it the columns come down after all, and if that is
    still not enough `_warn_if_squeezed` says so.
    """
    if leg is None:
        return leg
    pt = float(kwargs.get("fontsize", BASE_PT))
    while not _legend_fits(ax, leg) and pt > LEGEND_MIN_PT:
        pt = max(LEGEND_MIN_PT, pt - 0.5)
        kwargs["fontsize"] = pt
        leg = ax.legend(**kwargs)
    for ncol in range(int(kwargs.get("ncol", 1)) - 1, 0, -1):
        if _legend_fits(ax, leg):
            return leg
        kwargs["ncol"] = ncol
        leg = ax.legend(**kwargs)
    return leg


def legend_cell(cell, axes, **kwargs):
    """The figure's legend in its spare grid cell `cell` (a 2x2 holding three panels): the cell's axes turned off and
    the entries of `axes` (one axes or a list, each label once) centred in it. One file per figure, the legend inside
    it (Joaquin 2026-11-17)."""
    hl = {}
    for a in (axes if isinstance(axes, (list, tuple)) else [axes]):
        for h, l in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l, h)
    cell.set_axis_off()
    kwargs.setdefault("frameon", False)
    kwargs.update(handles=list(hl.values()), labels=list(hl), loc="center")
    return _shrink_wide_legend(cell, cell.legend(**kwargs), kwargs)   # as `legend`: font down to LEGEND_MIN_PT first


def shared_legend(fig, ax, ncol: int = 3, **kwargs):
    """One legend above the panels, for a multi-panel figure whose panels share series.

    Per-axes legends in a 2- or 3-panel figure almost always land on the data. When every
    panel plots the same series, take the handles from one axes and put a single legend
    across the top instead. Call BEFORE `save`.
    """
    handles, labels = kwargs.pop("handles", None), kwargs.pop("labels", None)
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    # `loc="lower center"` puts the strip BELOW the panels. Producers that want that used to
    # hand-roll `fig.legend(...)` + `tight_layout(rect=[0, 0.30, 1, 1])`, which reserves a
    # fraction rather than inches and is invisible to the geometry solve. Supporting it here
    # means there is one path, and one place that knows how much room the legend needs.
    bottom = "lower" in str(kwargs.get("loc", "upper center"))
    kwargs.setdefault("loc", "upper center")
    kwargs.setdefault("bbox_to_anchor", (0.5, 0.0) if bottom else (0.5, 1.0))
    kwargs.setdefault("frameon", False)
    leg = fig.legend(handles, labels, ncol=ncol, **kwargs)
    leg._ps_shared = True   # the one figure-level legend `layout_record` allows outside the axes
    # GROW the figure by the legend's measured height; do not carve the strip out of the
    # panels. Reserving a rect on the existing canvas pays for the legend with data area: on a
    # figsize(3,1) that turned a 1.77x0.91in panel into 1.77x0.52in, i.e. aspect 1.95 -> 3.41,
    # and left l2_sigma_vs_divergence rendering as three letterbox strips at aspect 3.48
    # against a target of 1.25. Adding the height instead keeps the panel at PANEL_ASPECT,
    # which is the whole point of deriving figsize.
    pad_in = 0.10
    try:
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        leg_in = leg.get_window_extent(rend).height / fig.dpi + pad_in
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h + leg_in, forward=True)
    except Exception:
        leg_in = 0.10 * fig.get_size_inches()[1]
    return leg


def legend_strip(ax, base: str, ncol: int = 3, order=None, width: float | None = None, **kwargs):
    """The legend of a multi-panel set as a file of its own, `<base>.png/.pdf`, to be included centred above the
    panels' rows in LaTeX. For `save_panels` sets, where a `shared_legend` on panel (a) widens that panel's canvas
    and sits off-centre over the two columns. Takes the handles from `ax` (or a list of axes, their entries
    joined); nothing is drawn on the panels. `width` (inches, the row's natural width): the strip spans it, entries
    spread across, in as few rows as fit (`ncol` and `order` are then ignored)."""
    if isinstance(ax, (list, tuple)):
        hl = [a.get_legend_handles_labels() for a in ax]
        handles, labels = [h for h, _ in hl for h in h], [l for _, l in hl for l in l]
    else:
        handles, labels = ax.get_legend_handles_labels()
    if width is not None:
        kwargs.setdefault("frameon", False)
        for n in range(len(handles), 0, -1):   # the most columns whose natural width fits the row
            fig = plt.figure(figsize=(width, 1))
            leg = fig.legend(handles, labels, ncol=n, loc="center", **kwargs)
            fig.canvas.draw()
            fits = leg.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi <= width
            plt.close(fig)
            if fits:
                break
        rows = -(-len(handles) // n)
        n = -(-len(handles) // rows)   # rows as even as the row count allows: no entry alone on the last row
        fig = plt.figure(figsize=(width, 0.22 * rows + 0.05))
        leg = fig.legend(handles, labels, ncol=n, loc="center", borderaxespad=0, **kwargs)
        if n > 1:   # widen the column gaps so the centred block spans the strip ("expand" left short labels left-heavy)
            fig.canvas.draw()
            spare = 0.97 * width - leg.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
            leg.remove()
            fs = mpl.font_manager.FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
            cs = kwargs.pop("columnspacing", plt.rcParams["legend.columnspacing"]) + max(spare, 0) * 72 / fs / (n - 1)
            leg = fig.legend(handles, labels, ncol=n, loc="center", borderaxespad=0, columnspacing=cs, **kwargs)
        for h in leg.legend_handles:   # a key is opaque even where its series is drawn translucent
            if hasattr(h, "set_alpha"):
                h.set_alpha(1)
        for ext in (".png", ".pdf"):
            fig.savefig(base + ext)   # the full width, not cropped: the strip spans the row
        write_legend_txt(base, labels, [w for w in style_warnings(fig) if w.startswith('legend')] + [ONE_FILE_WARN])
        plt.close(fig)
        print(f"saved {base}.png / .pdf (legend strip, {n} columns, {width:.2f} in)")
        return
    if order is not None:   # matplotlib fills a legend column by column: `order` lays the entries out in rows;
        # an index None is an empty cell
        blank = plt.Line2D([], [], alpha=0)
        handles, labels = [blank if i is None else handles[i] for i in order], ["" if i is None else labels[i] for i in order]
    fig = plt.figure(figsize=(1, 1))
    kwargs.setdefault("frameon", False)
    fig.legend(handles, labels, ncol=ncol, loc="center", **kwargs)
    for ext in (".png", ".pdf"):
        fig.savefig(base + ext, bbox_inches="tight", pad_inches=0.03)
    write_legend_txt(base, [l for l in labels if l], [w for w in style_warnings(fig) if w.startswith('legend')]
                     + [ONE_FILE_WARN])
    plt.close(fig)
    print(f"saved {base}.png / .pdf (legend strip)")


#: Fraction of the plot box left clear above the topmost datum and below the lowest.
#: Fixed so headroom does not depend on what the data happened to do -- "a lot of figures have
#: very little space between the line and the top edge, while others don't".
DATA_MARGIN = 0.06


def _y_data_extent(ax):
    """(min, max) of the REAL plotted y-data, or None.

    Read from the artists' data arrays, not by transforming display points back through
    `transData`. The round trip was the source of three separate corruptions:
      - a QuadMesh/PolyCollection/errorbar LineCollection reports `get_offsets() == [[0, 0]]`,
        so a heatmap's only "datum" was the origin and the panel was rescaled to +/-0.06,
      - `axvline`'s y-data is (0, 1) in AXES coordinates; transforming it with `transData`
        injected fake data at y=0 and y=1 and pushed the real curve off-screen,
      - subsampling the point list could step straight over the true maximum.
    """
    import numpy as np
    ys = []
    for ln in ax.get_lines():
        # axvline/axhline use a blended transform; their y-data is not in data space.
        if ln.get_transform() is not ax.transData:
            continue
        y = np.asarray(ln.get_ydata(), dtype=float)
        y = y[np.isfinite(y)]
        if y.size:
            ys.append(y)
    from matplotlib.collections import PolyCollection
    for coll in ax.collections:
        # a fill_between band: its edges are data too (2026-12-04: seed bands cut by the frame, ltr_vb_sofar)
        if isinstance(coll, PolyCollection) and coll.get_transform() is ax.transData:
            for p in coll.get_paths():
                y = np.asarray(p.vertices[:, 1], dtype=float)
                y = y[np.isfinite(y)]
                if y.size:
                    ys.append(y)
            continue
        get_off = getattr(coll, "get_offsets", None)
        if get_off is None:
            continue
        try:
            off = np.asarray(get_off(), dtype=float)
        except Exception:
            continue
        if off.ndim != 2 or off.shape[0] == 0:
            continue
        if off.shape[0] == 1 and not np.any(off):
            continue                      # the [[0, 0]] "no offsets" sentinel
        y = off[:, 1][np.isfinite(off[:, 1])]
        if y.size:
            ys.append(y)
    if not ys:
        return None
    allv = np.concatenate(ys)
    return float(allv.min()), float(allv.max())


def _shared_y_groups(fig, axes):
    """Partition `axes` into shared-y groups (a lone axes is a group of one)."""
    groups, seen = [], set()
    for ax in axes:
        if ax in seen:
            continue
        try:
            sib = [a for a in ax.get_shared_y_axes().get_siblings(ax) if a in axes]
        except Exception:
            sib = [ax]
        seen.update(sib)
        groups.append(sib or [ax])
    return groups


def apply_headroom(fig, margin: float = DATA_MARGIN) -> None:
    """`headroom` for a whole figure, one shared-y group at a time.

    Per-axes is WRONG when `sharey=True`: `set_ylim` propagates across the group and turns
    autoscale off for all of it, so the first panel's data set the limits and every later panel
    took the `not autoscaley_on` early return and had its curve clipped. Measured on a 1x2
    sharey pair with y in [0, 0.2] and [0, 10], both ended at (-0.012, 0.212) -- the second
    panel's data ran off the top. It reached results.tex in l2_sigma_vs_divergence.
    """
    for grp in _shared_y_groups(fig, _data_axes(fig)):
        headroom(grp, margin)


def headroom(ax, margin: float = DATA_MARGIN) -> None:
    """Give every plot the same clear band above and below its data.

    Only where that is meaningful and wanted:
      - never on a 2-D map (image/QuadMesh): there is no "curve" and the extent IS the data,
      - never when the script set the limits itself (`autoscaley_on` False) -- e.g. the 3-seed
        panel whose tight ylim is the whole point of the figure, or `set_ylim(bottom=0)`,
      - never on an inverted axis, whose orientation `set_ylim` would silently flip.
    """
    import numpy as np
    from matplotlib.collections import QuadMesh
    group = ax if isinstance(ax, (list, tuple)) else [ax]
    ax = group[0]
    if any(a.images or any(isinstance(c, QuadMesh) for c in a.collections) for a in group):
        return
    if not ax.get_autoscaley_on():
        return
    lo0, hi0 = ax.get_ylim()
    if lo0 > hi0:
        return
    if ax.get_yscale() not in ("linear", "log"):
        return
    exts = [e for e in (_y_data_extent(a) for a in group) if e is not None]
    if not exts:
        return
    lo_d, hi_d = min(e[0] for e in exts), max(e[1] for e in exts)
    # the clear band is measured from a marker's edge, not its centre (cold read 2026-12-14: markers on the spines):
    # gap g = margin/(1+2 margin) of the box height plus twice the largest marker radius, then margin = g/(1-2g)
    h_px = ax.get_window_extent().height
    r = max(_marker_radius_px(a) for a in group) / h_px if h_px > 0 else 0.0
    g = min(margin / (1 + 2 * margin) + 2 * r, 0.3)
    margin = g / (1 - 2 * g)
    if ax.get_yscale() == "log":
        if lo_d <= 0 or hi_d <= 0:
            return
        span = np.log10(hi_d / lo_d) or 1.0
        ax.set_ylim(10 ** (np.log10(lo_d) - margin * span),
                    10 ** (np.log10(hi_d) + margin * span))
    else:
        span = (hi_d - lo_d) or (abs(hi_d) or 1.0)
        ax.set_ylim(lo_d - margin * span, hi_d + margin * span)
    ax.set_autoscaley_on(True)


def _data_points(ax):
    """Every plotted point in DISPLAY coordinates, for overlap tests."""
    import numpy as np
    pts = []
    for ln in ax.get_lines():
        xy = ln.get_xydata()
        if xy is not None and len(xy):
            pts.append(ax.transData.transform(xy))
    for coll in ax.collections:
        try:
            off = coll.get_offsets()
        except Exception:
            continue
        if off is not None and len(off):
            pts.append(ax.transData.transform(np.asarray(off)))
    if not pts:
        return None
    P = np.vstack(pts)
    return P[np.isfinite(P).all(axis=1)]


def _marker_radius_px(ax) -> float:
    """The largest marker radius drawn on `ax`, in display pixels (0 without markers)."""
    import numpy as np
    px = ax.figure.dpi / 72.0
    return max([0.5 * ln.get_markersize() * px for ln in ax.get_lines() if ln.get_marker() not in (None, "", "None", " ")]
               + [0.5 * float(np.sqrt(np.max(c.get_sizes()))) * px for c in ax.collections
                  if hasattr(c, "get_sizes") and len(c.get_sizes())] + [0.0])


def _collides(ax, artist, renderer) -> bool:
    """Does `artist` (a legend or the process label) sit on top of any drawn data?"""
    import numpy as np
    try:
        bb = artist.get_window_extent(renderer)
    except Exception:
        return False
    bb = bb.padded(_marker_radius_px(ax))   # a marker is a disc, not its centre
    P = _data_points(ax)
    if P is not None and len(P):
        hit = ((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) &
               (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1))
        if bool(np.any(hit)):
            return True
    for p in ax.patches:                      # bars, spans
        if getattr(p, "_ps_background", False):   # a full-height shaded range: no y growth clears it, the legend sits on it
            continue
        try:
            if p.get_window_extent(renderer).overlaps(bb):
                return True
        except Exception:
            pass
    return False


def make_room(ax, max_iter: int = 12, step: float = 0.10, max_growth: float = 1.8) -> None:
    """Grow the y-range until the legend and process label no longer cover data.

    The alternative -- hand-picking `loc=` per panel -- does not survive a data change and
    was the source of most of the overlapping labels here. Expanding the axis instead
    compresses the curves slightly and always leaves the annotation legible.
    """
    fig = ax.figure
    movers = [a for a in (ax.get_legend(), getattr(ax, "_ps_label", None)) if a is not None]
    if not movers:
        return
    # Never touch a colourbar, nor a panel whose content is a 2-D map: growing the y-range
    # of a pcolormesh/imshow does not "make room", it stretches the image and leaves a band
    # of blank axes. Those panels need a smaller legend, not a bigger axis.
    if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
        return
    if getattr(ax, "_ps_fit_top", False):
        return      # its y top already fitted under the legend and label from the bins they cover (tools/plot.py fit_top)
    if getattr(ax, "_ps_equal_limits", False):
        return      # a y = x scatter: equal x and y limits keep the diagonal corner to corner; its corner is left free
    if ax.images:
        return
    from matplotlib.collections import QuadMesh
    if any(isinstance(c, QuadMesh) for c in ax.collections):
        return
    # Bound the growth. Without a cap a tall legend on a log axis spanning several decades
    # keeps demanding room and ends up squashing the data into a corner, which is worse
    # than a little overlap. Past the cap, leave it: the panel needs a smaller legend
    # (ncol=2) or to be split into two figures.
    # Grow and measure in the axis's own scale (decades on log, the linear-then-log map on symlog), so the cap and
    # the step mean the same on every scale; a raw-data step on symlog barely moved the top (curve figures, 2026-12-04).
    import numpy as np
    tr = ax.yaxis.get_transform()
    lo0, hi0 = tr.transform(np.array(ax.get_ylim()))
    span0 = hi0 - lo0
    for _ in range(max_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bad = [m for m in movers if _collides(ax, m, renderer)]
        if not bad:
            return
        ax_bb = ax.get_window_extent(renderer)
        mid = 0.5 * (ax_bb.y0 + ax_bb.y1)
        grow_top = grow_bot = False
        for m in bad:
            bb = m.get_window_extent(renderer)
            if 0.5 * (bb.y0 + bb.y1) >= mid:
                grow_top = True
            else:
                grow_bot = True
        lo, hi = tr.transform(np.array(ax.get_ylim()))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return
        span = hi - lo
        if span0 > 0 and span / span0 >= max_growth:
            return
        if grow_top:
            hi += span * step
        if grow_bot:
            lo -= span * step
        ax.set_ylim(*tr.inverted().transform(np.array([lo, hi])))


#: Colourbar geometry: VERTICAL, immediately right of its own panel.
CBAR_KW = dict(fraction=0.046, pad=0.04)


def colorbar(ax, mappable, label: str = "", **kwargs):
    """The one way to put a colourbar on a plot: VERTICAL, immediately right of its own panel.

    One rule with no branches. Every branch this had before turned into an inconsistency
    visible on the page: bars on the right of some panels and under others, one bar serving two
    panels while a third had its own, a bar ABOVE a panel because that was the only place it
    fitted.

    The cost is real and accepted: a vertical bar takes ~0.8in of COLUMN, so a map panel lands
    near 3.9in and two of them cannot share a line -- those figures stack one per line instead.
    `layout()` allocates the strip, so the bar still never comes out of the plot box.
    """
    kw = dict(CBAR_KW)
    kw.update(kwargs)
    cb = ax.figure.colorbar(mappable, ax=ax, **kw)
    if label:
        cb.set_label(label)
    return cb


def tidy_colorbars(fig) -> None:
    """Keep colourbar tick labels from colliding, without shrinking the font.

    A bar beside a 1.92in panel has room for about five labels. Left to matplotlib the error
    map's bar asked for six at full decimal precision ("0.000000 0.00005 0.00010 0.00015
    0.00020"), which collided when the bar was horizontal and is simply wide when it is
    vertical. Fewer ticks and mathtext scientific notation is the fix the style rules
    already name for crowded ticks.
    """
    from matplotlib.ticker import (MaxNLocator, ScalarFormatter, LogLocator,
                                   SymmetricalLogLocator, FixedLocator)
    for cb in fig.axes:
        if not _is_cbar(cb):
            continue
        bar = getattr(cb, "_colorbar", None)
        horiz = getattr(bar, "orientation", "vertical") == "horizontal"
        axis = cb.xaxis if horiz else cb.yaxis
        # Leave any locator that is already saying something about the SCALE: a log bar's
        # decade ticks are sparse to begin with, and MaxNLocator on a SymLogNorm or a
        # BoundaryNorm would move the ticks off the boundaries they are marking.
        if isinstance(axis.get_major_locator(),
                      (LogLocator, SymmetricalLogLocator, FixedLocator)):
            continue
        axis.set_major_locator(MaxNLocator(nbins=4))
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 3))       # 0.00020 -> 2 x 10^-4, in the document's mathtext
        axis.set_major_formatter(fmt)


class CodedLabel(ValueError):
    """A figure text names a thing by a code (a lone capital letter, a run, decision or event id, an arm code,
    k=533, w16) instead of what it is. `save` refuses the figure (nothing is written)."""


_CODE_TOKENS = [
    ("single capital letter", r"[A-Z]"),
    ("decision/event id", r"[DE]\d+"),
    ("run id", r"FA-[A-Za-z0-9]+-[0-9a-f]{6,}"),
    ("run id (8 hex)", r"(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8}"),
    ("arm code", r"[A-Z]{1,3}\d+[a-z]?\d*[a-z]?"),
    ("k=N", r"k=\d+"),
    ("wN", r"w\d+"),
]
_CODE_RE = [(n, re.compile(r"(?<![A-Za-z0-9_=])" + p + r"(?![A-Za-z0-9_])")) for n, p in _CODE_TOKENS]


#: Real names that look like codes; removed before the scan.
_ALLOWED = re.compile(r"(?<![A-Za-z0-9_=])(?:L-GATr|L[12]|[AHV]\d{2,3}|SM|QCD|QED|NLO|NNLO|LO|MSE|NLL|EMA|LR|HPO|pp)(?![A-Za-z0-9_])")


def code_in_label(text: str):
    """(kind, token) of the first code-like standalone token of `text` outside $...$ math, else None."""
    plain = re.sub(r"\$[^$]*\$", " ", str(text))
    plain = _ALLOWED.sub(" ", plain)
    for kind, rx in _CODE_RE:
        m = rx.search(plain)
        if m:
            return kind, m.group(0)
    return None


def figure_texts(fig) -> list:
    """Every legend label, axis label, title and free text of `fig` (tick labels excluded)."""
    out = [t.get_text() for t in fig.texts]
    for leg in fig.legends:
        out += [t.get_text() for t in leg.get_texts()]
    for ax in fig.axes:
        out += [ax.get_xlabel(), ax.get_ylabel(), ax.get_title(), ax.get_title("left"), ax.get_title("right")]
        out += [t.get_text() for t in ax.texts]
        leg = ax.get_legend()
        if leg is not None:
            out += [t.get_text() for t in leg.get_texts()]
    return [t for t in out if t and t.strip()]


def check_labels(fig) -> None:
    """Raise `CodedLabel` naming the first label that is, or contains, a code (see `code_in_label`)."""
    for t in figure_texts(fig):
        hit = code_in_label(t)
        if hit:
            raise CodedLabel(f"label {t!r} contains {hit[1]!r} ({hit[0]}): name the thing by what it is, "
                             "not by a code")


class LegendOverflow(ValueError):
    """A legend wider than its plot box: it hangs over the neighbouring panel or off the canvas. `save` refuses
    the figure (nothing is written) rather than warn: a warning was printed and the figure shipped anyway."""


class FigureLayoutError(ValueError):
    """Text off the canvas, a rotated tick label, or a legend outside its axes (Joaquin 2026-11-30): `save` refuses."""


#: Figures whose legends Joaquin allowed outside the axes (2026-11-30: "The legend can be outside this time for this one").
OUTSIDE_LEGEND_OK = {"narrow_check_all"}


def layout_record(fig, name: str = "figure") -> dict:
    """The refusals of Joaquin 2026-11-30, measured on the laid-out figure: every text artist inside the canvas, no
    rotated tick label, every legend inside one axes' box (a ps.legend_cell / ps.shared_legend legend, outside every plotted axes, is refused). Raises FigureLayoutError
    naming the artist; returns the record written to `<base>.layout.json`."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * fig.dpi
    arts = []   # (description, artist)
    for ax in fig.axes:
        for axis, nm in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            arts.append((f"{nm} axis label", axis.label))
            lo, hi = sorted(axis.get_view_interval())   # ticks beyond the view are not drawn
            arts += [(f"{nm} tick label {t.label1.get_text()!r}", t.label1) for t in axis.get_major_ticks()
                     if lo - 1e-9 <= t.get_loc() <= hi + 1e-9]
        arts += [(f"text {t.get_text()!r}", t) for t in ax.texts]
        if ax.get_legend() is not None:
            arts.append(("legend", ax.get_legend()))
    arts += [("figure legend", lg) for lg in fig.legends] + [(f"text {t.get_text()!r}", t) for t in fig.texts]
    outside, rotated = [], 0
    for desc, a in arts:
        if not a.get_visible() or (hasattr(a, "get_text") and not a.get_text().strip()):
            continue
        if a.get_alpha() == 0:   # an invisible margin mark (tools/plot.py _sum_margin): no ink, it only widens the box
            continue
        e = a.get_window_extent(rend)
        if e.x0 < -1 or e.y0 < -1 or e.x1 > W + 1 or e.y1 > H + 1:
            outside.append(desc)
        if "tick label" in desc and abs(a.get_rotation() % 360) > 1e-6:
            rotated += 1
    legend_inside = True
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None:
            b, e = ax.get_window_extent(rend), lg.get_window_extent(rend)
            if name in OUTSIDE_LEGEND_OK:
                continue
            if not ax.axison or e.x0 < b.x0 - 1 or e.y0 < b.y0 - 1 or e.x1 > b.x1 + 1 or e.y1 > b.y1 + 1:
                legend_inside = False
    if fig.legends:   # CLAUDE.md: legend inside the axes; a figure-level legend (ps.shared_legend) is outside
        legend_inside = False
    # a table or a grid of numbers drawn as an image (CLAUDE.md 55b466b98): text annotations on a heatmap, or ax.table
    def _num(t):   # a cell value ($1.2\times10^{-3}$ too), not a region name: send_check refuses on this count
        s = re.sub(r"[$\s]|\\[,;!]", "", t.get_text()).replace("\u2212", "-")
        return bool(re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:(?:\\times|[x\u00d7])10\^\{?[-+]?\d+\}?|[eE][-+]?\d+)?"
                                 r"(?:\\pm(?:\d+\.?\d*|\.\d+))?%?|10\^\{?[-+]?\d+\}?", s))
    cells = sum(len(ax.tables) + (sum(map(_num, ax.texts)) if (ax.images or any(type(c).__name__ == "QuadMesh" for c in ax.collections))
                                  and sum(map(_num, ax.texts)) >= 4 else 0) for ax in fig.axes)
    rec = {"outside_text": outside, "rotated_ticks": rotated, "legend_inside": legend_inside, "number_cells": cells}
    if outside or rotated or not legend_inside:
        raise FigureLayoutError(f"{name}: " + "; ".join(
            ([f"text outside the canvas: {', '.join(outside)}"] if outside else [])
            + ([f"{rotated} rotated tick label(s): shorten the labels instead"] if rotated else [])
            + (["legend not inside one axes' box (ps.legend_cell and ps.shared_legend are refused; use ps.legend)"] if not legend_inside else [])))
    return rec


def keep_sent(base: str, record: str | None = None) -> str | None:
    """Before `<base>.png` is overwritten: when that png was sent (its sha1 in .claude/.sent_figs), copy it and its
    .pdf/.data.json/.legend.txt to `<base>_sent<sha1[:7]>.*`, so a redraw can go beside the version it replaces
    (2026-12-08: a reader redrew six sent figures in place and the sent files were lost). Returns the copy's base."""
    import hashlib, shutil
    png = base + ".png"
    record = record or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".claude", ".sent_figs")
    if not (os.path.exists(png) and os.path.exists(record)):
        return None
    sha = hashlib.sha1(open(png, "rb").read()).hexdigest()
    if not any(line.startswith(sha + " ") for line in open(record, errors="replace")):
        return None
    dst = f"{base}_sent{sha[:7]}"
    for ext in (".png", ".pdf", ".data.json", ".legend.txt"):
        if os.path.exists(base + ext) and not os.path.exists(dst + ext):
            shutil.copy2(base + ext, dst + ext)
    return dst


def edge_ink(png: str, px: int = 1, level: float = 0.6) -> list:
    """Sides of a saved PNG whose outermost `px` pixel rows or columns hold ink (any channel mean below `level` of
    white): a glyph or mark cut by the canvas edge, which extent-based checks miss when glyphs reach past their
    measured box (D941 cold read)."""
    import matplotlib.image as mpimg
    a = mpimg.imread(png)
    g = a[..., :3].mean(axis=-1) if a.ndim == 3 else a
    if g.max() > 1.0:
        g = g / 255.0
    sides = {"left": g[:, :px], "right": g[:, -px:], "top": g[:px, :], "bottom": g[-px:, :]}
    return [k for k, v in sides.items() if (v < level).any()]


CROWD_ARMS = 4        # more labelled arms than this on one panel is crowded (Joaquin 2026-12-14: "the plots are unreadable")
CROWD_FRAC = 0.2     # ... or more than this share of the points lies within one marker size of another series' point


def crowding(fig) -> list:
    """Notes (never a refusal) for each axes with more than CROWD_ARMS labelled arms or more than CROWD_FRAC of its
    plotted points within one marker size (display space) of a point of a different artist."""
    from scipy.spatial import cKDTree
    fig.canvas.draw()
    out = []
    for i, ax in enumerate(fig.axes):
        arts = [a for a in list(ax.lines) + list(ax.collections) if a.get_visible()]
        arms = {str(a.get_label()) for a in arts if not str(a.get_label()).startswith("_")}
        if len(arms) > CROWD_ARMS:
            out.append(f"axes {i}: crowded, {len(arms)} arms on one panel (more than {CROWD_ARMS})")
        pts, ids = [], []
        for k, a in enumerate(arts):
            xy = a.get_xydata() if hasattr(a, "get_xydata") else a.get_offsets()
            xy = np.asarray(xy, float).reshape(-1, 2)
            xy = xy[np.isfinite(xy).all(1)]
            if len(xy):
                t = ax.transData.transform(xy)
                ok = np.isfinite(t).all(1)      # a log axis maps x<=0 to nan/-inf after the finite check above
                pts.append(t[ok]); ids += [k] * int(ok.sum())
        if not ids:
            continue
        P, ids = np.vstack(pts), np.asarray(ids)
        r = mpl.rcParams["lines.markersize"] * fig.dpi / 72
        close = sum(bool((ids[nb] != ids[j]).any()) for j, nb in enumerate(cKDTree(P).query_ball_point(P, r)))
        frac = close / len(P)
        if frac > CROWD_FRAC:
            out.append(f"axes {i}: crowded, {frac:.0%} of the points lie within one marker size of another series' point")
    return out


def save(fig, base: str, repo: str | None = None) -> str:
    """Save `fig` as BOTH `<base>.png` and `<base>.pdf` (repo convention, no exceptions).

    `base` is a path without extension; if relative and `repo` is given (or the module
    can find the repo root), it is resolved against the repo root. Runs the geometry
    solve first, so callers never need to.
    """
    check_labels(fig)
    if not os.path.isabs(base):
        root = repo or os.path.dirname(os.path.abspath(__file__))
        base = os.path.join(root, base)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    # A constrained/tight layout engine would fight `layout()` for control of the axes
    # positions, and it is the one that makes the plot box a residual. Drop it.
    try:
        fig.set_layout_engine("none")
    except Exception:
        pass
    # Geometry, headroom, then legends clear of the data, then geometry again. `make_room` only changes DATA
    # limits, never sizes, so it cannot disturb the invariant; it measures legends against the final plot box (cold
    # read 2026-12-14: measured on the pre-layout box, a legend took half a panel and opened an empty band of decades)
    try:
        layout(fig)
    except Exception:
        pass
    try:
        apply_headroom(fig)
    except Exception:
        pass
    try:
        tidy_colorbars(fig)
    except Exception:
        pass
    for _ax in _data_axes(fig):
        try:
            make_room(_ax)
        except Exception:
            pass
    # LAST and authoritative: every plot box to exactly PLOT_W_IN x PLOT_H_IN, canvas sized
    # around whatever the decorations turned out to need.
    try:
        layout(fig)
    except Exception as exc:
        print(f"  !! {os.path.basename(base)}: layout failed: "
              f"{type(exc).__name__}: {exc}")
    _warn_if_squeezed(fig, base)
    warns = style_warnings(fig)
    for w in warns:
        print(f"  !! {os.path.basename(base)}: {w}")
    rec = layout_record(fig, os.path.basename(base))
    crowded = crowding(fig)
    if crowded:     # absent when clean (readers use .get)
        rec["crowded"] = crowded
    for c in crowded:
        print(f"  NOTE {os.path.basename(base)}: {c}")
    keep_sent(base)
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    for side in edge_ink(base + ".png"):
        print(f"  !! {os.path.basename(base)}: ink on the canvas's {side} edge: a label or mark is clipped there")
    with open(base + ".layout.json", "w") as f:
        json.dump(rec, f)
    write_legend_txt(base, legend_labels(fig), warns, [a.get_ylabel() for a in fig.axes], fig)
    print(f"saved {base}.png / .pdf")
    return base


#: A legend entry names its curve in plain words, on at most LEGEND_MAX_LINES lines of at most LEGEND_MAX_CHARS
#: characters each (Joaquin 2026-11-17: the figures must read without the text; was one line of 30, a symbol
#: defined in the caption).
LEGEND_MAX_CHARS = 40
LEGEND_MAX_LINES = 2
#: Joaquin 2026-11-17 (the group's no-subfigure rule): one file per figure, all its panels and its legend inside it.
ONE_FILE_WARN = ("a panel file or a legend strip of its own: a figure is one file holding all its panels and its "
                 "legend inside (ps.figure, the legend in a panel or a spare cell)")
#: A y label that says "prediction over truth" (pred/true, \frac{pred}{true}): such an axes must be the hist_ratio inset
#: under its histogram. A stand-alone ratio figure ("MSE ratio") is not one.
_RATIO_YLABEL = re.compile(r"pred\w*\s*/?\s*(?:N\s*)?(?:true|truth)\b|/\s*(?:true|truth)\b", re.I)   # N pred/N true too


def plain_text(label: str) -> str:
    """What a reader sees of a label, roughly: a TeX command counts as one character, markup dropped."""
    t = re.sub(r"\\(?:rm|mathrm|mathcal|mathbf|bar|hat|tilde)\b|\\[,;!]", "", str(label))
    t = re.sub(r"\\[A-Za-z]+", "x", t)
    return re.sub(r"[${}^_]", "", t)


# our bookkeeping, never physics (CLAUDE.md: a figure's labels speak physics; Joaquin 2026-12-01 08:15: "'Nats'? Can you
# explain to me how on earth are you even thinking about sending these figures?",
# "best catalog model", "mapped event", "network floor"; 2026-12-01 08:24 "drop the 'pass the curve test' distinction")
_BOOKKEEPING = re.compile(r"\b(?:nats?|floor|mapped|learned|probes?|searched|search|from law|law|curve test|best\b[\w\s]{0,20}\bmodel)\b", re.I)
_AXIS_OK = {"events", "event", "training", "steps", "step", "epochs", "epoch", "samples", "data", "the", "and", "per"}


def axis_label_phrase(label: str) -> bool:
    """True when an axis label holds 3+ words of 3+ letters outside math, [units] and (units): a phrase, not a formula
    (Joaquin 2026-12-01: an axis is its quantity's formula in math; short standard words like 'training steps' stay)."""
    t = re.sub(r"\$[^$]*\$|\[[^\]]*\]|\([^)]*\)", " ", str(label))
    return len([w for w in re.findall(r"[A-Za-z]{3,}", t) if w.lower() not in _AXIS_OK]) >= 3


def legend_labels(fig) -> list:
    """Every legend entry of `fig`, axes legends and figure legends, in order, each once."""
    out = []
    from matplotlib.legend import Legend
    legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes] + [
        a for ax in fig.axes for a in ax.artists if isinstance(a, Legend)]   # a second legend kept by add_artist
    for leg in legs:
        for t in (leg.get_texts() if leg is not None else []):
            if t.get_text() and t.get_text() not in out:
                out.append(t.get_text())
    return out


def style_warnings(fig) -> list:
    """The figure-style breaches a script can see: a legend entry that is not a short one-line symbol, and a ratio
    axes drawn as a panel of its own instead of the hist_ratio inset under its histogram."""
    out = list(getattr(fig, "_ps_extra_warns", []))
    if fig.legends:   # ps.shared_legend or a raw fig.legend: drawn outside the axes (Joaquin 2026-11-17)
        out.append("outside legend: a legend is never outside the axes; put it inside a panel (ps.legend, "
                   "ps.legend_free) or in a spare grid cell (ps.legend_cell)")
    for lab in legend_labels(fig):
        lines = lab.split("\n")
        if len(lines) > LEGEND_MAX_LINES or any(len(plain_text(x)) > LEGEND_MAX_CHARS for x in lines):
            out.append(f"legend entry {lab!r} is too long (at most {LEGEND_MAX_LINES} lines of {LEGEND_MAX_CHARS} "
                       "characters): name the curve in fewer plain words")
    for ax in fig.axes:
        if _RATIO_YLABEL.search(plain_text(ax.get_ylabel().replace("\\frac", ""))) and not getattr(ax, "_ps_ratio", False):
            out.append(f"axes {ax.get_ylabel()!r} is a ratio panel of its own: draw it with ps.true_pred_hist or "
                       "ps.hist_ratio, under its histogram on the same x axis")
    for lab in legend_labels(fig) + [l for ax in fig.axes for l in (ax.get_xlabel(), ax.get_ylabel())]:
        m = _BOOKKEEPING.search(re.sub(r"\$[^$]*\$", " ", str(lab)))
        if m:
            out.append(f"label {lab!r} names our bookkeeping ({m.group(0)!r}), not physics: name what differs between "
                       "the arms (inputs, data, model) or the quantity's formula")
    for ax in fig.axes:
        for lab in (ax.get_xlabel(), ax.get_ylabel()):
            if axis_label_phrase(lab):
                out.append(f"axis label {lab!r} is a phrase: write the quantity as its formula in math "
                           r"(e.g. $\ln|\mathcal{M}|^2-\mathrm{med}$), never words")
    return out


def _producer():
    """(script path, git blob id of its content now) of the running script; ('<interactive>', '') without one."""
    import subprocess
    p = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] and os.path.isfile(sys.argv[0]) else ""
    if not p:
        return "<interactive>", ""
    r = subprocess.run(["git", "hash-object", p], capture_output=True, text=True)
    return p, r.stdout.strip() if r.returncode == 0 else ""


def _warn_uncommitted_producer(script: str, base: str) -> None:
    """'!!' when the producing script differs from HEAD or is untracked: send_check refuses the figure at send time."""
    import subprocess
    if not os.path.isfile(script):
        return
    d, f = os.path.dirname(script), os.path.basename(script)
    r = subprocess.run(["git", "-C", d, "status", "--porcelain", "--", f], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        print(f"  !! {os.path.basename(base)}: producer {f} has uncommitted changes: commit it, then redraw "
              "(send_check refuses a figure not drawn at committed content)")


def data_hash(fig) -> str:
    """sha1 of every artist's plotted data (lines' xy, collections' offsets and paths, patches' vertices): send_check resends only on a change."""
    import hashlib
    h = hashlib.sha1()
    for ax in fig.axes:
        for a in ax.lines:
            h.update(np.asarray(a.get_xydata(), float).tobytes())
        for a in ax.collections:
            h.update(np.asarray(a.get_offsets(), float).tobytes())
            for pa in a.get_paths():   # fill_between / errorbar segments, in data space
                h.update(np.asarray(pa.vertices, float).tobytes())
        for a in ax.patches:   # data space (not get_extents: pixels)
            h.update(np.asarray(a.get_patch_transform().transform(a.get_path().vertices), float).tobytes())
    return h.hexdigest()


def write_legend_txt(base: str, labels: list, warns=(), ylabels=(), fig=None) -> None:
    """`<base>.legend.txt`: the producing script and its blob (send_check refuses a figure no committed tool drew),
    the style warnings of the save (send_check refuses those too), then one legend entry per line, as written."""
    script, blob = _producer()
    _warn_uncommitted_producer(script, base)
    with open(base + ".legend.txt", "w", encoding="utf-8") as f:
        f.write(f"# producer: {script} {blob}\n")
        if fig is not None:
            f.write(f"# data: {data_hash(fig)}\n")
        for w in warns:
            f.write(f"# warn: {w}\n")
        for y in ylabels:   # send_check reads these: a figure whose y axis is the training objective is refused
            if y:
                f.write("ylabel: " + y.replace("\n", "\\n") + "\n")
        for a in (fig.axes if fig is not None else []):   # send_check exempts a loss against the training step or lr
            if a.get_xlabel():
                f.write("xlabel: " + a.get_xlabel().replace("\n", "\\n") + "\n")
        for a in (fig.axes if fig is not None else []):   # each axes' x and y as a pair: send_check reads facts, not captions
            if a.get_xlabel() or a.get_ylabel():
                f.write("axes: " + json.dumps({"x": a.get_xlabel(), "y": a.get_ylabel()}) + "\n")
        for lab in labels:
            f.write(lab.replace("\n", "\\n") + "\n")
    if fig is not None:     # the plotted values by artist label: a number quoted from the figure traces to it, and
        # send_check lists the points a redraw moved against the version sent (D778 (e))
        with open(base + ".data.json", "w") as f:
            json.dump([[{"label": str(a.get_label()), "xy": np.asarray(a.get_xydata(), float).tolist()} for a in ax.lines] +
                       [{"label": str(c.get_label()), "xy": np.asarray(c.get_offsets(), float).tolist()}
                        for c in ax.collections] for ax in fig.axes], f)


def check_panels(fig, name: str) -> None:
    """Public squeeze check, for figures that do NOT exit through `save()`.

    `save()` calls this for you. Multi-page producers write via `PdfPages.savefig` and so
    never touch `save()` -- which is exactly how `phase1_scaling.pdf` shipped as five 0.6in
    slivers while `rebuild_figures.sh` reported `ok` and `squeezed 0`. Call this immediately
    before every `pdf.savefig(fig)`.
    """
    try:
        fig.set_layout_engine("none")
    except Exception:
        pass
    try:
        layout(fig)
    except Exception as exc:
        print(f"  !! {name}: layout failed: {type(exc).__name__}: {exc}")
    _warn_if_squeezed(fig, name)


def _warn_if_squeezed(fig, base: str) -> None:
    """Check THE INVARIANT: every plot box is PLOT_W_IN x PLOT_H_IN, and nothing is clipped.

    Everything this used to check was a proxy -- a minimum size, a spread, an aspect. All three
    pass happily on a document where every figure is internally fine and no two agree with each
    other, which is the state that shipped. There is only one thing worth asserting now, and it
    is exact.
    """
    name = os.path.basename(base)
    try:
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = fig.dpi_scale_trans.inverted()
        boxes = [(ax, ax.get_window_extent().transformed(inv))
                 for ax in _data_axes(fig) if not _is_3d(ax)]
        if boxes:
            bad = [b for a, b in boxes
                   if abs(b.width - PLOT_W_IN) > 0.02 or abs(b.height - PLOT_H_IN * getattr(a, "_ps_h_mult", 1.0)) > 0.02]
            if bad:
                ws = f"{min(b.width for b in bad):.2f}-{max(b.width for b in bad):.2f}"
                hs = f"{min(b.height for b in bad):.2f}-{max(b.height for b in bad):.2f}"
                print(f"  !! {name}: {len(bad)}/{len(boxes)} plot box(es) at {ws} x {hs}in, "
                      f"not the {PLOT_W_IN:.2f}x{PLOT_H_IN:.2f}in standard -- layout() did not "
                      f"run or was overridden (tight_layout/constrained_layout after save?)")
        fw, fh = fig.get_size_inches()
        if fw > MAX_FIG_IN + 0.01 and not getattr(fig, "_ps_scaled", False):   # _ps_scaled: included scaled down
            # (Joaquin 2026-11-17: Figs. 16-19 as one 3x4 grid each, scaled to the page)
            print(f"  !! {name}: canvas {fw:.2f}in exceeds the printable width "
                  f"({MAX_FIG_IN}in incl. the margins) -- it will run off the PAPER and be "
                  f"clipped. Fewer columns; do not shrink the plot box")
        tb = fig.get_tightbbox(rend)
        if tb.x0 < -0.02 or tb.y0 < -0.02 or tb.x1 > fw + 0.02 or tb.y1 > fh + 0.02:
            print(f"  !! {name}: content overhangs the canvas ({tb.x0:.2f}..{tb.x1:.2f} x "
                  f"{tb.y0:.2f}..{tb.y1:.2f}in vs {fw:.2f}x{fh:.2f}in) -- it WILL be clipped")
        # A grid with an empty cell. Three panels in a 2x2 leave a visible hole where the
        # fourth would be; the fix is ps.panels(3) + ps.save_panels, so LaTeX packs them two
        # on the first line and the third centred underneath, as three figures would have.
        nr, nc, n = getattr(fig, "_ps_grid", None) or (1, 1, 1)
        # A spare cell holding the figure's legend is not a hole -- it is the legend's home,
        # and it is cheaper than a strip above the panels. Count it as occupied.
        n += sum(1 for ax in fig.axes
                 if ax not in [b[0] for b in boxes] and ax.get_legend() is not None)
        if nr * nc > n:
            print(f"  !! {name}: {n} panels in a {nr}x{nc} grid leaves {nr * nc - n} empty "
                  f"cell(s) -- put the legend in the spare cell (an axes with only a legend), or use one row "
                  f"or one column")
        # A legend wider than its plot box hangs out over the neighbouring panel or off the
        # canvas. ps.legend drops ncol for you; a raw ax.legend(ncol=...) does not.
        for ax, box in boxes:
            lg = ax.get_legend()
            if lg is None:
                continue
            try:
                wide = lg.get_window_extent(rend).width > ax.get_window_extent().width + 1
            except Exception:
                wide = False
            if wide:
                raise LegendOverflow(f"{name}: legend is wider than its plot box -- use ps.legend(), which "
                                     f"drops its font and then its columns, or shorten the labels")
        # A figure-level legend (ps.shared_legend) must lie fully inside the saved canvas; a strip wider
        # than its plot box is fine as long as the canvas grew to hold it.
        fwp, fhp = fig.get_size_inches() * fig.dpi
        for lg in fig.legends:
            e = lg.get_window_extent(rend)
            # layout() grows the canvas to hold the strip, so it is inside by construction; what
            # still clips is a strip wider than the printable page (MAX_FIG_IN), cut off in the paper.
            if (e.x0 < -1 or e.y0 < -1 or e.x1 > fwp + 1 or e.y1 > fhp + 1
                    or e.width / fig.dpi > MAX_FIG_IN + 0.01):
                raise LegendOverflow(f"{name}: figure legend runs off the canvas "
                                     f"({e.x0 / fig.dpi:.2f}..{e.x1 / fig.dpi:.2f}in of {fwp / fig.dpi:.2f}in) "
                                     f"-- shorten the labels or use fewer columns")
    except LegendOverflow:
        raise
    except Exception as exc:
        print(f"  !! {name}: layout check failed to run: {type(exc).__name__}: {exc}")
