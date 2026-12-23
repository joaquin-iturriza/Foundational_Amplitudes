#!/usr/bin/env python3
"""The general plotting tool (Joaquin 2026-12-03: "I asked many many times to write general scripts for plotting, not
a single new script per plot"): one JSON spec in, one house figure out through plot_style (png, pdf, legend.txt).

    python tools/plot.py <spec.json> [--out <base>]

A reader writes the spec (data and labels, no matplotlib); this draws it. Spec keys:
  kind      "metric" | "delta" | "truepred"
  out       output base, repo-relative or absolute, no extension (--out overrides)
  records   a list of records, or the path of a JSON file holding that list (repo-relative or absolute)
  arms      {arm: {label, color, marker, line, open, lw, ms}} in legend order; color a plot_style.C name or a colour;
            label null draws without a legend entry; marker null draws the line alone; line "" draws markers alone;
            an arm with "key": true and no records is a legend key only (its label and line style, no data; kind "metric");
            "density": true (kind "panels") draws an arm of many points as a 2D histogram (events per bin, log colour bar)
            under the lines
  process, process_loc   the process label and its corner;  legend   the legend's corner (default "upper left"; "none": no legend in this panel)
kind "metric": records {arm, x, y, yerr? (a value, or [below, above]), lower?}; each arm's records sorted by x; records
  with "lower": true go to a panel under the plot sharing x (key lower {ylabel, ylim?}, a dotted zero line). Keys xlabel, ylabel, xscale, yscale
  ("log"|"linear"|"symlog"; symlog for a curve crossing zero, e.g. a signed NLL; ylinthresh its linear band), cbar {label, colors, ticklabels} (a
  scanned parameter, one colour per value, as a colour bar; the arms use those colours), xlim, ylim ([lo, hi], null keeps a side), xticks (+ xticklabels), yticks (+ yticklabels), sci_y (scientific y ticks), hline {y, label},
  room (true: grow the y range until the legend clears the points, for a long legend), fit_top (true: the y top set so
  the data's maximum sits just under the legend, no other headroom; fit_pad its margin in axes fraction, default 0.1), ncol (legend columns), fixed_y (true: the spec ylim kept, no growth for the legend),
  legend_cell (true: the legend alone in a second box beside the plot), legend_pt ("min": the legend at plot_style's
  smallest font, LEGEND_MIN_PT), h_mult
  (the plot box that many times taller, for a long legend inside it; "height" is reset by ps.layout), xspan {lo, hi, label} (a shaded x range in the legend).
kind "delta": the error Delta = ln(|M|^2_pred/|M|^2_true) of named runs, its histogram (log counts) per arm, as in
  arXiv:2603.22407. Records {arm, edges, counts}; other record fields are ignored.
kind "diag": y = x scatters, one panel per group, two columns (figure-style: never 3 across); records {panel, x, y, xerr?, yerr? ([below, above])};
  keys panels [{label, loc?}] (the label in the upper left corner unless loc names another), point {label, color, marker} (the one point style),
  or arms {arm: style} for several point styles (records carry "arm"; "key": true puts a data-free arm in the legend),
  diag_label, xlabel, ylabel, xscale, yscale; every panel on one x = y range from the data; a panel whose label or
  legend (lower right, first panel) covers a point opens its own y range on that side as far as the box needs
  (_open_equal); y = x dashed grey.
kind "box": horizontal box plots of each arm per group, groups top to bottom in spec "groups" (their labels the y
  ticks), the arms side by side within a group; records {arm, group (index), y}; box = quartiles, middle line the
  median, whiskers the smallest and largest value (every value inside them: nothing drawn as an outlier); a group of one
  value is its marker alone (arm "marker", default "o"), and an arm with no box keys the legend with that marker; keys xlabel,
  xscale, xlim, xticks (+ xticklabels), height, row_in (inches per group row, the plot box grows for it), rule_before
  (group indices: a grey rule above each, setting rows apart).
kind "stack": horizontal stacked bars, one bar per group (groups top to bottom, spec "groups" their y tick labels), the
  arms stacked left to right in legend order; records {arm, group (index), y} (y a segment's length, e.g. a share);
  keys xlabel, xlim, height, row_in (as "box"); "sets" [{label, hatch}] draws two or more bars per group (records
  carry "set", its index), set i > 0 hatched, each set a legend key (e.g. one measure computed two ways);
  "panels" [{label}] one panel per entry side by side (records carry "panel"), the label in each panel's corner
  (process_loc), the legend in panel legend_panel (default 0).
kind "strip": one value per run of each arm (its seeds), the arms side by side along x in legend order, each arm's
  median a horizontal tick; records {arm, y}; keys ylabel, yscale, ylim; the arms are named in the legend (no x ticks).
kind "ranked": one point per arm (records {arm, x, xerr [below, above]}; with "row" on every record, the arms of one row
share it, dodged in y), arms best (smallest x) at the top, each named by its
  label on the y axis (no legend); keys xlabel, xscale, xlim, height; "order": "given" keeps the records' order (top
  first), a record's "label" names its row in place of its arm's, "legend" (a corner) then keys the arms (e.g. groups
  of rows), "xspan" {lo, hi, label} shades a range (e.g. a noise band), "vlines" marks x values, "rule_before" (row indices) a
  grey rule above each, "xticks" (+ "xticklabels"), "h_mult" the plot box that many times taller; "headings" [[row, label]] (records with
  "row") a bold heading on its own row above that row, naming the group below it.
kind "panels": one row of panels sharing y, records {panel, arm, x, y, yerr?, xerr?} (an arm's "dx" dodges its
  error-bar points in x by that factor; a panel's "err_light" draws its bars thin and faint); keys panels [{label, xticks (+ xticklabels), ylabel, xlabel, xscale, yscale, ylim, yticks, vlines, hlines, xtop {ticks, ticklabels, label} (sharey false)}], legend_spare (spare_h_mult: that box's height in plot boxes), panel_loc,
  xlabel, ylabel, xscale, yscale; the legend in the first panel; sharey false gives each panel its own y range (and
  y label), legend_each true a legend in every panel naming its own arms; an arm with "step": true is a histogram
  (records x the left bin edges and the last right edge, y repeated there).
kind "bubble": markers whose area and colour carry two more quantities (e.g. a share and a scanned value), panels
  stacked one per row, each with the same colour bar; records {panel, x, y, s, c, open, marker?}; keys panels, cbar
  {label, log, vmin, vmax}, keys [{label, s, open, marker?}] (legend keys of marker area and style); see bubble().
kind "truepred": true against predicted histograms with the ratio panel (plot_style.true_pred_hist). Records {arm,
  edges, pred, truth, pred_lo?, pred_hi? (a range of predicted counts, e.g. lowest and highest seed: a ratio band)}; keys xlabel, xscale (+ xscale_kw, e.g. {"linear_width": c} for "asinh"), log_ratio, ylabel and ratio_label (for weighted histograms), ratio_h (the ratio panel's height over the plot box), ratio_lim [lo, hi] (a linear ratio axis in place of the auto asinh one; ratio_ticks its labelled ticks).
kind "delta" takes "delta", the LaTeX of Delta for another target than |M|^2, and "abs": true for |Delta| on a log x
  axis (records on log-spaced edges), y the fraction of each arm's events per unit log10|Delta| on a linear axis (D42).
kind "truepred": "truth_band": a legend label; draws the true counts' Poisson error 1 -/+ 1/sqrt(N_true) in the ratio panel (black dotted).
kind "truepred": the ratio panel is an asinh axis centred on 1, linear within the bulk of the bins' |pred/true - 1|
  and logarithmic beyond, spanning every bin with true events (plot_style.true_pred_hist; Joaquin 2026-11-17 and
  2026-12-08); "pow_ticks": true labels a log ratio axis 10^k throughout (one style over a figure set); "log_ratio": true asks for a log axis instead, its ticks round (powers of ten, else 1-2-5), bending to linear
  below half the smallest positive ratio when a bin's ratio is 0, so that bin sits on the frame. "shared_ratios": the per-bin
  pred/true ratios of every figure of a set (a list of lists), so the set's ratio panels share one range. "legend_title" (any
  kind): a heading inside the legend box (e.g. the process, when a process label beside a wide legend has no room). The former "ratio":
  "bulk" and "data" keys are accepted and mean the same."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DELTA = r"\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"


def _path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _style(ps, a):
    """matplotlib keywords of one arm."""
    c = a.get("color", "blue")
    c = getattr(ps.C, c, c)
    kw = {"color": c, "label": a.get("label")}
    kw["marker"] = a.get("marker", "o") or "None"
    kw["linestyle"] = a.get("line", "-") or "None"
    if a.get("open"):
        kw["mfc"] = "none"
    if "lw" in a:
        kw["lw"] = a["lw"]
    if "ms" in a:
        kw["ms"] = a["ms"]
    if "alpha" in a:   # many overlapping points (a dense scatter) stay countable
        kw["alpha"] = a["alpha"]
    if "zorder" in a:   # drawn above the other arms (a narrow curve another arm would cover)
        kw["zorder"] = a["zorder"]
    return kw


def _axes(ax, spec, x="x", recs=()):
    if spec.get(x + "label"):
        getattr(ax, f"set_{x}label")(spec[x + "label"])
    if spec.get(x + "scale"):
        lt = spec.get(x + "linthresh")   # symlog: the half-width of its linear band around 0
        sc = spec[x + "scale"]
        v = [d[x] for d in recs if x in d and np.isfinite(d[x])]
        if sc == "symlog" and lt and v and max(abs(t) for t in v) < lt:
            sc = "linear"   # every value inside the linear band: symlog is linear there, with no ticks but 0
        getattr(ax, f"set_{x}scale")(sc, **({"linthresh": lt} if lt and sc == "symlog" else {}))
    if spec.get(x + "lim"):
        getattr(ax, f"set_{x}lim")(*spec[x + "lim"])


def metric(ps, spec, recs):
    # height (inches): a taller box for a long legend that must sit clear of the points
    spare = None
    if spec.get("legend_cell"):   # the legend alone in a second box beside the plot: a long legend at a readable font
        fig, (ax, spare) = ps.figure(ncols=2)   # that would otherwise push the y range far past the data
    else:
        fig, ax = ps.figure(**({"figsize": (ps.figsize(1, 1, "full")[0], spec["height"])} if spec.get("height") else {}))
        ax._ps_h_mult = spec.get("h_mult", 1.0)   # ps.layout resets the box to its standard height; "height" alone never took
    if spec.get("xspan"):   # a shaded x range named in the legend (e.g. the range the training events cover)
        s = spec["xspan"]
        ax.axvspan(s["lo"], s["hi"], color=ps.C.grey, alpha=0.2, lw=0, zorder=0, label=s.get("label"))._ps_background = True
    low = [d for d in recs if d.get("lower")]
    recs = [d for d in recs if not d.get("lower")]
    for arm, a in spec["arms"].items():
        r = sorted((d for d in recs if d["arm"] == arm), key=lambda d: d["x"])
        if not r:
            if a.get("key"):
                ax.plot([], [], **_style(ps, a))   # a legend key (a line style or colour that several arms share)
            continue
        x, y = [d["x"] * a.get("dx", 1) for d in r], [d["y"] for d in r]   # dx: a small x dodge (factor) of overlapping arms
        kw = _style(ps, a)
        if any("yerr" in d for d in r):
            e = [d.get("yerr", 0) for d in r]
            # [below, above] per point (a min-max band on a log axis) or one symmetric value
            e = np.array([v if isinstance(v, (list, tuple)) else [v, v] for v in e], float).T
            ax.errorbar(x, y, yerr=e, capsize=2, **kw)
        else:
            ax.plot(x, y, **kw)
    if spec.get("cbar"):
        import matplotlib as mpl
        cb = spec["cbar"]
        n = len(cb["colors"])
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.BoundaryNorm(np.arange(n + 1) - 0.5, n),
                                   cmap=mpl.colors.ListedColormap(cb["colors"]))
        ps.colorbar(ax, sm, cb["label"], ticks=list(range(n))).set_ticklabels(cb["ticklabels"])
    if spec.get("hline"):
        h = spec["hline"]
        ax.axhline(h["y"], color=ps.C.grey, ls=":", label=h.get("label"))
    for k in "xy":
        _axes(ax, spec, k, recs)
    if spec.get("xticks"):
        ax.set_xticks(spec["xticks"])
        ax.xaxis.set_minor_formatter(__import__("matplotlib.ticker").ticker.NullFormatter())   # only the given ticks labelled
        if spec.get("xticklabels"):
            ax.set_xticklabels(spec["xticklabels"])
    if spec.get("yticks"):   # labelled y ticks (a log axis spanning under a decade shows one label otherwise)
        ax.set_yticks(spec["yticks"])
        ax.yaxis.set_minor_formatter(__import__("matplotlib.ticker").ticker.NullFormatter())
        ax.set_yticklabels(spec.get("yticklabels") or [f"{t:g}" for t in spec["yticks"]])
    if spec.get("sci_y"):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    if low:   # "lower": {ylabel, ylim?}: records with "lower": true in a panel under the plot sharing x (e.g. each arm
        # against a reference arm), a dotted zero line
        rx = ps.hist_ratio(ax, h=spec["lower"].get("h", 0.25))   # "h": the lower panel's height over the plot box's
        for arm, a in spec["arms"].items():
            r = sorted((d for d in low if d["arm"] == arm), key=lambda d: d["x"])
            if r:
                rx.plot([d["x"] * a.get("dx", 1) for d in r], [d["y"] for d in r], **dict(_style(ps, a), label=None))   # the same x dodge as above
        rx.axhline(0, color=ps.C.grey, ls=":", lw=1)
        rx.set_ylabel(spec["lower"]["ylabel"])
        if spec["lower"].get("ylim"):
            rx.set_ylim(*spec["lower"]["ylim"])
        rx.set_xlabel(ax.get_xlabel())
        ax.set_xlabel("")
    if spare is not None:
        _legend_box(spare, ax)
        return fig, spare, ax
    return fig, ax, ax


def _legend_box(spare, ax):
    """legend_cell: a proxy of each labelled artist of ax (band, arms, step lines) in the spare box, which holds the legend alone"""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle, StepPatch
    from matplotlib.container import ErrorbarContainer
    for hh, lab in zip(*ax.get_legend_handles_labels()):
        if isinstance(hh, ErrorbarContainer):   # an arm drawn with error bars: its data line
            hh = hh[0]
        if isinstance(hh, Line2D):
            spare.plot([], [], label=lab, color=hh.get_color(), marker=hh.get_marker(), ls=hh.get_linestyle(),
                       lw=hh.get_linewidth(), ms=hh.get_markersize(), mfc=hh.get_markerfacecolor())   # an open marker stays open
        elif isinstance(hh, StepPatch) and not hh.get_fill():   # an unfilled histogram: its line
            spare.plot([], [], label=lab, color=hh.get_edgecolor(), ls=hh.get_linestyle(), lw=hh.get_linewidth())
        else:
            spare.add_patch(Rectangle((0, 0), 0, 0, facecolor=hh.get_facecolor(), lw=0, label=lab))
    # its frame, ticks and grid hidden but the axes kept on (save refuses a legend in an axes turned off)
    spare.tick_params(which="both", left=False, labelleft=False, bottom=False, labelbottom=False)
    for sp in spare.spines.values():
        sp.set_visible(False)
    spare.grid(False)


def _one_plot(ps, spec, recs, body):
    """body(ps, spec, recs, fig, ax) in one plot box ("h_mult": that many times taller), or with "legend_cell" the
    legend alone in a second box beside it (as metric), so the plot's y range is its data's"""
    if spec.get("legend_cell"):
        fig, (a, spare) = ps.figure(ncols=2)
        f, _, pa = body(ps, spec, recs, fig, a)
        _legend_box(spare, a)
        return f, spare, pa
    fig, a = ps.figure()
    a._ps_h_mult = spec.get("h_mult", 1.0)
    return body(ps, spec, recs, fig, a)


def delta(ps, spec, recs):
    return _one_plot(ps, spec, recs, _delta_body)


def _delta_body(ps, spec, recs, fig, a):
    by = {d["arm"]: d for d in recs}
    for arm, s in spec["arms"].items():
        if arm not in by:
            continue
        d, c, ls = by[arm], _style(ps, s)["color"], s.get("line", "-") or "-"   # arms sharing a colour differ by line
        h, e = np.asarray(d["counts"], float), np.asarray(d["edges"], float)
        if spec.get("abs"):   # |Delta| on log-spaced edges, as arXiv:2603.22407 (D42): the fraction per unit log10|Delta|
            h = h / h.sum() / np.diff(np.log10(e))
        a.stairs(h, e, color=c, linestyle=ls, label=s.get("label"), **{k: s[k] for k in ("zorder", "lw") if k in s})
    sym = spec.get("delta", DELTA)   # "delta": the symbol of another target (e.g. V)
    if spec.get("abs"):   # linear y: an empty bin is drawn on the axis, each arm one continuous line
        a.set_xscale("log")
        E = [x for d in recs for x in (d["edges"][0], d["edges"][-1])]
        a.set_xlim(min(E) / 1.26, max(E) * 1.26)   # the edges plus 0.1 decade: a wider log margin put a 10^-20 tick off the canvas, none a 10^0 edge tick
        a.set_xlabel("$|" + sym.replace("=", "|=|", 1) + "|$" if "=" in sym else "$|" + sym + "|$")
        a.set_ylabel(r"$\frac{1}{N}\,dN/d\log_{10}|\Delta|$")
        a.set_ylim(*spec.get("ylim") or (0, 1.05 * max(max(np.asarray(d["counts"], float) / sum(d["counts"]) / np.diff(np.log10(d["edges"])))
                                 for d in recs)))   # to the tallest peak (Joaquin 2026-12-07 on empty y range above it); a spec ylim wins
        return fig, a, a
    a.set_yscale("log")
    if spec.get("ylim"):   # a spec ylim wins, as on the |Delta| branch
        a.set_ylim(*spec["ylim"])
    a.set_xlabel("$" + sym + "$")
    a.set_ylabel("events per bin")
    return fig, a, a


def strip(ps, spec, recs):
    fig, ax = ps.figure()
    arms = [k for k in spec["arms"] if any(d["arm"] == k for d in recs)]
    for i, arm in enumerate(arms):
        y = np.array([d["y"] for d in recs if d["arm"] == arm], float)
        kw = _style(ps, spec["arms"][arm])
        kw["linestyle"] = "None"
        ax.plot(np.full(y.size, i), y, **kw)   # the arm's name in the legend: long names overrun tick labels
        ax.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color=kw["color"], lw=2)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(arms) - 0.4)
    _axes(ax, spec, "y")
    ax.plot([], [], "-", lw=2, color=ps.C.grey, label="median over seeds")
    return fig, ax, ax


def truepred(ps, spec, recs):
    return _one_plot(ps, spec, recs, _truepred_body)


def _truepred_body(ps, spec, recs, fig, ax):
    by = {d["arm"]: d for d in recs}
    models = [{"label": s.get("label"), "edges": by[k]["edges"], "pred": by[k]["pred"], "truth": by[k]["truth"],
               "truth_label": s.get("truth_label"),
               **{x: by[k][x] for x in ("pred_lo", "pred_hi") if x in by[k]},
               "style": {"color": _style(ps, s)["color"], "linestyle": s.get("line", "-") or "-",
                         **{x: s[x] for x in ("zorder", "lw") if x in s}}} for k, s in spec["arms"].items() if k in by]
    rng = tuple(spec["ratio_lim"]) if spec.get("ratio_lim") else "auto"   # auto: asinh over every bin's ratio (plot_style.true_pred_hist); ratio_lim a linear [lo, hi], beyond it at the edge
    sh = [np.asarray(x, float) for x in spec["shared_ratios"]] if spec.get("shared_ratios") else None
    r = ps.true_pred_hist(ax, models, ratio=rng, log_ratio=bool(spec.get("log_ratio")), xlabel=spec.get("xlabel"),
                          beyond="edge", shared_ratios=sh, pow_ticks=bool(spec.get("pow_ticks")), ratio_h=spec.get("ratio_h"),
                          **({"ratio_label": spec["ratio_label"]} if spec.get("ratio_label") else {}))
    if spec.get("truth_band"):   # the true counts' Poisson error, 1 -/+ 1/sqrt(N_true) per bin, grey behind the ratios
        e, t = np.asarray(models[0]["edges"], float), np.asarray(models[0]["truth"], float)
        with np.errstate(divide="ignore"):
            d = np.where(t > 0, 1 / np.sqrt(t), np.nan)
        for y in (1 + d, 1 - d):   # black dotted outlines: a fill would read as an arm's seed band (repo-reviewer 5402c965b)
            r.stairs(y, e, baseline=None, color="k", linestyle=":", lw=0.9, zorder=6)
        ax.plot([], [], color="k", linestyle=":", lw=0.9, label=spec["truth_band"])
    if spec.get("ratio_ticks"):   # labelled ratio ticks on a linear ratio_lim axis (its limits alone are labelled otherwise)
        r.set_yticks(spec["ratio_ticks"], [f"{t:g}" for t in spec["ratio_ticks"]])
    if spec.get("xscale"):   # the ratio panel shares x (hist_ratio), so it follows
        ax.set_xscale(spec["xscale"], **spec.get("xscale_kw", {}))   # e.g. asinh's linear_width
        if spec["xscale"] == "log":   # under two decades the log formatter labels every minor tick: 1, 2, 5 x 10^e only
            import matplotlib.ticker as mt
            lo, hi = ax.get_xlim()
            subs = (1, 2, 5) if hi / max(lo, 1e-300) < 100 else (1,)   # past two decades 2 and 5 crowd ("5001000")
            # m x 10^e listed by hand: under a decade LogLocator falls back to linear steps that crowd at the top of a
            # log axis (cold read 2026-12-15: "800900"), so its own tick count never showed the gap; then 1-2-3-5-7, then
            # every m x 10^e (300, 400 over 250-415), else at most four round values
            def at(ms):
                return [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                        for m in ms if lo <= m * 10.0 ** e <= hi]
            t3 = next((t for t in (at(subs), at((1, 2, 3, 5, 7)), at(range(1, 10))) if len(t) >= 2), None)
            loc = mt.FixedLocator(t3 if t3 else mt.MaxNLocator(nbins=3).tick_values(lo, hi))
            for a in (ax, r):
                a.xaxis.set_major_locator(loc)
                a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
                a.xaxis.set_minor_formatter(mt.NullFormatter())
        if spec["xscale"] == "asinh":   # AsinhLocator crowds 0, +-10^e of the linear width into one spot ("-10^-1 0 10^-1")
            import matplotlib.ticker as mt
            c = spec.get("xscale_kw", {}).get("linear_width", 1.0)
            lo, hi = ax.get_xlim()
            T = lambda v: np.arcsinh(v / c)
            gap = (T(hi) - T(lo)) / 10   # labels at least a tenth of the axis apart
            cand = [sg * 10.0 ** e for e in range(int(np.floor(np.log10(c))) - 1, int(np.ceil(np.log10(max(abs(lo), abs(hi), c)))) + 1)
                    for sg in (1, -1) if lo <= sg * 10.0 ** e <= hi]
            keep = [0.0] if lo <= 0 <= hi else []
            for v in sorted(cand, key=abs, reverse=True):   # the outer decades first: they carry the range
                if all(abs(T(v) - T(k)) >= gap for k in keep):
                    keep.append(v)
            for a in (ax, r):
                a.xaxis.set_major_locator(mt.FixedLocator(sorted(keep)))
                a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"${v:g}$"))
                # unlabelled minors at m x 10^e (cold read 2026-12-19: values between decades could not be read)
                a.xaxis.set_minor_locator(mt.FixedLocator([sg * m * 10.0 ** e for e in range(int(np.floor(np.log10(c))) - 1, 12)
                                                           for m in range(1, 10) for sg in (1, -1)
                                                           if lo <= sg * m * 10.0 ** e <= hi and m * 10.0 ** e >= c]))   # none inside the linear width: they pile up on 0
        ax.tick_params(axis="x", which="both", labelbottom=False)   # the scale change re-labels the main panel
    if spec.get("xlabel"):   # the shared x label sits on the ratio axis: the main axes carries it hidden, so the legend file names it
        ax.set_xlabel(spec["xlabel"])
        ax.xaxis.label.set_visible(False)
    lab = r.yaxis.label   # a ratio label taller than its panel runs into the histogram above: shrink it to fit
    while lab.get_text() and lab.get_fontsize() > ps.LEGEND_MIN_PT:
        fig.canvas.draw()
        rd = fig.canvas.get_renderer()
        if lab.get_window_extent(rd).height <= 0.95 * r.get_window_extent(rd).height:
            break
        lab.set_fontsize(lab.get_fontsize() - 0.5)
    if spec.get("ylabel"):   # weighted histograms (e.g. sum |V| per bin) are not event counts
        ax.set_ylabel(spec["ylabel"])
        pos = [v for m in models for v in (*m["pred"], *m["truth"]) if v > 0]
        ax.set_ylim(bottom=min(pos) / 2)   # true_pred_hist's 0.5 floor is for counts: it would hide bins of sum |V| < 0.5
    if spec.get("ylim"):   # a spec ylim wins ([None, top] keeps the bottom set above)
        ax.set_ylim(*spec["ylim"])
    return fig, ax, ax


def _density(ps, ax, r, kw, bins=80):
    """an arm of many points as a 2D histogram under the lines (zorder 1): events per bin on a log colour scale with
    its colour bar beside the panel (ps.colorbar, "$N_{\\rm ev}$"), a grey map cut to [0.3, 0.85] so a single event
    shows and the lines stay visible over the bulk; a grey square in the legend."""
    import matplotlib.colors as mc
    import matplotlib.pyplot as plt
    x, y = np.array([d["x"] for d in r]), np.array([d["y"] for d in r])
    h, xe, ye = np.histogram2d(x, y, bins=bins)
    cmap = mc.LinearSegmentedColormap.from_list("ev", plt.get_cmap("Greys")(np.linspace(0.3, 0.85, 256)))
    m = ax.pcolormesh(xe, ye, np.ma.masked_equal(h.T, 0), cmap=cmap, norm=mc.LogNorm(1, max(h.max(), 2)), zorder=1,
                      rasterized=True)
    ps.colorbar(ax, m, r"$N_{\rm ev}$")
    ax.plot([], [], marker="s", linestyle="None", ms=6, color=cmap(0.6), label=kw.get("label"))


def panels(ps, spec, recs):
    """One row of panels sharing the y axis (one per value of a scanned setting, e.g. D_train), records {panel, arm,
    x, y}; spec "panels": [{label, xticks?}] (the label in the panel's corner, spec "panel_loc"); the legend in the
    first panel. One row, never a grid with holes (Joaquin 2026-12-04: one arm at one D_train per panel)."""
    P = spec["panels"]
    nc = spec.get("ncols") or len(P)   # "ncols": wrap into rows of nc panels (a long row reads too small); the
    nr = -(-(len(P) + bool(spec.get("legend_spare"))) // nc)   # last row's unused boxes are removed; legend_spare:
    # one more box after the panels for the legend alone (a full grid otherwise has none)
    share = spec.get("sharey", True)   # false: each panel's y range fits its own data, its y label from its panel entry
    lp = spec.get("legend_panel", 0)   # the panel holding the legend (default the first)
    each = bool(spec.get("legend_each"))   # true: every panel's legend names its own arms (panels of different arms)
    fig, axs = ps.figure(ncols=nc, nrows=nr, sharey=share)
    axs = np.atleast_1d(axs).ravel()
    spare = axs[len(P)] if len(axs) > len(P) and not each else None   # the spare box holds the legend alone
    for ax in axs[len(P) + (spare is not None):]:   # the spare box kept only when it holds the legend
        fig.delaxes(ax)
    axs = axs[:len(P)]
    # one row of standard boxes is wider than the page: shown scaled down, as the 3x4 grids (Joaquin 2026-11-17);
    # one row because a grid leaves holes and his panels are read side by side along D_train (2026-12-04)
    fig._ps_scaled = True
    for i, (ax, pn) in enumerate(zip(axs, P)):
        for arm, a in spec["arms"].items():
            r = sorted((d for d in recs if d["arm"] == arm and d["panel"] == i), key=lambda d: d["x"])
            if r:
                kw = dict(_style(ps, a), label=a.get("label") if (i == lp or each) and spare is None else None)
                if a.get("density"):   # many events: a 2D histogram, shade from clear to the arm's colour by log count
                    _density(ps, ax, r, kw)
                elif a.get("band"):   # a shaded range {x, lo, hi} per record (e.g. a reference level's spread), behind the points
                    ax.fill_between([d["x"] for d in r], [d["lo"] for d in r], [d["hi"] for d in r], color=kw.get("color", ps.C.grey),
                                    alpha=0.25, lw=0, zorder=0, label=kw.get("label"))
                elif any("yerr" in d for d in r):   # as in metric: [below, above] per point, or one symmetric value
                    e = np.array([v if isinstance(v, (list, tuple)) else [v, v] for v in (d.get("yerr", 0) for d in r)], float).T
                    xe = np.array([v if isinstance(v, (list, tuple)) else [v, v] for v in (d.get("xerr", 0) for d in r)], float).T
                    eb = ax.errorbar([d["x"] * a.get("dx", 1) for d in r], [d["y"] for d in r], yerr=e,   # dx: as in metric
                                     xerr=xe if any("xerr" in d for d in r) else None,
                                     capsize=0 if a.get("err_light") or pn.get("err_light") else 2, **kw)
                    if a.get("err_light") or pn.get("err_light"):   # many points: thin faint bars, so the markers carry the reading (an arm's, or a whole panel's)
                        for c in eb[2]:
                            c.set_alpha(0.3), c.set_linewidth(0.5)
                elif a.get("step"):   # a histogram: x the left bin edges plus the last right edge (its y repeated)
                    ax.step([d["x"] for d in r], [d["y"] for d in r], where="post", **dict(kw, marker=None))
                else:
                    ax.plot([d["x"] for d in r], [d["y"] for d in r], **kw)
            elif i == lp and a.get("key") and spare is None:   # a key alone: a container when the panel's arms are
                # errorbar containers, as matplotlib lists bare lines before containers (the legend left arms order)
                (ax.errorbar if any("yerr" in d for d in recs if d.get("panel") == i) else ax.plot)([], [], **_style(ps, a))
        _axes(ax, dict(spec, ylabel=spec.get("ylabel") if i == 0 else None, **{k: pn[k] for k in ("xlabel", "xscale") if k in pn}),
              "x", recs)
        if not share:
            # a panel may set its own yscale, ylinthresh and ylim (e.g. a loss on symlog beside a MSE on log)
            _axes(ax, dict(spec, ylabel=pn.get("ylabel", spec.get("ylabel") if i % nc == 0 else None),
                           **{k: pn[k] for k in ("yscale", "ylinthresh", "ylim") if k in pn}), "y",
                  [d for d in recs if d.get("panel") == i])
            for v in pn.get("vlines", []):   # marked x values with no points (e.g. a choice offered but never tried)
                ax.axvline(v, color=ps.C.grey, ls=":", lw=1, zorder=0)
            for v in pn.get("hlines", []):   # marked y values (e.g. 1 in a ratio panel)
                ax.axhline(v, color=ps.C.grey, ls=":", lw=1, zorder=0)
            if pn.get("xspan"):   # a shaded x range (e.g. an interval with no checkpoint), as metric's "xspan"
                s = pn["xspan"]
                ax.axvspan(s["lo"], s["hi"], color=ps.C.grey, alpha=0.2, lw=0, zorder=0)._ps_background = True
            if pn.get("yticks"):   # this panel's labelled y ticks (a log axis under a decade labels one tick otherwise)
                ax.set_yticks(pn["yticks"])
                ax.yaxis.set_minor_formatter(__import__("matplotlib.ticker").ticker.NullFormatter())
                ax.set_yticklabels(pn.get("yticklabels") or [f"${t:g}$" for t in pn["yticks"]])   # math text: a true minus sign
        if each and i > 0:   # on a shared y axis too (it sat under `not share`: the later panels drew no legend)
            ps.legend(ax, spec.get("legend", "upper left"))
        if pn.get("xticks") == []:   # arms side by side along x, named in the legend (as kind strip)
            ax.set_xticks([])
            ax.xaxis.set_minor_locator(__import__("matplotlib.ticker").ticker.NullLocator())
        elif pn.get("xticks"):
            import matplotlib.ticker as mt
            ax.set_xticks(pn["xticks"])
            ax.xaxis.set_minor_formatter(mt.NullFormatter())

            def _lab(v, _):   # every given tick labelled (the log formatter leaves 5x10^e out)
                e = int(np.floor(np.log10(v) + 1e-9)); m = v / 10.0 ** e
                return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else f"${m:.2g}\\times10^{{{e}}}$"
            ax.xaxis.set_major_formatter(mt.FuncFormatter(_lab))
            if pn.get("xticklabels"):   # named categories (e.g. a ladder of settings) in place of numbers
                ax.set_xticklabels(pn["xticklabels"])
                ax.xaxis.set_minor_locator(mt.NullLocator())   # no log minor ticks between categories (cold read 2026-12-22)
        if pn.get("xtop"):   # a second x scale on top at the same positions (e.g. epochs of each batch size at fixed steps)
            import matplotlib.ticker as mt
            t = ax.secondary_xaxis("top")
            t.set_xticks(pn["xtop"]["ticks"])
            t.set_xticklabels(pn["xtop"]["ticklabels"])
            t.xaxis.set_minor_locator(mt.NullLocator())
            if pn["xtop"].get("label"):
                t.set_xlabel(pn["xtop"]["label"])
        ps.process_label(ax, pn["label"], loc=pn.get("loc", spec.get("panel_loc", "upper right")))   # a panel may place its own label
    if share:
        _axes(axs[0], spec, "y", recs)
        if spec.get("yticks"):   # only the given y ticks labelled (as kind metric): a log axis under a decade crowds its minor labels
            axs[0].set_yticks(spec["yticks"])
            axs[0].yaxis.set_minor_formatter(__import__("matplotlib.ticker").ticker.NullFormatter())
            axs[0].set_yticklabels([f"{t:g}" for t in spec["yticks"]])
    for i, ax in enumerate(axs[1:], 1):
        if i % nc == 0 and share:
            ax.set_ylabel(spec.get("ylabel"))   # the first panel of each row carries the y axis's label
        if not spec.get("fixed_y"):   # fixed_y: the spec ylim kept, no growth for the legend (as kind metric)
            ps.make_room(ax)
    if spare is not None:
        spare._ps_h_mult = spec.get("spare_h_mult", 1.0)   # the legend's box no taller than its legend (a box alone in its row)
        for arm, a in spec["arms"].items():
            if a.get("label") and (a.get("key") or any(d["arm"] == arm for d in recs)):
                if a.get("band"):   # a shaded range keyed as a patch, as fill_between draws it
                    kw = _style(ps, a)
                    spare.fill_between([], [], [], color=kw["color"], alpha=0.25, lw=0, label=kw["label"])
                else:
                    spare.plot([], [], **_style(ps, a))
        # its frame, ticks and grid hidden but the axes kept on (save refuses a legend in an axes turned off)
        spare.tick_params(which="both", left=False, labelleft=False, bottom=False, labelbottom=False)
        for sp in spare.spines.values():
            sp.set_visible(False)
        spare.grid(False)
        return fig, spare, axs[0]
    return fig, axs[lp], axs[0]   # the process in the first panel; the legend in panel lp


KINDS = {"metric": metric, "panels": panels, "delta": delta, "truepred": truepred, "strip": strip}


def _legend_clear_of_label(ps, ax, proc_ax, spec):
    """A legend and the process label in one axes must not overlap: the legend font comes down to the style's floor."""
    if ax is not proc_ax or getattr(ax, "_ps_label", None) is None:
        return
    pt = float(ps.mpl.font_manager.FontProperties(size=ps.mpl.rcParams["legend.fontsize"]).get_size_in_points())
    kw = {"ncol": spec["ncol"]} if spec.get("ncol") else {}
    ps.layout(ax.figure)   # measured at the final plot box (long y tick labels narrow it: mimic_share 2026-12-08)
    while True:
        ax.figure.canvas.draw()
        r = ax.figure.canvas.get_renderer()
        g = 4 * ax.figure.dpi / 72   # 4 pt of gap: a label nearly touching the legend reads as one block (cold read 2026-12-14)
        if not ax.get_legend().get_window_extent(r).padded(g).overlaps(ax._ps_label.get_window_extent(r)):
            return
        if pt <= ps.LEGEND_MIN_PT:
            # still overlapping at the smallest legend font: the label goes just under the legend, on its own side
            bb = ax.get_legend().get_window_extent(r).transformed(ax.transAxes.inverted())
            ax._ps_label.set_y(bb.y0 - 0.02)
            ax._ps_label.set_va("top")
            return
        pt -= 0.5
        ps.legend(ax, spec.get("legend", "upper left"), fontsize=pt, **kw)


def _fit_top(ax, pad=0.1):
    """"fit_top": the smallest y top at which every step line or plotted point stays under the legend and process label
    (only the bins or points under each box count) and under the frame: no headroom beyond what they need (Joaquin
    2026-12-07: "I really don't understand the y axes limits"). Returns the y span it set, in axis-transform units."""
    from matplotlib.patches import StepPatch
    import plot_style as ps
    fig = ax.figure
    ps.layout(fig)   # measured at the final plot box (an h_mult box is taller: the legend takes less of it)
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    tr = ax.yaxis.get_transform()
    lo = tr.transform(np.array([ax.get_ylim()[0]]))[0]
    pts = []   # (x lo, x hi, y) per bin of a step line, per point of a line (x lo = x hi)
    for p in ax.patches:
        if isinstance(p, StepPatch):
            d = p.get_data()
            pts += list(zip(d.edges[:-1], d.edges[1:], d.values))
    for l in ax.lines:
        x, y = (np.asarray(v, float) for v in l.get_data())
        if x.size == y.size:
            pts += [(a, a, b) for a, b in zip(x, y)]
    P = np.array([q for q in pts if np.isfinite(q[2]) and (q[2] > 0 or ax.get_yscale() != "log")], float).reshape(-1, 3)
    if not len(P):
        return None
    T = lambda v: tr.transform(np.array([v]))[0]

    def under(bb):
        x0, x1 = ax.transData.inverted().transform(ax.transAxes.transform([[bb.x0, 0], [bb.x1, 0]]))[:, 0]
        return P[(P[:, 1] >= x0) & (P[:, 0] <= x1), 2]

    need = [(1 - pad, P[:, 2].max())]   # (axes fraction, value that must sit under it)
    boxes = [m.get_window_extent(rd).transformed(ax.transAxes.inverted())
             for m in (ax.get_legend(), getattr(ax, "_ps_label", None)) if m is not None]
    for bb in boxes:
        v = under(bb)
        if bb.y0 + bb.y1 >= 1 and len(v):   # a box in the upper half by its centre (a tall legend reaches below 0.5)
            need.append((bb.y0 - pad, v.max()))
    hi = max(lo + (T(v) - lo) / f for f, v in need)
    # a box in the lower half: the bottom lowered until the points under it sit above it
    for bb in boxes:
        v = under(bb)
        if bb.y0 + bb.y1 < 1 and len(v):
            f, t = bb.y1 + pad, T(v.min())
            lo = min(lo, (t - f * hi) / (1 - f))
    ax.set_ylim(*tr.inverted().transform(np.array([lo, hi])))
    ax._ps_fit_top = True   # ps.save's make_room would grow it again (its step-patch boxes span the whole panel)
    return hi - lo


def box(ps, spec, recs):
    fig, ax = ps.figure(**({"figsize": (ps.figsize(1, 1, "full")[0], spec["height"])} if spec.get("height") else {}))
    G, arms = spec["groups"], [k for k in spec["arms"] if any(d["arm"] == k for d in recs)]
    w = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        a = spec["arms"][arm]
        c = _style(ps, a)["color"]
        data = [[d["y"] for d in recs if d["arm"] == arm and d["group"] == g] for g in range(len(G))]
        pos = [g - 0.4 + w * (j + 0.5) for g in range(len(G))]   # group g at y = g, inverted below: first on top
        keep = [i for i, v in enumerate(data) if v]
        boxed = [i for i in keep if len(data[i]) > 1 and spec.get("boxes", True)]   # a box of one value is a bare line over its marker: marker only; "boxes": false, markers only (a few seeds)
        fc = "none" if a.get("open") or a.get("hatch") else c   # "hatch": unfilled, hatched (not one of two runs' filled/open)
        mk = a.get("marker") or "o"
        if boxed:
            ax.boxplot([data[i] for i in boxed], positions=[pos[i] for i in boxed], widths=0.8 * w, vert=False,
                       whis=(0, 100), patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": fc, "edgecolor": c, "alpha": 1, **({"hatch": a["hatch"]} if a.get("hatch") else {})},
                       medianprops={"color": "white" if fc != "none" else c, "lw": 1.5},
                       whiskerprops={"color": c}, capprops={"color": c}, flierprops={"marker": ""})
        if a.get("median_marker"):   # the median as a marker too: a median on the box edge (q25 = median) shows no line
            ax.plot([np.median(data[i]) for i in keep], [pos[i] for i in keep], ls="None", marker=a["median_marker"],
                    ms=5, color=c, mfc="white", zorder=5)
        for i in keep:   # "mark_n": a group of at most mark_n values also shows each value, its box too narrow to see
            if not spec.get("boxes", True) or len(data[i]) <= max(spec.get("mark_n", 0), 1):   # no box: every value marked
                jit = spec.get("jitter", 0) * w   # "jitter": the values spread over this fraction of the arm's row, so equal ones stay apart
                ax.plot(data[i], pos[i] + (np.linspace(-jit, jit, len(data[i])) if len(data[i]) > 1 else np.zeros(1)), ls="None", marker=mk,
                        ms=5 if len(data[i]) == 1 else 4, color=c, mfc="none" if a.get("open") else c)
        if boxed:   # legend key of the arm's boxes, holding no data (the collision test skips it)
            ax.fill([], [], facecolor=fc, edgecolor=c, hatch=a.get("hatch"), label=a.get("label"))[0]._ps_background = True
        else:   # no box drawn: the key is the marker drawn
            ax.plot([], [], ls="None", marker=mk, ms=5, color=c, mfc="none" if a.get("open") else c, label=a.get("label"))
    for g in spec.get("rule_before", []):   # a grey rule above group g: a set of rows apart (e.g. a control)
        ax.axhline(g - 0.5, color=ps.C.grey, lw=1)
    ax.set_yticks(range(len(G)))
    ax.set_yticklabels(G)
    ax.set_ylim(len(G) - 0.5, -0.5)
    ax._ps_h_mult = max(1.0, spec.get("row_in", 0) * len(G) / ps.PLOT_H_IN)   # row_in: inches per group row
    ax._ps_equal_limits = True   # ps.make_room leaves the group rows: the legend's room is a band above the first group (_grow_top)
    ax.tick_params(axis="y", which="both", length=0)
    _axes(ax, spec, "x")
    if spec.get("xticks"):   # explicit x ticks (a symlog axis's default ticks run together)
        ax.set_xticks(spec["xticks"])
        if spec.get("xticklabels"):
            ax.set_xticklabels(spec["xticklabels"])
    return fig, ax, ax


KINDS["box"] = box


def ranked(ps, spec, recs):
    fig, ax = ps.figure(**({"figsize": (ps.figsize(1, 1, "full")[0], spec["height"])} if spec.get("height") else {}))
    ax._ps_h_mult = spec.get("h_mult", 1.0)   # many rows: a taller plot box ("height" alone is reset by ps.layout)
    rs = recs if spec.get("order") == "given" else sorted(recs, key=lambda d: d["x"])
    if spec.get("xspan"):
        s = spec["xspan"]
        ax.axvspan(s["lo"], s["hi"], color=ps.C.grey, alpha=0.2, lw=0, zorder=0, label=s.get("label"))._ps_background = True
    for v in spec.get("vlines", []):
        ax.axvline(v, color=ps.C.grey, ls=":", lw=1, zorder=0)
    seen = set()
    # records with a "row" share that row (labelled once), each arm dodged in y by its order in spec["arms"]
    rows = list(dict.fromkeys(d["row"] for d in rs)) if all("row" in d for d in rs) else None
    arms = list(spec["arms"])
    # "headings" [[row, label]] (with "row" records): a bold heading row above that row, naming the group of rows below it
    hd = {r: t for r, t in spec.get("headings", [])} if rows is not None else {}
    assert set(hd) <= set(rows or []), f"headings name rows not drawn: {set(hd) - set(rows or [])}"
    Y, H, k = [], [], 0
    for r in (rows or range(len(rs))):
        if r in hd:
            H.append((k, hd[r]))
            k += 1
        Y.append(k)
        k += 1
    for i, d in enumerate(rs):
        kw = _style(ps, spec["arms"][d["arm"]])
        lab = kw.get("label") if spec.get("legend", "none") != "none" and d["arm"] not in seen else None
        seen.add(d["arm"])
        kw.update(linestyle="None", label=lab)
        y = i if rows is None else Y[rows.index(d["row"])] + 0.25 * (arms.index(d["arm"]) - (len(arms) - 1) / 2)
        ax.errorbar([d["x"]], [y], xerr=np.array(d.get("xerr", [0, 0]), float).reshape(2, 1), capsize=2, **kw)
    n = len(rs) if rows is None else len(rows)
    labs = ([d.get("label", spec["arms"][d["arm"]]["label"]) for d in rs] if rows is None else
            [next(d.get("label", r) for d in rs if d["row"] == r) for r in rows])
    ax.set_yticks(list(Y[:n]) + [y for y, _ in H])
    tex = __import__("matplotlib").rcParams["text.usetex"]   # usetex ignores fontweight: a heading is \\textbf there
    ax.set_yticklabels(labs + [rf"\textbf{{{t}}}" if tex else t for _, t in H])
    for t in ax.get_yticklabels()[n:]:   # a group heading: bold and grey on its own row (grey shows where bold does not)
        t.set_fontweight("bold")
        t.set_color(ps.C.grey)
    for y, _ in H:
        if y > 0:   # a grey rule above every heading but the top one, closing the group above
            ax.axhline(y - 0.5, color=ps.C.grey, lw=0.8, zorder=0)
    ax.set_ylim(n + len(H) - 0.5, -0.5)
    ax.tick_params(axis="y", which="both", length=0)
    for i in spec.get("rule_before", []):   # a grey rule above row i, setting groups of rows apart
        ax.axhline(Y[i] - 0.5, color=ps.C.grey, lw=0.8, zorder=0)
    _axes(ax, spec, "x")
    if spec.get("xticks"):
        ax.set_xticks(spec["xticks"])
        ax.set_xticklabels(spec.get("xticklabels") or [f"{v:g}" for v in spec["xticks"]])
        ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    return fig, ax, ax


KINDS["ranked"] = ranked


def stack(ps, spec, recs):
    P = spec.get("panels")
    if P:   # one panel per entry, records carry "panel"; groups shared on y, tick labels on the first panel only
        fig, axs = ps.figure(ncols=len(P), sharey=True)
        for i, (ax, pn) in enumerate(zip(axs, P)):
            _stack_ax(ps, ax, spec, [d for d in recs if d.get("panel", 0) == i], legend=i == spec.get("legend_panel", 0))
            ps.process_label(ax, pn["label"], loc=spec.get("process_loc", "upper right"))
        axs[0].tick_params(axis="y", labelleft=True)
        for ax in axs[1:]:
            ax.tick_params(axis="y", labelleft=False)
        return fig, axs[spec.get("legend_panel", 0)], None
    fig, ax = ps.figure(**({"figsize": (ps.figsize(1, 1, "full")[0], spec["height"])} if spec.get("height") else {}))
    _stack_ax(ps, ax, spec, recs)
    return fig, ax, ax


def _stack_ax(ps, ax, spec, recs, legend=True):
    G = spec["groups"]
    S = spec.get("sets") or [{}]
    h = 0.7 / len(S)
    for k, st in enumerate(S):
        pos = np.arange(len(G)) - 0.35 + h * (k + 0.5)
        left = np.zeros(len(G))
        for arm, a in spec["arms"].items():
            y = np.zeros(len(G))
            for d in recs:
                if d["arm"] == arm and d.get("set", 0) == k:
                    y[d["group"]] += d["y"]
            ax.barh(pos, y, left=left, height=h * (0.92 if len(S) > 1 else 1), color=_style(ps, a)["color"],
                    hatch=st.get("hatch"), **({"edgecolor": "white", "linewidth": 0} if len(S) > 1 else {}),
                    label=a.get("label") if k == 0 and legend else None)
            left += y
    for st in S if len(S) > 1 and legend else ():
        ax.barh([0], [0], color="white", edgecolor="black", hatch=st.get("hatch"), label=st["label"])
    ax.set_yticks(range(len(G)))
    ax.set_yticklabels(G)
    ax.set_ylim(len(G) - 0.5, -0.5)
    ax._ps_h_mult = max(1.0, spec.get("row_in", 0) * len(G) / ps.PLOT_H_IN)
    ax._ps_equal_limits = True   # the legend's room is a band above the first bar (_grow_top), as for "box"
    ax.tick_params(axis="y", which="both", length=0)
    _axes(ax, spec, "x")


KINDS["stack"] = stack


def rows(ps, spec, recs):
    """Named rows (one per process) in panels stacked one per class, x shared: records {panel, row (the row's
    label), arm, x, xerr? ([below, above])}; rows in their records' order, first on top; spec panels [{label}], row_in (inches per row), xticks
    (+ xticklabels),
    legend_panel, join (false: no joining line), ticks_every (true: x tick labels under every panel), a panel's vlines (x values drawn dotted; vline_label names them in the legend); each row's arms joined by a
    thin grey line, so which way it moved reads at a glance."""
    P = spec["panels"]
    R = [list(dict.fromkeys(d["row"] for d in recs if d["panel"] == i)) for i in range(len(P))]
    fig, axs = ps.figure(nrows=len(P), sharex=True)
    axs = np.atleast_1d(axs)
    for i, (ax, pn) in enumerate(zip(axs, P)):
        pos = {r: k for k, r in enumerate(R[i])}
        for r in R[i]:
            x = [d["x"] for d in recs if d["panel"] == i and d["row"] == r]
            if spec.get("join", True):   # false: rows whose arms carry error bars, which the line would run into
                ax.plot([min(x), max(x)], [pos[r]] * 2, color=ps.C.grey, lw=0.6, zorder=1)
        for arm, a in spec["arms"].items():
            r = [d for d in recs if d["panel"] == i and d["arm"] == arm]
            kw = dict(_style(ps, a), linestyle="None", zorder=a.get("zorder", 2), label=a.get("label") if i == spec.get("legend_panel", 0) else None)
            if a.get("open"):   # a white face: the joining line showed through an open marker as a dash (cold read)
                kw["mfc"] = "white"
            y = [pos[d["row"]] + a.get("dy", 0) + d.get("dy", 0) for d in r]   # dy: a y dodge in rows (arms sharing a row)
            if any("xerr" in d for d in r or [d for d in recs if d["arm"] == arm]):   # [below, above] per point, as in "panels"; an arm absent from this panel keeps its error bar and place in the legend
                ax.errorbar([d["x"] for d in r], y, xerr=np.array([d.get("xerr", [0, 0]) for d in r], float).reshape(-1, 2).T, capsize=2, **kw)
            else:
                ax.plot([d["x"] for d in r], y, **kw)
        for k, v in enumerate(pn.get("vlines", [])):   # a reference level (e.g. the control row's median), named once by vline_label
            ax.axvline(v, color=ps.C.grey, ls=":", lw=1, zorder=0,
                       label=spec.get("vline_label") if k == 0 and i == spec.get("legend_panel", 0) else None)
        ax.set_yticks(range(len(R[i])))
        ax.set_yticklabels(R[i], fontsize=spec.get("row_pt", ps.LEGEND_MIN_PT))
        # a band above the first row for the panel label (1.5 rows) and the legend (3.5 rows more), so every row
        # keeps row_in inches; _grow_top (draw) opens it further only if a label still meets a row
        band = spec.get("band", 1.5 + 3.5 * (i == spec.get("legend_panel", 0)))   # "band": rows of headroom, when the legend needs less (a short legend beside the label)
        ax.set_ylim(len(R[i]) - 0.5, -0.5 - band)
        ax._ps_h_mult = spec.get("row_in", 0.13) * (len(R[i]) + band) / ps.PLOT_H_IN
        ax._ps_equal_limits = True
        ax.tick_params(axis="y", which="both", length=0)
        ax.grid(False, axis="y")
        _axes(ax, spec, "x")
        if spec.get("xticks"):   # categorical x (e.g. one column per encoding entry)
            ax.set_xticks(spec["xticks"], spec.get("xticklabels") or [f"{t:g}" for t in spec["xticks"]])
            ax.xaxis.set_minor_locator(ps.mpl.ticker.NullLocator())
        if spec.get("ticks_every"):   # x tick labels under every panel (a long stack's upper rows were misread by decades)
            ax.tick_params(axis="x", labelbottom=True)
        if i < len(P) - 1:
            ax.set_xlabel("")
        if pn.get("label"):
            ps.process_label(ax, pn["label"], loc=pn.get("loc", spec.get("panel_loc", "upper right")))   # a panel may place its own label
    axs[-1].set_xlabel(spec.get("xlabel"))
    return fig, axs[spec.get("legend_panel", 0)], None


KINDS["rows"] = rows


def diag(ps, spec, recs):
    P = spec["panels"]
    nc = spec.get("ncols", 2)   # one row (ncols = the panel count) leaves no empty cell for an odd count
    fig, axs = ps.figure(ncols=nc, nrows=-(-len(P) // nc))
    fig._ps_scaled = nc > 2   # a row wider than the page is shown scaled down, as kind "panels" does
    axs = np.atleast_1d(axs).ravel()
    spare = axs[len(P)] if spec.get("legend_spare") and len(axs) > len(P) else None   # an odd count's free cell: the legend alone
    for ax in axs[len(P) + (spare is not None):]:
        fig.delaxes(ax)
    axs = axs[:len(P)]
    for i, (ax, pn) in enumerate(zip(axs, P)):
        r = [d for d in recs if d["panel"] == i]
        ax.plot([1, 1], [1, 1], color=ps.C.grey, ls="--", marker="None", label=spec.get("diag_label"), zorder=1)
        # "arms" (optional): several point styles, records carry "arm"; a "key" arm is a legend entry in the legend's panel
        arms = spec.get("arms") or {None: spec["point"]}
        lp = spec.get("legend_panel", 0)   # the panel holding the legend (default the first)
        for arm, a in arms.items():
            ra = [d for d in r if d.get("arm") == arm]
            if ra or (i == lp and a.get("key")):
                kw = _style(ps, a)
                kw["linestyle"] = "None"
                if any("xerr" in d or "yerr" in d for d in ra):   # [below, above] per point, as in "panels"
                    e = {k: np.array([d.get(k, [0, 0]) for d in ra], float).T for k in ("xerr", "yerr")}
                    eb = ax.errorbar([d["x"] for d in ra], [d["y"] for d in ra], capsize=0, **e, **kw)
                    for c in eb[2]:
                        c.set_alpha(0.4), c.set_linewidth(0.6)
                else:
                    ax.plot([d["x"] for d in ra], [d["y"] for d in ra], **kw)
        for k in "xy":
            _axes(ax, spec, k)
        ax._ps_equal_limits = True   # ps.make_room leaves the limits: _open_equal sets them
        if pn.get("label"):   # a single-panel figure may carry no label
            ps.process_label(ax, pn["label"], loc=pn.get("loc", "upper left"))   # a panel may place its label where its points are not
    if spare is not None:
        spare.plot([], [], color=ps.C.grey, ls="--", marker="None", label=spec.get("diag_label"))
        for a in (spec.get("arms") or {}).values():
            if a.get("label"):
                spare.plot([], [], **dict(_style(ps, a), linestyle="None"))
        spare.tick_params(which="both", left=False, labelleft=False, bottom=False, labelbottom=False)
        for sp in spare.spines.values():
            sp.set_visible(False)
        spare.grid(False)
        spare._ps_spare = True
        return fig, spare, None
    return fig, axs[spec.get("legend_panel", 0)], None


KINDS["diag"] = diag


def _open_equal(ps, axs, toward="lower right", margin=0.04):
    """y = x panels: one range on both axes of every panel, the data's (4% margin in decades); then each panel whose
    legend or label covers a point opens its own y range on that box's side, exactly as far as the box's measured
    extent needs to clear the points under it (x stays, so points under the box keep their place in x). A panel with
    nothing covered keeps the equal range (cold read 2026-12-14: opening every axis of every panel in 5% steps put
    2.7 empty decades into dtd_level_shape, its right panel holding no legend at all). `toward` is unused (kept
    for callers)."""
    pts = {}
    for ax in axs:
        P = [xy for ln in ax.get_lines()[1:] for xy in ln.get_xydata()]
        P += [xy for c in ax.collections if hasattr(c, "get_segments") for g in c.get_segments() for xy in g]
        pts[ax] = np.array(P, float).reshape(-1, 2)   # error bars inside the range too
    A = np.concatenate(list(pts.values()))
    lo, hi = float(np.nanmin(A)), float(np.nanmax(A))
    L, H = lo / (hi / lo) ** margin, hi * (hi / lo) ** margin
    for ax in axs:
        ax.set_xlim(L, H); ax.set_ylim(L, H); ax.get_lines()[0].set_data([L, H], [L, H])
    fig = axs[0].figure
    ps.layout(fig)   # measured at the final plot boxes
    pad = 1.5 * (fig.dpi / 72.0) * max([0.5 * ln.get_markersize() for ln in fig.axes[0].get_lines()] + [3.0])
    for ax in axs:
        for _ in range(4):   # a box on each side: opening one moves the points under the other; settles in two
            fig.canvas.draw()
            R = fig.canvas.get_renderer()
            movers = [m for m in (ax.get_legend(), getattr(ax, "_ps_label", None)) if m is not None]
            bad = [m for m in movers if ps._collides(ax, m, R)]
            if not bad:
                break
            ab = ax.get_window_extent(R)
            yl, yh = np.log10(ax.get_ylim())
            P = pts[ax][np.all(pts[ax] > 0, axis=1)]
            px = ax.transData.transform(P)[:, 0]
            for m in bad:
                bb = m.get_window_extent(R).padded(pad)
                y = np.log10(P[(px >= bb.x0) & (px <= bb.x1), 1])   # the points under the box's x span
                if not y.size:   # the box meets only error bars of points outside its span: y opening cannot clear them
                    continue
                f0, f1 = (bb.y0 - ab.y0) / ab.height, (bb.y1 - ab.y0) / ab.height
                if f0 > 1 - f1:   # the box hangs from the top: every such point below its bottom edge f0
                    yh = max(yh, yl + (y.max() - yl) / f0)
                else:             # it stands on the bottom: every such point above its top edge f1
                    yl = min(yl, (y.min() - f1 * yh) / (1 - f1))
            ax.set_ylim(10 ** yl, 10 ** yh)


def _grow_top(ps, ax, step=0.1):
    """Horizontal boxes (first group on top): the legend's room is a free band above the first group, opened in steps
    of a tenth of a row until no box or whisker meets the legend."""
    ps.layout(ax.figure)   # measured at the final plot box (ps.save lays out again, the box unchanged)
    lo, hi = ax.get_ylim()   # inverted: lo the bottom (last group + 0.5), hi the top (-0.5)
    for i in range(60):
        ax.set_ylim(lo, hi - step * i)
        ax.figure.canvas.draw()
        R = ax.figure.canvas.get_renderer()
        bbs = [m.get_window_extent(R) for m in (ax.get_legend(), getattr(ax, "_ps_label", None)) if m is not None]
        # a box's whisker is a segment: its extent, not only its end points, must clear the legend and the label
        if not any(a.get_window_extent(R).overlaps(bb) for bb in bbs for a in ax.get_lines() + [p for p in ax.patches
                   if not getattr(p, "_ps_background", False)]):
            return


def bubble(ps, spec, recs):
    """Markers whose area (and optionally colour) carry more quantities. Records {panel, x, y, s (area, pt^2), c
    (colour value, with spec cbar), color (a plot_style.C name, without cbar; default grey), open (true: a ring),
    marker?}; keys panels [{label}], ncols (default 1: panels stacked one per row; 2: a grid read across), xlabel,
    ylabel, xscale, yscale, xlim, ylim, xticks (+ xticklabels), yticks, cbar {label, log, vmin, vmax} (optional: the
    same colour bar beside each panel); legend keys [{label, s, open, marker?, color?}] in panel legend_panel (default 0)."""
    import matplotlib as mpl
    P = spec["panels"]
    nc = spec.get("ncols", 1)
    fig, axs = ps.figure(ncols=nc, nrows=-(-len(P) // nc))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(P):]:
        fig.delaxes(ax)
    cb = spec.get("cbar")
    if cb:
        vals = [d["c"] for d in recs if d.get("c") is not None]
        norm = (mpl.colors.LogNorm if cb.get("log") else mpl.colors.Normalize)(cb.get("vmin", min(vals)), cb.get("vmax", max(vals)))
        cmap = mpl.colormaps["viridis"]
    colr = lambda d: cmap(norm(d["c"])) if cb and d.get("c") is not None else getattr(ps.C, d.get("color", "grey"), d.get("color", "grey"))
    for i, (ax, pn) in enumerate(zip(axs, P)):
        for d in recs:
            if d["panel"] != i:
                continue
            col = colr(d)
            kw = ({"facecolors": "none", "edgecolors": col, "linewidths": 0.8} if d.get("open") else {"color": col, "linewidths": 0})
            ax.scatter([d["x"]], [d["y"]], s=d["s"], marker=d.get("marker", "o"), zorder=2 + bool(d.get("open")), **kw)   # rings over disks
        for k in "xy":
            _axes(ax, spec, k)
        if spec.get("xticks"):
            ax.set_xticks(spec["xticks"])
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_xticklabels(spec.get("xticklabels") or [f"{t:g}" for t in spec["xticks"]])
        if spec.get("yticks"):
            ax.set_yticks(spec["yticks"])
            ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_yticklabels([f"{t:g}" for t in spec["yticks"]])
        ps.process_label(ax, pn["label"], loc=pn.get("loc", spec.get("panel_loc", "upper right")))   # a panel may place its own label
        if cb:
            ps.colorbar(ax, mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cb.get("label", ""))
    for k in spec.get("keys", []):
        c = getattr(ps.C, k.get("color", "grey"), k.get("color", "grey"))
        kw = ({"facecolors": "none", "edgecolors": c, "linewidths": 0.8} if k.get("open") else {"color": c, "linewidths": 0})
        axs[spec.get("legend_panel", 0)].scatter([], [], s=k["s"], marker=k.get("marker", "o"), label=k["label"], **kw)
    return fig, axs[spec.get("legend_panel", 0)], None


KINDS["bubble"] = bubble


def draw(spec, out=None):
    import plot_style as ps
    ps.use()
    recs = spec["records"]
    if isinstance(recs, str):
        recs = json.load(open(_path(recs)))
    missing = {d.get("arm") for d in recs} - set(spec.get("arms", {})) - ({None} if spec["kind"] in ("diag", "bubble") else set())
    assert not missing, f"records of arms the spec does not style: {sorted(missing)}"   # nothing dropped silently
    fig, leg_ax, proc_ax = KINDS[spec["kind"]](ps, spec, recs)
    kw = dict(**({"ncol": spec["ncol"]} if spec.get("ncol") else {}),
              **({"fontsize": ps.LEGEND_MIN_PT} if spec.get("legend_pt") == "min" else {}),
              **({"title": spec["legend_title"]} if spec.get("legend_title") else {}))   # e.g. the process, heading its arms
    if "title" in kw and "fontsize" in kw:
        kw["title_fontsize"] = kw["fontsize"]
    if spec.get("legend") != "none":   # "none": this panel's legend is the figure's one legend, drawn in another panel
        ps.legend(leg_ax, spec.get("legend", "upper left"), **kw)
    if spec.get("process") and proc_ax is not None:
        ps.process_label(proc_ax, spec["process"], loc=spec.get("process_loc", "upper right"))
        if spec.get("legend") != "none":
            _legend_clear_of_label(ps, leg_ax, proc_ax, spec)
    # a strip's legend names every arm; any other kind asks with "room": grow the y range until it clears the points
    if spec["kind"] == "diag":
        axs = [a for a in fig.axes if not getattr(a, "_ps_spare", False)]
        _open_equal(ps, axs, toward=spec.get("legend", "lower right"))
        if spec.get("same_y"):   # every panel on the widest opened y range, so the panels compare
            lo, hi = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
            for a in axs:
                a.set_ylim(lo, hi)
    elif spec["kind"] in ("box", "stack"):
        _grow_top(ps, leg_ax)
    elif spec["kind"] == "rows":
        for ax in fig.axes:
            if getattr(ax, "_ps_label", None) is not None:
                _grow_top(ps, ax)
    elif spec.get("fixed_y"):   # "fixed_y": the spec's ylim as given, make_room (also run by ps.save) not growing it
        leg_ax._ps_fit_top = True
    elif spec.get("fit_top") and isinstance(spec.get("legend_locs"), list) and spec.get("legend") != "none":
        # the legend where the data leave it the most room: each place tried, the smallest fitted y span kept (cold
        # read 2026-12-15: an upper-right legend over a flat spectrum pushed the top 7-14 decades above the data)
        y0, best = leg_ax.get_ylim(), None
        for loc in spec["legend_locs"]:
            leg_ax.set_ylim(*y0)
            ps.legend(leg_ax, loc, **kw)
            sp = _fit_top(leg_ax, pad=spec.get("fit_pad", 0.1))
            if sp is not None and (best is None or sp < best[0] - 1e-9):
                best = (sp, loc)
        if best:
            leg_ax.set_ylim(*y0)
            ps.legend(leg_ax, best[1], **kw)
            _fit_top(leg_ax, pad=spec.get("fit_pad", 0.1))
    elif spec.get("fit_top"):
        _fit_top(proc_ax if spec.get("legend_cell") else leg_ax, pad=spec.get("fit_pad", 0.1))
    elif spec["kind"] == "strip" or spec.get("room"):
        ps.make_room(leg_ax)
    _sum_margin(fig)
    return ps.save(fig, _path(out or spec["out"]))


def _sum_margin(fig, px=6):
    """mathtext's large \\sum inks a few pixels past the extent it reports, so a y label holding one was cut at the
    figure's left edge by the tight bounding box (fresh reader, 2026-12-07): an invisible mark px pixels further left
    widens the box."""
    fig.canvas.draw()
    for ax in fig.axes:
        lab = ax.yaxis.label
        if "\\sum" in lab.get_text():
            bb = lab.get_window_extent(fig.canvas.get_renderer())
            ax.annotate(".", xy=(0, 0.5), xycoords="axes fraction", textcoords="offset pixels", alpha=0,
                        xytext=(bb.x0 - ax.get_window_extent().x0 - px, 0), annotation_clip=False)
        # mathtext ink also passes the reported extent of a y label's ends and of the widest y tick label (fresh
        # reader, 2026-12-07: the PDG subscript and "new combinations" cut): invisible marks px beyond them
        R_ = fig.canvas.get_renderer()
        ab = ax.get_window_extent()
        if ax.yaxis.label.get_text():
            lb = ax.yaxis.label.get_window_extent(R_)
            for yy in (lb.y0 - px, lb.y1 + px):
                ax.annotate(".", xy=(0, 0), xycoords="axes fraction", textcoords="offset pixels", alpha=0,
                            xytext=(lb.x0 - ab.x0, yy - ab.y0), annotation_clip=False)
        tl = [t.label1.get_window_extent(R_).x0 for t in ax.yaxis.get_major_ticks()
              if t.label1.get_visible() and t.label1.get_text()]
        if tl:
            ax.annotate(".", xy=(0, 0.5), xycoords="axes fraction", textcoords="offset pixels", alpha=0,
                        xytext=(min(tl) - ab.x0 - px, 0), annotation_clip=False)
        # an x tick label near the right end (10^0 at 0.15 decade from it, delta_uugg 2026-12-07) overhung the
        # canvas by a pixel the layout did not pay for: the same invisible mark past its right end
        lo, hi = sorted(ax.get_xlim())
        r = [t.label1.get_window_extent(fig.canvas.get_renderer()).x1 for t in ax.xaxis.get_major_ticks()
             if t.label1.get_visible() and t.label1.get_text() and lo <= t.get_loc() <= hi]
        if r and max(r) > ax.get_window_extent().x1:
            ax.annotate(".", xy=(1, 0), xycoords="axes fraction", textcoords="offset pixels", alpha=0,
                        xytext=(max(r) - ax.get_window_extent().x1 + px, 0), annotation_clip=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--out", help="output base, overrides the spec's out")
    a = ap.parse_args()
    draw(json.load(open(a.spec)), a.out)
