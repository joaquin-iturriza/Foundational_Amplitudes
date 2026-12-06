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
  process, process_loc   the process label and its corner;  legend   the legend's corner (default "upper left")
kind "metric": records {arm, x, y, yerr? (a value, or [below, above])}; each arm's records sorted by x. Keys xlabel, ylabel, xscale, yscale
  ("log"|"linear"|"symlog"; symlog for a curve crossing zero, e.g. a signed NLL; ylinthresh its linear band), cbar {label, colors, ticklabels} (a
  scanned parameter, one colour per value, as a colour bar; the arms use those colours), xlim, ylim ([lo, hi], null keeps a side), xticks (+ xticklabels), yticks (+ yticklabels), sci_y (scientific y ticks), hline {y, label},
  room (true: grow the y range until the legend clears the points, for a long legend), ncol (legend columns), height
  (the figure's height in inches, for a long legend), xspan {lo, hi, label} (a shaded x range in the legend).
kind "delta": the error Delta = ln(|M|^2_pred/|M|^2_true) of named runs, two panels: its histogram (log counts) and
  P(|Delta| > eps) against eps, each run's median |Delta| marked at P = 1/2. Records {arm, edges, counts, eps, exceed,
  med_abs}; key eps_xlim ([lo, hi]) on the right panel; eps_linear: P on a linear axis (0..1.05); legend_panel "left": the legend over the histogram (with room), the process label on the right panel.
kind "strip": one value per run of each arm (its seeds), the arms side by side along x in legend order, each arm's
  median a horizontal tick; records {arm, y, id?}; keys ylabel, yscale, ylim, median_label (default "median over
  seeds"), pair_label (join the records of one id across neighbouring arms by grey lines, named so in the legend);
  the arms are named in the legend (no x ticks).
kind "panels": one row of panels sharing y, records {panel, arm, x, y}; keys panels [{label, xticks (+ xticklabels), ylabel, xlabel}], panel_loc,
  xlabel, ylabel, xscale, yscale; the legend in the first panel; sharey false gives each panel its own y range (and
  y label), legend_each true a legend in every panel naming its own arms.
kind "truepred": true against predicted histograms with the ratio panel (plot_style.true_pred_hist). Records {arm,
  edges, pred, truth}; keys xlabel, log_ratio, ylabel and ratio_label (for weighted histograms).
kind "delta" takes "delta", the LaTeX of Delta for another target than |M|^2."""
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
    fig, ax = ps.figure(**({"figsize": (ps.figsize(1, 1, "full")[0], spec["height"])} if spec.get("height") else {}))
    if spec.get("xspan"):   # a shaded x range named in the legend (e.g. the range the training events cover)
        s = spec["xspan"]
        ax.axvspan(s["lo"], s["hi"], color=ps.C.grey, alpha=0.2, lw=0, zorder=0, label=s.get("label"))._ps_background = True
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
    return fig, ax, ax


def delta(ps, spec, recs):
    fig, (a, b) = ps.figure(ncols=2)
    by = {d["arm"]: d for d in recs}
    for arm, s in spec["arms"].items():
        if arm not in by:
            continue
        d, c, ls = by[arm], _style(ps, s)["color"], s.get("line", "-") or "-"   # arms sharing a colour differ by line
        a.stairs(d["counts"], d["edges"], color=c, linestyle=ls)
        e, p = np.asarray(d["eps"], float), np.asarray(d["exceed"], float)
        b.plot(e[p > 0], p[p > 0], color=c, linestyle=ls, label=s.get("label"))   # P = 0 has no place on a log axis
        b.plot([d["med_abs"]], [0.5], "o", color=c, **({"mfc": "none"} if s.get("open") else {}))   # the arm's own dot
    pmin = min((min((v for v in d["exceed"] if v > 0), default=1.0) for d in recs), default=1.0)
    a.set_yscale("log")
    a.set_xlabel("$" + spec.get("delta", DELTA) + "$")   # "delta": the symbol of another target (e.g. V)
    a.set_ylabel("events per bin")
    b.set_xscale("log")
    if spec.get("eps_xlim"):
        b.set_xlim(*spec["eps_xlim"])
    if spec.get("eps_linear"):   # linear P around the median: arms whose medians differ by < 2x separate there
        b.set_ylim(0, 1.05)
    else:
        b.set_yscale("log")
        b.set_ylim(pmin / 3, 2.0)   # the y range ends at the smallest drawn P, not at autoscale's empty decades
    b.set_xlabel(r"$\epsilon$")
    b.set_ylabel(r"$P(|\Delta|>\epsilon)$")
    b.plot([], [], "o", color=ps.C.grey, label=r"$\mathrm{med}\,|\Delta|$ at $P=1/2$")
    spec.setdefault("legend", "lower left")
    if spec.get("legend_panel") == "left":   # the legend over the histogram (whose log counts can take the room)
        for h, l in zip(*b.get_legend_handles_labels()):   # the arms' lines, then the median-dot key, in order
            a.plot([], [], color=h.get_color(), linestyle=h.get_linestyle(), marker=h.get_marker(), label=l)
        return fig, a, b   # the process label then goes to the right panel, empty at large epsilon
    return fig, b, a   # one legend: both panels draw the same runs in the same colours


def strip(ps, spec, recs):
    fig, ax = ps.figure()
    arms = [k for k in spec["arms"] if any(d["arm"] == k for d in recs)]
    if spec.get("pair_label"):   # records sharing an "id" joined across neighbouring arms (one probe read by each arm)
        for a, b in zip(arms, arms[1:]):
            ya = {d["id"]: d["y"] for d in recs if d["arm"] == a}
            for d in recs:
                if d["arm"] == b and d["id"] in ya:
                    ax.plot([arms.index(a), arms.index(b)], [ya[d["id"]], d["y"]], color=ps.C.grey, alpha=0.4,
                            zorder=0)
        ax.plot([], [], color=ps.C.grey, alpha=0.4, label=spec["pair_label"])
    for i, arm in enumerate(arms):
        y = np.array([d["y"] for d in recs if d["arm"] == arm], float)
        kw = _style(ps, spec["arms"][arm])
        kw["linestyle"] = "None"
        ax.plot(np.full(y.size, i), y, **kw)   # the arm's name in the legend: long names overrun tick labels
        ax.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color=kw["color"], lw=2)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(arms) - 0.4)
    _axes(ax, spec, "y")
    ax.plot([], [], "-", lw=2, color=ps.C.grey, label=spec.get("median_label", "median over seeds"))
    return fig, ax, ax


def truepred(ps, spec, recs):
    fig, ax = ps.figure()
    by = {d["arm"]: d for d in recs}
    models = [{"label": s.get("label"), "edges": by[k]["edges"], "pred": by[k]["pred"], "truth": by[k]["truth"],
               "style": {"color": _style(ps, s)["color"], "linestyle": s.get("line", "-") or "-"}} for k, s in spec["arms"].items() if k in by]
    ps.true_pred_hist(ax, models, log_ratio=bool(spec.get("log_ratio")), xlabel=spec.get("xlabel"),
                      **({"ratio_label": spec["ratio_label"]} if spec.get("ratio_label") else {}))
    if spec.get("ylabel"):   # weighted histograms (e.g. sum |V| per bin) are not event counts
        ax.set_ylabel(spec["ylabel"])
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
    nr = -(-len(P) // nc)              # last row's unused boxes are removed
    share = spec.get("sharey", True)   # false: each panel's y range fits its own data, its y label from its panel entry
    lp = spec.get("legend_panel", 0)   # the panel holding the legend (default the first)
    each = bool(spec.get("legend_each"))   # true: every panel's legend names its own arms (panels of different arms)
    fig, axs = ps.figure(ncols=nc, nrows=nr, sharey=share)
    axs = np.atleast_1d(axs).ravel()
    spare = axs[len(P)] if len(axs) > len(P) and share and not each else None   # the spare box holds the legend alone
    for ax in axs[len(P) + 1:]:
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
                elif any("yerr" in d for d in r):   # as in metric: [below, above] per point, or one symmetric value
                    e = np.array([v if isinstance(v, (list, tuple)) else [v, v] for v in (d.get("yerr", 0) for d in r)], float).T
                    ax.errorbar([d["x"] for d in r], [d["y"] for d in r], yerr=e, capsize=2, **kw)
                else:
                    ax.plot([d["x"] for d in r], [d["y"] for d in r], **kw)
            elif i == lp and a.get("key") and spare is None:
                ax.plot([], [], **_style(ps, a))
        _axes(ax, dict(spec, ylabel=spec.get("ylabel") if i == 0 else None, **{k: pn[k] for k in ("xlabel",) if k in pn}),
              "x", recs)
        if not share:
            # a panel may set its own yscale, ylinthresh and ylim (e.g. a loss on symlog beside a MSE on log)
            _axes(ax, dict(spec, ylabel=pn.get("ylabel", spec.get("ylabel") if i % nc == 0 else None),
                           **{k: pn[k] for k in ("yscale", "ylinthresh", "ylim") if k in pn}), "y",
                  [d for d in recs if d.get("panel") == i])
            if each and i > 0:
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
        ps.process_label(ax, pn["label"], loc=spec.get("panel_loc", "upper right"))
    if share:
        _axes(axs[0], spec, "y", recs)
    for i, ax in enumerate(axs[1:], 1):
        if i % nc == 0 and share:
            ax.set_ylabel(spec.get("ylabel"))   # the first panel of each row carries the y axis's label
        ps.make_room(ax)
    if spare is not None:
        for arm, a in spec["arms"].items():
            if a.get("label") and (a.get("key") or any(d["arm"] == arm for d in recs)):
                spare.plot([], [], **_style(ps, a))
        # its frame, ticks and grid hidden but the axes kept on (save refuses a legend in an axes turned off)
        spare.tick_params(which="both", left=False, labelleft=False, bottom=False, labelbottom=False)
        for sp in spare.spines.values():
            sp.set_visible(False)
        spare.grid(False)
        return fig, spare, axs[0]
    return fig, axs[lp], axs[0]   # the process in the first panel; the legend in panel lp


KINDS = {"metric": metric, "panels": panels, "delta": delta, "truepred": truepred, "strip": strip}


def draw(spec, out=None):
    import plot_style as ps
    ps.use()
    recs = spec["records"]
    if isinstance(recs, str):
        recs = json.load(open(_path(recs)))
    missing = {d["arm"] for d in recs} - set(spec["arms"])
    assert not missing, f"records of arms the spec does not style: {sorted(missing)}"   # nothing dropped silently
    fig, leg_ax, proc_ax = KINDS[spec["kind"]](ps, spec, recs)
    ps.legend(leg_ax, spec.get("legend", "upper left"), **({"ncol": spec["ncol"]} if spec.get("ncol") else {}))
    if spec.get("process") and proc_ax is not None:
        ps.process_label(proc_ax, spec["process"], loc=spec.get("process_loc", "upper right"))
    # a strip's legend names every arm; any other kind asks with "room": grow the y range until it clears the points
    if spec["kind"] == "strip" or spec.get("room"):
        ps.make_room(leg_ax)
    return ps.save(fig, _path(out or spec["out"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--out", help="output base, overrides the spec's out")
    a = ap.parse_args()
    draw(json.load(open(a.spec)), a.out)
