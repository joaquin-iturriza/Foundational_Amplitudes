"""tools/plot.py draws each kind from a spec; plot_script_guard (through plot_guard.sh, registered on Write) refuses
the four single-use figure scripts of 2026-12-03 written as new files and passes a reader that only writes JSON."""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
GUARD = os.path.join(ROOT, ".claude", "hooks", "plot_guard.sh")
# the figure scripts as written on 2026-12-03 (trunk 4c6ac4e92), before the port to tools/plot.py
TODAY = ["zng4_lr_read.py", "zng4_wave1_dist.py", "zng_collab_metrics.py", "zng4_arch_fig.py"]


def _write(path, content):
    inp = {"tool_name": "Write", "tool_input": {"file_path": path, "content": content}}
    r = subprocess.run(["bash", GUARD], input=json.dumps(inp), capture_output=True, text=True,
                       env=dict(os.environ, CLAUDE_PROJECT_DIR=ROOT))
    return r.returncode, r.stderr


def _show(rev, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout


def test_guard_replay():
    for name in TODAY:
        src = _show("4c6ac4e92", "analysis/preproc_settle/" + name)
        for p in ("analysis/preproc_settle/zz_new_" + name, os.path.join(ROOT, "worktrees/x/tools/zz_new_" + name)):
            rc, err = _write(p, src)
            assert rc == 2 and "plot_script_guard" in err, (p, rc, err)
        rc, _ = _write("analysis/preproc_settle/zz_new_" + name, src + "\n# plot.py cannot: a 3D surface with a colour bar\n")
        assert rc == 0, name
    reader = _show("270d0d74e", "analysis/preproc_settle/zng4_lr_read.py")   # the port: writes a spec JSON only
    assert _write("analysis/preproc_settle/zz_new_reader.py", reader)[0] == 0
    old = _show("4c6ac4e92", "analysis/preproc_settle/zng4_lr_read.py")
    assert _write(os.path.join(ROOT, "analysis/preproc_settle/zng4_lr_read.py"), old)[0] == 0   # an existing file
    assert _write("models/zz_new.py", old)[0] == 0                                              # not analysis/ or tools/
    assert _write("analysis/preproc_settle/zz_new.py", old + "\n# plot.py cannot: x\n")[0] == 2  # a reason, not a word
    # the house API's other savers (repo-reviewer FIX 1)
    assert _write("tools/zz_new.py", "fig, ax = plt.subplots()\nps.save_panels([fig], base)\n")[0] == 2


def test_guard_edit(tmp_path):
    """repo-reviewer FIX 2: a stub filled by Edit, and one more figure function in an existing script."""
    d = tmp_path / "analysis" / "x"
    d.mkdir(parents=True)
    f = d / "reader.py"
    f.write_text("import json\n\ndef collect():\n    pass\n")
    env_root = str(tmp_path)
    run = lambda inp: subprocess.run(["bash", GUARD], input=json.dumps(inp), capture_output=True, text=True,
                                     env=dict(os.environ, CLAUDE_PROJECT_DIR=env_root)).returncode
    body = "def plot():\n    fig, ax = ps.figure()\n    ps.save(fig, FIG)\n"
    assert run({"tool_name": "Edit", "tool_input": {"file_path": str(f), "old_string": "    pass\n",
                                                   "new_string": "    pass\n\n" + body}}) == 2
    assert run({"tool_name": "MultiEdit", "tool_input": {"file_path": str(f), "edits": [
        {"old_string": "    pass\n", "new_string": "    pass\n\n" + body}]}}) == 2
    f.write_text("import json\n\n" + body)   # an existing figure script: changing its call passes, adding one does not
    assert run({"tool_name": "Edit", "tool_input": {"file_path": str(f), "old_string": "ps.save(fig, FIG)",
                                                   "new_string": "ps.save(fig, FIG + '_v2')"}}) == 0
    assert run({"tool_name": "Edit", "tool_input": {"file_path": str(f), "old_string": "ps.save(fig, FIG)\n",
                                                   "new_string": "ps.save(fig, FIG)\n\n" + body.replace("plot", "plot2")}}) == 2
    f.write_text("# plot.py cannot: a 3D surface with a colour bar\n" + f.read_text())
    assert run({"tool_name": "Edit", "tool_input": {"file_path": str(f), "old_string": "ps.save(fig, FIG)\n",
                                                   "new_string": "ps.save(fig, FIG)\n\n" + body.replace("plot", "plot2")}}) == 0
    assert run({"tool_name": "Edit", "tool_input": {"file_path": os.path.join(ROOT, "models/zz.py"),
                                                   "old_string": "a", "new_string": body}}) == 0


def test_kinds(tmp_path):
    from tools.plot import draw
    edges = np.linspace(-1, 1, 21).tolist()
    specs = {
        "metric": {"kind": "metric", "arms": {"a": {"label": "LLoCa"}, "b": {"label": "L-GATr slim", "color": "vermillion",
                                                                          "marker": "s", "line": "", "open": True}},
                   "records": [{"arm": "a", "x": 2, "y": 0.1}, {"arm": "a", "x": 1, "y": 0.3, "yerr": 0.05},
                               {"arm": "b", "x": 1.5, "y": 0.2}],
                   "xlabel": r"$\eta$", "ylabel": r"$\mathrm{med}\,|\Delta|$", "yscale": "log"},
        "delta": {"kind": "delta", "arms": {"a": {"label": "LLoCa"}},
                  "records": [{"arm": "a", "edges": edges, "counts": list(range(20))}]},
        "delta_abs": {"kind": "delta", "abs": True, "arms": {"a": {"label": "LLoCa"}},
                      "records": [{"arm": "a", "edges": np.logspace(-4, 0, 21).tolist(), "counts": [0, 3] * 10}]},
        "truepred_data": {"kind": "truepred", "ratio": "bulk", "ylabel": "$S$", "arms": {"a": {"label": "LLoCa"}}, "xlabel": r"$x$",
                          "records": [{"arm": "a", "edges": edges, "pred": [1001] * 19 + [1500], "truth": [1000] * 20}]},
        "truepred": {"kind": "truepred", "arms": {"a": {"label": "LLoCa"}}, "xlabel": r"$\ln|\mathcal{M}|^2$",
                     "records": [{"arm": "a", "edges": edges, "pred": [5] * 20, "truth": [6] * 20}]},
        # a density arm (many events as a shaded 2D histogram) under a line
        "panels": {"kind": "panels", "arms": {"ev": {"label": "events", "color": "grey", "density": True},
                                              "l": {"label": "fit", "marker": None}},
                   "records": [{"panel": 0, "arm": "ev", "x": float(a), "y": float(b)}
                               for a, b in np.random.default_rng(0).normal(size=(500, 2))]
                   + [{"panel": 0, "arm": "l", "x": -2.0, "y": -2.0}, {"panel": 0, "arm": "l", "x": 2.0, "y": 2.0}],
                   "panels": [{"label": "x"}], "xlabel": r"$x$", "ylabel": r"$y$"},
    }
    for k, s in specs.items():
        base = draw(s, str(tmp_path / k))
        assert os.path.getsize(base + ".png") > 0 and os.path.exists(base + ".pdf"), k
    bad = dict(specs["metric"], records=specs["metric"]["records"] + [{"arm": "c", "x": 1, "y": 1}])
    try:
        draw(bad, str(tmp_path / "bad"))
        raise AssertionError("records of an unstyled arm were drawn")
    except AssertionError as e:
        assert "does not style" in str(e)


def test_ratio_limits_hold_every_bin():
    """Replays kin0_qqtt (2026-12-07): one bin's ratio at 1.22, the rest within 4e-4 of 1. The 80th-percentile width
    left that bin out of the frame; every bin's ratio, for every arm, must be inside the limits, which are the data's
    own (2026-12-08: no rounding up)."""
    import plot_style as ps
    truth = [10.0] * 12
    arms = [{"pred": [12.2] + [10.0 * (1 + 4e-4 * (-1) ** i) for i in range(11)], "truth": truth},
            {"pred": [10.4] + [10.0 * (1 - 3e-4)] * 11, "truth": truth}]
    lo, hi = ps.ratio_range([np.array(m["pred"]) / np.array(m["truth"]) for m in arms])
    assert all(lo <= p / t <= hi for m in arms for p, t in zip(m["pred"], m["truth"]))
    assert abs(hi - 1.22) < 1e-9 and abs(lo - (1 - 4e-4)) < 1e-9


def test_metric_fit_top_lines_and_legend_cell(tmp_path):
    """KIT extrapolation figures (fresh reader 2026-12-07): y tops 10^2-10^12 above the data for legend room alone.
    fit_top now reads plotted points, not only step lines: an inline legend clears every point under it; with
    legend_cell the legend sits in its own box and the y range spans the data alone (pad 0.06 a side)."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save

    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    x = np.logspace(-7, 0, 30)
    recs = [{"arm": f"a{i}", "x": float(u), "y": float(v)} for i in range(5)
            for u, v in zip(x, 10 ** (-4 + 0.6 * i - 0.3 * np.log10(x)))]
    arms = {f"a{i}": {"label": f"arm number {i}"} for i in range(5)}
    base = {"kind": "metric", "arms": arms, "records": recs, "xscale": "log", "yscale": "log", "xlabel": "$x$",
            "ylabel": "$y$", "process": "$p$", "process_loc": "lower left", "fit_top": True, "fit_pad": 0.06}
    try:
        tp.draw(dict(base), str(tmp_path / "inline"))
        tp.draw(dict(base, legend_cell=True), str(tmp_path / "cell"))
    finally:
        ps.save = orig
    ax = seen["inline"].axes[0]
    R = seen["inline"].canvas.get_renderer()
    bb = ax.get_legend().get_window_extent(R)
    pts = ax.transData.transform([(d["x"], d["y"]) for d in recs])
    assert not any(bb.contains(px, py) for px, py in pts)   # the legend clears every point
    fig = seen["cell"]
    ax, box = fig.axes[0], fig.axes[1]
    assert ax.get_legend() is None and box.get_legend() is not None and len(box.get_legend().get_texts()) == 5
    y = [d["y"] for d in recs]
    lo, hi = ax.get_ylim()
    span = np.log10(hi / lo) / np.log10(max(y) / min(y))
    assert span < 1.6, span   # the data fills the box: only the pads and the process label's room above it


def test_metric_h_mult_taller_box(tmp_path):
    """KIT step 31 (2026-12-15): a 7-arm legend moved inside the axes needed a taller box, and the metric kind took
    only "height", which ps.layout reset to the standard box; "h_mult" now makes the plot box that many times taller."""
    import tools.plot as tp
    import plot_style as ps
    seen, orig = {}, ps.save
    ps.save = lambda fig, base, *a, **k: (seen.__setitem__(os.path.basename(base), fig), orig(fig, base, *a, **k))[1]
    recs = [{"arm": "a", "x": float(u), "y": float(u)} for u in (1, 2, 3)]
    base = {"kind": "metric", "arms": {"a": {"label": "arm"}}, "records": recs, "xlabel": "$x$", "ylabel": "$y$"}
    try:
        tp.draw(dict(base), str(tmp_path / "one"))
        tp.draw(dict(base, h_mult=1.5), str(tmp_path / "tall"))
    finally:
        ps.save = orig
    h = {k: f.axes[0].get_window_extent().height / f.dpi for k, f in seen.items()}
    assert abs(h["tall"] / h["one"] - 1.5) < 0.02, h


def test_box_and_diag_legend_clear(tmp_path):
    """interp_box / interp_scatter (catalog_case 2026-12-07): the box legend sits in a band above the first group,
    clear of every box and whisker segment; the y = x panels share one x = y range holding every point."""
    import tools.plot as tp
    import plot_style as ps   # draw imports it inside: capture each figure from its save
    rng = np.random.default_rng(1)
    seen = {}
    orig = ps.save

    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": a, "group": g, "y": float(v)} for a in ("q", "p") for g in range(3)
                for v in 10 ** rng.normal(g * 0.3, 0.4, 30)]
        tp.draw({"kind": "box", "arms": {"q": {"label": "quantum numbers"}, "p": {"label": "PDG ids", "color": "orange",
                 "open": True}}, "records": recs, "groups": ["a", "b", "c"], "xscale": "log", "xlabel": "$m$",
                 "legend": "upper right"}, str(tmp_path / "box"))
        pts = [{"panel": i, "x": float(x), "y": float(x * 10 ** rng.normal(0, 0.2))} for i in range(3)
               for x in 10 ** rng.normal(0, 0.5, 40)]
        tp.draw({"kind": "diag", "arms": {}, "records": pts, "panels": [{"label": n} for n in "abc"],
                 "point": {"label": "one process"}, "diag_label": "$y=x$", "xscale": "log", "yscale": "log",
                 "xlabel": "$x$", "ylabel": "$y$", "legend": "lower right"}, str(tmp_path / "diag"))
    finally:
        ps.save = orig
    ax = seen["box"].axes[0]
    R = seen["box"].canvas.get_renderer()
    bb = ax.get_legend().get_window_extent(R)
    assert not any(l.get_window_extent(R).overlaps(bb) for l in ax.get_lines())
    axs = seen["diag"].axes
    assert len({tuple(np.round(a.get_xlim(), 9)) for a in axs}) == 1   # one x range; y opens per panel
    for i, a in enumerate(axs):
        (xl, xh), (yl, yh) = a.get_xlim(), a.get_ylim()
        assert all(xl < d["x"] < xh and yl < d["y"] < yh for d in pts if d["panel"] == i)
        R = seen["diag"].canvas.get_renderer()
        assert not any(ps._collides(a, m, R) for m in (a.get_legend(), getattr(a, "_ps_label", None)) if m is not None)


def test_diag_long_label_opens_only_what_it_needs(tmp_path):
    """dtd_level_shape (cold read 2026-12-14): a long lower-right label and an upper-left legend over points at small
    x opened every axis of both panels to 10^2.7 with data ending near 10; the y range now opens only in the panel
    whose box covers points, only on that box's side, and no further than the box's extent needs"""
    import tools.plot as tp
    import plot_style as ps
    rng = np.random.default_rng(3)
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen["f"] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        x = 10 ** rng.uniform(-4, 1, 120)
        pts = [{"panel": i, "x": float(v), "y": float(v * 10 ** rng.normal(0, 0.3))} for i in range(2) for v in x]
        pts += [{"panel": 0, "x": 1e-4, "y": 0.04}, {"panel": 0, "x": 4e-3, "y": 0.7}]   # under the legend
        tp.draw({"kind": "diag", "records": pts, "point": {"label": "one process"}, "diag_label": "$y=x$",
                 "panels": [{"label": "trained on a long catalogue name", "loc": "lower right"},
                            {"label": "trained on another long name", "loc": "lower right"}],
                 "xscale": "log", "yscale": "log", "xlabel": "$x$", "ylabel": "$y$", "legend": "upper left"},
                str(tmp_path / "diag_long"))
    finally:
        ps.save = orig
    f = seen["f"]
    R = f.canvas.get_renderer()
    hi = max(max(d["x"], d["y"]) for d in pts)
    for i, a in enumerate(f.axes[:2]):
        assert not any(ps._collides(a, m, R) for m in (a.get_legend(), getattr(a, "_ps_label", None)) if m is not None)
        (xl, xh), (yl, yh) = a.get_xlim(), a.get_ylim()
        assert xh < hi * 2   # x never opened
        assert all(yl < d["y"] < yh for d in pts if d["panel"] == i)
    # the legend panel opens its top, but only by a legend's height (under 3 decades over the data's 6)
    assert np.log10(f.axes[0].get_ylim()[1] / hi) < 3
    # the legend-free panel stays within a decade of its data
    assert f.axes[1].get_ylim()[1] < hi * 10


def test_diag_spare_same_y_and_box_marks(tmp_path):
    """fails_offset_pairs / fails_parts (cold read 2026-12-14): five y = x panels put the legend in the free sixth cell
    and share one y range (legend_spare, same_y); a box group of two values shows each value (mark_n)"""
    import tools.plot as tp
    import plot_style as ps
    rng = np.random.default_rng(5)
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        pts = [{"panel": i, "x": float(v), "y": float(v * 10 ** rng.normal(0, 0.3 + i))} for i in range(5)
               for v in 10 ** rng.normal(0, 0.5, 30)]
        tp.draw({"kind": "diag", "records": pts, "point": {"label": None}, "diag_label": "$y=x$",
                 "panels": [{"label": n} for n in "abcde"], "legend_spare": True, "same_y": True,
                 "xscale": "log", "yscale": "log", "xlabel": "$x$", "ylabel": "$y$", "legend": "upper left"},
                str(tmp_path / "diag5"))
        recs = [{"arm": "q", "group": 0, "y": float(v)} for v in rng.normal(0, 1, 30)] + \
               [{"arm": "q", "group": 1, "y": 9.73}, {"arm": "q", "group": 1, "y": 10.19}]
        tp.draw({"kind": "box", "arms": {"q": {"label": "q"}}, "records": recs, "groups": ["a", "b"], "xlabel": "$m$",
                 "legend": "upper right", "mark_n": 2}, str(tmp_path / "box2"))
    finally:
        ps.save = orig
    f = seen["diag5"]
    assert len(f.axes) == 6 and f.axes[5].get_legend() is not None and f.axes[5].get_lines()[0].get_xdata().size == 0
    assert len({tuple(np.round(a.get_ylim(), 9)) for a in f.axes[:5]}) == 1
    marks = [l for l in seen["box2"].axes[0].get_lines() if l.get_marker() == "o"]
    assert sorted(x for l in marks for x in l.get_xdata()) == [9.73, 10.19]


def test_stack_legend_and_label_clear(tmp_path):
    """mimic_share (extrap_explain 2026-12-08): long group names narrow the plot box at layout, so the legend and the
    network label, measured before it, overlapped; every bar must also clear both"""
    import tools.plot as tp
    import plot_style as ps
    seen, orig = {}, ps.save
    ps.save = lambda fig, base, *a, **k: (seen.setdefault("f", fig), orig(fig, base, *a, **k))[1]
    try:
        recs = [{"arm": a, "group": g, "y": y} for g in range(4) for a, y in (("t", 0.5), ("u", 0.4), ("p", 0.1))]
        tp.draw({"kind": "stack", "records": recs, "groups": ["Daniel's new processes", "b", "c", "all"],
                 "arms": {"t": {"label": "closer to own truth", "color": "blue"}, "u": {"label": "undecided",
                          "color": "grey"}, "p": {"label": "closer to pretraining", "color": "vermillion"}},
                 "xlim": [0, 1], "xlabel": "$N/N_{\\rm g}$", "process": "quantum numbers", "process_loc": "upper right",
                 "ncol": 1}, str(tmp_path / "stack"))
    finally:
        ps.save = orig
    fig = seen["f"]
    ax = fig.axes[0]
    R = fig.canvas.get_renderer()
    leg, lab = ax.get_legend().get_window_extent(R), ax._ps_label.get_window_extent(R)
    assert not leg.overlaps(lab)
    assert not any(p.get_window_extent(R).overlaps(b) for b in (leg, lab) for p in ax.patches)


if __name__ == "__main__":
    import tempfile
    import pathlib
    test_guard_replay()
    test_guard_edit(pathlib.Path(tempfile.mkdtemp()))
    test_kinds(pathlib.Path(tempfile.mkdtemp()))
    test_box_and_diag_legend_clear(pathlib.Path(tempfile.mkdtemp()))
    test_metric_fit_top_lines_and_legend_cell(pathlib.Path(tempfile.mkdtemp()))
    print("ok")


def test_truepred_xscale_log():
    """Replays uuddg_nll5s42_kin_x_g (2026-12-08): the spec set "xscale": "log" and truepred ignored it, drawing a
    linear E_g/sqrt(s_hat) axis; the main and the ratio panel must both be log now."""
    import plot_style as ps
    from tools.plot import truepred
    e = np.geomspace(0.02, 0.5, 11).tolist()
    spec = {"kind": "truepred", "xscale": "log", "ratio": "data", "ylabel": "$S$", "xlabel": "$x$",
            "arms": {"a": {"label": "LLoCa"}}}
    fig, ax, _ = truepred(ps, spec, [{"arm": "a", "edges": e, "pred": [1.0] * 10, "truth": [1.1] * 10}])
    assert ax.get_xscale() == "log"
    assert all(a.get_xscale() == "log" for a in ax.child_axes)
    fig.canvas.draw()   # the main panel carries no x tick labels; the ratio panel only 1, 2, 5 x 10^e (no crowded minors)
    assert not [t for t in ax.get_xticklabels(which="both") if t.get_visible() and t.get_text()]
    labs = [t.get_text() for t in ax.child_axes[0].get_xticklabels(which="both") if t.get_visible() and t.get_text()]
    assert labs and all(l.lstrip("0.").rstrip("0")[:1] in "125" for l in labs), labs


def test_truepred_xscale_asinh_ticks_apart():
    """Replays m10_tp_v4_bg_bz_nlo (2026-12-18): on an asinh axis (linear width 0.03, range -25 to 8) the default
    locator put -10^-1, 0 and 10^-1 on one spot; every labelled tick must now sit a tenth of the axis from the next."""
    import plot_style as ps
    from tools.plot import truepred
    c = 0.03
    e = (c * np.sinh(np.linspace(np.arcsinh(-25 / c), np.arcsinh(8 / c), 11))).tolist()
    spec = {"kind": "truepred", "xscale": "asinh", "xscale_kw": {"linear_width": c}, "ratio": "data", "ylabel": "$S$",
            "xlabel": "$x$", "arms": {"a": {"label": "LLoCa"}}}
    fig, ax, _ = truepred(ps, spec, [{"arm": "a", "edges": e, "pred": [1.0] * 10, "truth": [1.1] * 10}])
    fig.canvas.draw()
    r = ax.child_axes[0]
    ts = [t for t in r.xaxis.get_major_ticks() if t.label1.get_visible() and t.label1.get_text()]
    T = sorted(np.arcsinh(t.get_loc() / c) for t in ts)
    lo, hi = (np.arcsinh(x / c) for x in r.get_xlim())
    assert len(T) >= 3 and min(np.diff(T)) >= (hi - lo) / 10 - 1e-9, T


def test_legend_none_draws_no_legend(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plot
    import plot_style as ps
    recs = [{"arm": "a", "x": x, "y": y} for x, y in [(1, 1e-3), (2, 1e-2), (3, 1e-1)]]
    spec = {"kind": "metric", "records": recs, "arms": {"a": {"label": "arm a", "color": "blue", "marker": "o"}},
            "xscale": "log", "yscale": "log", "xlabel": "$x$", "ylabel": "$y$", "process": "$e^+e^-\\to t\\bar t$",
            "legend": "none", "fit_top": True, "fit_pad": 0.06}
    fig = []
    orig = ps.save
    ps.save = lambda f, base: fig.append(f) or orig(f, base)
    try:
        plot.draw(spec, str(tmp_path / "f"))
    finally:
        ps.save = orig
    ax = fig[0].axes[0]
    assert ax.get_legend() is None and ax.get_ylim()[1] < 1e2


def test_legend_cell_delta_and_errorbars(tmp_path):
    """legend_cell on a delta histogram (step-34 nine-arm panel) and on metric arms with error bars (an
    ErrorbarContainer handle crashed the proxy): the legend box names every arm."""
    import tools.plot as tp
    arms = {f"a{i}": {"label": f"arm {i}", "color": c} for i, c in enumerate(("orange", "#8C510A", "#332288"))}
    e = np.logspace(-3, 1, 9).tolist()
    d = {"kind": "delta", "abs": True, "process": "$x$", "process_loc": "upper left", "legend": "upper left",
         "legend_cell": True, "arms": arms,
         "records": [{"arm": a, "edges": e, "counts": [1, 2, 5, 9, 12, 7, 3, 1]} for a in arms]}
    tp.draw(d, str(tmp_path / "delta"))
    m = {"kind": "metric", "legend": "upper left", "legend_cell": True, "arms": {a: dict(s, marker="o") for a, s in arms.items()},
         "xlabel": "$x$", "ylabel": "$y$", "yscale": "log",
         "records": [{"arm": a, "x": x, "y": 1.0 / x, "yerr": [0.01, 0.02]} for a in arms for x in (1, 2, 3)]}
    tp.draw(m, str(tmp_path / "metric"))
    for n in ("delta", "metric"):
        lines = (tmp_path / f"{n}.legend.txt").read_text().splitlines()
        assert all(f"arm {i}" in lines for i in range(3)), lines


def test_rows_named_and_clear(tmp_path):
    """kind rows (fg_preproc named per-process figure, 2026-12-14): one named row per process in panels stacked by
    class, both arms on each row, every row inside its panel, and the legend and panel labels clear of every point."""
    import tools.plot as tp
    import plot_style as ps
    seen, orig = {}, ps.save
    ps.save = lambda fig, base, *a, **k: seen.setdefault("f", fig) and orig(fig, base, *a, **k)
    try:
        recs = [{"panel": p, "row": f"$p{p}r{r}$", "arm": arm, "x": float(10 ** (r * 0.3 + (arm == "R")))}
                for p, n in ((0, 5), (1, 2)) for r in range(n) for arm in ("g", "R")]
        tp.draw({"kind": "rows", "records": recs, "panels": [{"label": "class a"}, {"label": "class b"}],
                 "arms": {"g": {"label": "first target"}, "R": {"label": "second target", "color": "orange", "open": True}},
                 "xlabel": "$m$", "xscale": "log", "legend": "upper left", "legend_panel": 1}, str(tmp_path / "rows"))
    finally:
        ps.save = orig
    fig = seen["f"]
    R = fig.canvas.get_renderer()
    for i, (ax, n) in enumerate(zip(fig.axes, (5, 2))):
        assert [t.get_text() for t in ax.get_yticklabels()] == [f"$p{i}r{r}$" for r in range(n)]
        lo, hi = ax.get_ylim()
        assert hi < -0.5 and lo == n - 0.5   # the band above the first row, no row cut
        for m in (ax.get_legend(), ax._ps_label):
            if m is not None:
                assert not ps._collides(ax, m, R)


def test_box_one_value_is_marker_only(tmp_path):
    """fgft_target_best_m (fg_preproc 2026-12-15): one value per group drew a zero-width box (a bare vertical line
    splitting the filled marker) and a rectangle legend key; a group of one value is now its arm's marker alone, and
    an arm with no box keys the legend with that marker."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": "a", "group": g, "y": 0.1 * (g + 1)} for g in range(2)] + \
               [{"arm": "b", "group": g, "y": 0.13 * (g + 1)} for g in range(2)]
        tp.draw({"kind": "box", "arms": {"a": {"label": "arm a", "marker": "o"},
                                          "b": {"label": "arm b", "color": "orange", "marker": "s", "open": True}},
                 "records": recs, "groups": ["p", "q"], "xlabel": "$m$", "xscale": "log", "mark_n": 3,
                 "legend": "upper right"}, str(tmp_path / "box1"))
    finally:
        ps.save = orig
    ax = seen["box1"].axes[0]
    assert not any(l.get_marker() in (None, "None", "") and len(l.get_xdata()) for l in ax.get_lines()), "a box line drawn"
    assert sorted(l.get_marker() for l in ax.get_lines() if len(l.get_xdata())) == ["o", "o", "s", "s"]
    keys = ax.get_legend().legend_handles
    assert [h.get_marker() for h in keys] == ["o", "s"], keys


def test_box_rule_before(tmp_path):
    """fgft_catalogue_our_pools_best_m (cold read 2026-12-15): the floor row, a process both arms trained, was not set
    apart from the held-out rows; "rule_before" draws a rule above the given group."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": "a", "group": g, "y": 0.1 * (g + 1)} for g in range(3)]
        tp.draw({"kind": "box", "arms": {"a": {"label": "arm a"}}, "records": recs, "groups": ["p", "q", "r"],
                 "xlabel": "$m$", "rule_before": [2], "legend": "upper right"}, str(tmp_path / "boxr"))
    finally:
        ps.save = orig
    ax = seen["boxr"].axes[0]
    rules = [l for l in ax.get_lines() if list(l.get_ydata()) == [1.5, 1.5]]
    assert len(rules) == 1, [l.get_ydata() for l in ax.get_lines()]


def test_box_markers_only_jitter(tmp_path):
    """fgft_target_m (cold read 2026-12-15): three-seed boxes read as solid or open at random and seeds merged;
    "boxes": false marks every value (also past mark_n), "jitter" spreads a group's values over distinct y, a lone
    value stays on its row."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": "a", "group": 0, "y": 0.1}] + [{"arm": "a", "group": 1, "y": 0.2}] * 3 + \
               [{"arm": "a", "group": 2, "y": 0.1 * (k + 1)} for k in range(5)]
        tp.draw({"kind": "box", "arms": {"a": {"label": "arm a"}}, "records": recs, "groups": ["p", "q", "r"],
                 "xlabel": "$m$", "boxes": False, "jitter": 0.35, "mark_n": 3, "legend": "upper right"},
                str(tmp_path / "boxj"))
    finally:
        ps.save = orig
    ax = seen["boxj"].axes[0]
    pts = [l for l in ax.get_lines() if len(l.get_xdata())]
    ys = {round(float(sum(l.get_ydata()) / len(l.get_ydata()))): list(l.get_ydata()) for l in pts}
    assert ys[0] == [0.0], ys                      # one arm: its row centre is the group position
    assert len(set(ys[1])) == 3, ys               # three equal values at three heights
    assert len(ys[2]) == 5, ys                    # five values past mark_n 3, all marked
    assert not ax.patches or all(p.get_width() == 0 or getattr(p, "_ps_background", False) for p in ax.patches)


def test_panels_legend_each_on_shared_y(tmp_path):
    """m9_med_vs_D (loop_r 2026-12-15): legend_each with the default shared y drew no legend after the first panel
    (the call sat under `if not share`); every panel now keys its own arms."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"panel": p, "arm": a, "x": x, "y": 0.1 * x} for p, arms in ((0, "ab"), (1, "cd")) for a in arms
                for x in (1, 2)]
        tp.draw({"kind": "panels", "arms": {a: {"label": "arm " + a} for a in "abcd"}, "records": recs,
                 "panels": [{"label": "p"}, {"label": "q"}], "legend_each": True, "xlabel": "$x$", "ylabel": "$y$"},
                str(tmp_path / "pl"))
    finally:
        ps.save = orig
    legs = [ax.get_legend() for ax in seen["pl"].axes if ax.get_legend()]
    assert [[t.get_text() for t in l.get_texts()] for l in legs] == [["arm a", "arm b"], ["arm c", "arm d"]], legs


def test_panels_fixed_y_keeps_ylim(tmp_path):
    """m9_med_vs_D (loop_r 2026-12-15): kind panels grew a log y axis to 1e-4 for the legend although the spec set
    ylim with fixed_y; fixed_y now keeps it."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"panel": p, "arm": "a", "x": x, "y": 10.0 ** -x} for p in (0, 1) for x in (1, 2)]
        tp.draw({"kind": "panels", "arms": {"a": {"label": "arm a"}}, "records": recs, "yscale": "log",
                 "ylim": [5e-3, 0.2], "fixed_y": True, "legend": "lower left",
                 "panels": [{"label": "p"}, {"label": "q"}], "xlabel": "$x$", "ylabel": "$y$"}, str(tmp_path / "fy"))
    finally:
        ps.save = orig
    assert all(abs(ax.get_ylim()[0] - 5e-3) < 1e-9 for ax in seen["fy"].axes), [ax.get_ylim() for ax in seen["fy"].axes]


def test_panels_key_only_arm_keeps_legend_order(tmp_path):
    """fixed_batch_read transfer_b2 (2026-12-18): an arm drawn only in another panel, keyed in the legend panel among
    arms drawn with bars, came first in the legend (matplotlib lists bare lines before errorbar containers)."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save

    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    recs = [{"panel": 0, "arm": a, "x": x, "y": y * x ** -0.5, "yerr": [0.1 * y, 0.1 * y]}
            for a, y in (("a", 1.0), ("b", 2.0)) for x in (10.0, 100.0, 1000.0)]
    recs += [{"panel": 1, "arm": "c", "x": x, "y": 0.5} for x in (10.0, 1000.0)]
    arms = {"a": {"label": "first", "key": True}, "b": {"label": "second", "key": True},
            "c": {"label": "third", "line": ":", "marker": "", "key": True}}
    try:
        tp.draw({"kind": "panels", "arms": arms, "records": recs, "xscale": "log", "yscale": "log", "xlabel": "$x$",
                 "ylabel": "$y$", "panels": [{"label": "p"}, {"label": "q"}], "sharey": False}, str(tmp_path / "k"))
    finally:
        ps.save = orig
    assert [t.get_text() for t in seen["k"].axes[0].get_legend().get_texts()] == ["first", "second", "third"]


def test_ranked_given_order_labels_band_legend(tmp_path):
    """s4bft_compare (extrap_explain, 2026-12-18): rows of two groups in the given order, each named by its record's
    label, a shaded band, a rule between the groups and one legend entry per arm."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": a, "label": f"row {i}", "x": x, "xerr": [0.1 * x, 0.1 * x]}
                for i, (a, x) in enumerate([("f", 2.0), ("f", 1.0), ("g", 1.5)])]
        tp.draw({"kind": "ranked", "order": "given", "arms": {"f": {"label": "first family"}, "g": {"label": "second family", "marker": "s"}},
                 "records": recs, "xspan": {"lo": 0.9, "hi": 1.1, "label": "band"}, "vlines": [1], "rule_before": [2],
                 "xscale": "log", "xticks": [1, 2], "legend": "lower right", "xlabel": "$x$"}, str(tmp_path / "rk"))
    finally:
        ps.save = orig
    ax = seen["rk"].axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["row 0", "row 1", "row 2"]
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ["band", "first family", "second family"]
    assert any(list(l.get_ydata()) == [1.5, 1.5] for l in ax.get_lines())


def test_ranked_rows_shared_and_dodged(tmp_path):
    """s11c_c (extrap_explain, 2026-12-19): records with "row" share one labelled row per row, arms dodged in y."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": a, "row": r, "label": r, "x": x, "xerr": [0.1, 0.1]}
                for r, a, x in [("A", "f", 1.0), ("A", "g", 2.0), ("B", "f", 1.5), ("B", "g", 0.5)]]
        tp.draw({"kind": "ranked", "order": "given", "arms": {"f": {"label": "first"}, "g": {"label": "second", "marker": "s"}},
                 "records": recs, "legend": "lower right", "xlabel": "$x$"}, str(tmp_path / "rr"))
    finally:
        ps.save = orig
    ax = seen["rr"].axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "B"]
    ys = sorted({round(float(y), 3) for l in ax.get_lines() for y in l.get_ydata()})
    assert {-0.125, 0.125, 0.875, 1.125} <= set(ys)


def test_ranked_headings_own_rows(tmp_path):
    """fg_preproc (2026-12-21): "headings" puts a group heading on its own row above the named row; points shift below it."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save
    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    try:
        recs = [{"arm": "f", "row": r, "x": x, "xerr": [0.1, 0.1]} for r, x in [("A", 1.0), ("B", 1.5), ("C", 2.0)]]
        tp.draw({"kind": "ranked", "order": "given", "arms": {"f": {"label": "first"}}, "records": recs, "legend": "lower right",
                 "xlabel": "$x$", "headings": [["A", "group one"], ["C", "group two"]]}, str(tmp_path / "hd"))
    finally:
        ps.save = orig
    ax = seen["hd"].axes[0]
    lab = dict(zip([round(float(t)) for t in ax.get_yticks()], [t.get_text() for t in ax.get_yticklabels()]))
    assert lab == {0: "group one", 1: "A", 2: "B", 3: "group two", 4: "C"}, lab
    ys = sorted({round(float(y), 3) for l in ax.get_lines() for y in l.get_ydata()})
    assert {1.0, 2.0, 4.0} <= set(ys) and 0.0 not in ys and 3.0 not in ys


def test_panels_hlines(tmp_path):
    """ft_edge s21 (2026-12-22): a ratio panel's reference line at 1, a panel's "hlines" as its "vlines" (sharey false)."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save

    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    recs = [{"panel": p, "arm": "a", "x": x, "y": 0.5 * x} for p in (0, 1) for x in (1.0, 4.0)]
    try:
        tp.draw({"kind": "panels", "arms": {"a": {"label": "arm a"}}, "records": recs, "sharey": False,
                 "panels": [{"label": "p", "hlines": [1]}, {"label": "q"}], "xlabel": "$x$", "ylabel": "$y$"},
                str(tmp_path / "h"))
    finally:
        ps.save = orig
    flat = lambda ax: [l for l in ax.get_lines() if len(set(l.get_ydata())) == 1 and l.get_ydata()[0] == 1]
    assert len(flat(seen["h"].axes[0])) == 1 and not flat(seen["h"].axes[1])


def test_panels_xspan(tmp_path):
    """ft_edge s21 cold read 6 (2026-12-22): a panel's "xspan" shades its range (no checkpoint in k/T 0.686-1), only there."""
    import tools.plot as tp
    import plot_style as ps
    seen = {}
    orig = ps.save

    def grab(fig, base, *a, **k):
        seen[os.path.basename(base)] = fig
        return orig(fig, base, *a, **k)
    ps.save = grab
    recs = [{"panel": p, "arm": "a", "x": x, "y": 0.5 * x} for p in (0, 1) for x in (1.0, 4.0)]
    try:
        tp.draw({"kind": "panels", "arms": {"a": {"label": "arm a"}}, "records": recs, "sharey": False,
                 "panels": [{"label": "p", "xspan": {"lo": 2.0, "hi": 3.0}}, {"label": "q"}], "xlabel": "$x$", "ylabel": "$y$"},
                str(tmp_path / "s"))
    finally:
        ps.save = orig
    spans = lambda ax: [p for p in ax.patches if getattr(p, "_ps_background", False)]
    assert len(spans(seen["s"].axes[0])) == 1 and not spans(seen["s"].axes[1])


def test_rows_xerr(tmp_path):
    """kind rows draws a record's [below, above] error bar (kit_benchmark seed medians, 2026-12-23)."""
    from tools import plot as tp
    from unittest import mock
    recs = [{"panel": 0, "row": "p", "arm": "a", "x": 1.0, "xerr": [0.5, 2.0]}, {"panel": 0, "row": "p", "arm": "b", "x": 4.0}]
    with mock.patch("matplotlib.axes.Axes.errorbar", autospec=True, side_effect=__import__("matplotlib").axes.Axes.errorbar) as eb:
        tp.draw({"kind": "rows", "records": recs, "panels": [{"label": "class a"}], "arms": {"a": {"label": "first target"}, "b": {"label": "second target", "marker": "s"}},
                 "xlabel": "$m$", "xscale": "log", "legend": "upper left"}, str(tmp_path / "rows"))
    assert [c.kwargs["xerr"].tolist() for c in eb.call_args_list] == [[[0.5], [2.0]]]
