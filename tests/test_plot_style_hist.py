"""plot_style.true_pred_hist: x range is the union of truth and predictions, every model
drawn, the ratio panel shares x and its lines cover every bin with true events, clipped at the ratio limits."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plot_style as ps  # noqa: E402


def test_true_pred_hist():
    """x range = the union of truth and predictions, every model drawn (Joaquin 2026-11-16)"""
    e = np.arange(11.0)                                   # bins 0..9; truth fills bins 2..6
    t = np.array([0, 0, 5, 10, 20, 10, 5, 0, 0, 0])
    good = dict(label="good", edges=e, truth=t, pred=np.array([0, 0, 5, 10, 40, 10, 1, 0, 0, 0]))
    off = dict(label="off", edges=e, truth=t, pred=np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 1000]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [good, off], ratio=(0.5, 1.5))
    assert ax.get_xlim() == (1.0, 10.0)
    assert r.get_shared_x_axes().joined(ax, r)
    assert [h.get_label() for h in ax.patches] == ["truth", "good", "off"]
    rat = r.patches[0].get_data().values                  # the good model's ratio
    assert np.isnan(rat[:2]).all() and np.isnan(rat[7:]).all() and not np.isnan(rat[2:7]).any()
    assert np.allclose(rat[2:7], [1, 1, 1.5, 1, 0.5])     # 2.0 and 0.2 drawn at the limits
    lo, hi = r.get_ylim()
    assert lo < 0.5 and hi > 1.5


def test_ratio_range():
    """the range its own data sets, 1 included (Joaquin 2026-12-08: the ratio y limits made it impossible to read
    anything): a few-per-mille deviation fills the panel instead of sitting flat in 0.8-1.25 or a rounded-up 0.9-1.1"""
    rats = [np.r_[np.full(19, 1.004), 0.997, np.nan]]
    assert ps.ratio_range(rats) == (0.997, 1.004)
    assert ps.ratio_range([np.full(10, 3.0)]) == (1.0, 3.0)
    lo, hi = ps.ratio_range([np.ones(5)])
    assert lo < 1 < hi and hi - lo < 1e-3


def test_ratio_panel_follows_data():
    """replays uuddg_srchddg_kin_x_g_d8 (2026-12-08): ratios 0.89-1.01 drawn in 0.8-1.25 read flat. The auto range
    spans the data with a small margin; a fixed range far wider than the data is flagged on save"""
    e = np.arange(6.0)
    t = np.full(5, 100.0)
    m = dict(label="m", edges=e, truth=t, pred=np.array([89.1, 100.5, 101.0, 99.5, 100.0]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    lo, hi = r.get_ylim()
    assert 0.84 < lo < 0.891 and 1.01 < hi < 1.05   # a margin of a tenth of the panel on the asinh axis
    assert not getattr(fig, "_ps_extra_warns", [])
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [m], ratio=(0.5, 1.5))
    assert any("wider than its data" in w for w in ps.style_warnings(fig))


def test_outlier_keeps_bulk_readable():
    """replays example_dist (repo reviewer 2026-12-08): 19 bins at 1.004 and one at 11. Min/max on a linear axis made
    the bulk a flat line (against Joaquin 2026-11-17: one large bin must not flatten the rest); the asinh axis keeps
    the 11 inside the frame and puts the bulk's 0.4% at least a tenth of the panel away from 1"""
    e = np.arange(21.0)
    m = dict(label="m", edges=e, truth=np.full(20, 100.0), pred=np.r_[np.full(19, 100.4), 1100.0])
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    lo, hi = r.get_ylim()
    assert lo < 1 and hi > 11
    t = r.transData.transform
    frac = (t((0, 1.004))[1] - t((0, 1.0))[1]) / (t((0, hi))[1] - t((0, lo))[1])
    assert frac > 0.1, frac


def test_zero_bin_shown_not_clipped():
    """replays the reviewer's case (2026-12-08): pred [0, 5, 100, 100, 100.4] against truth 100 on a log ratio axis
    clipped the 0 and 0.05 bins onto a 0.996-1.004 edge. Every ratio, 0 included, is inside the frame, unclipped"""
    e = np.arange(6.0)
    m = dict(label="m", edges=e, truth=np.full(5, 100.0), pred=np.array([0, 5, 100, 100, 100.4]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    lo, hi = r.get_ylim()
    assert lo < 0 < 0.05 < 1.004 < hi, (lo, hi)
    assert np.allclose(r.patches[0].get_data().values, [0, 0.05, 1, 1, 1.004])
    # on a log axis (cold read 2026-12-14: no "0" tick): the 0 bin is a marker on the bottom edge, named in the legend
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m], log_ratio=True)
    lo, hi = r.get_ylim()
    assert r.get_yscale() == "log" and lo < 0.05 and 1.004 < hi and 0.0 not in list(r.get_yticks())
    mk = [l for l in r.lines if l.get_marker() == "v"]
    assert len(mk) == 1 and np.allclose(mk[0].get_xdata(), [0.5]) and np.allclose(mk[0].get_ydata(), [lo])
    assert ps.NO_PRED_LABEL in ax.get_legend_handles_labels()[1]
    m["pred"] = np.array([1, 5, 100, 100, 100.4])           # no zero: a log axis over the positive ratios
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m], log_ratio=True)
    lo, hi = r.get_ylim()
    assert r.get_yscale() == "log" and 0 < lo < 0.01 and hi > 1.004


def test_explicit_range_cutting_bins_warned():
    """repo reviewer 2026-12-08: pred [40, 100, 100, 100, 100.4] against truth 100 with ratio=(0.5, 1.5) put the 0.4 bin
    on the edge with no warning (against Joaquin 2026-12-07: every bin inside the frame, no edge markers)"""
    m = dict(label="m", edges=np.arange(6.0), truth=np.full(5, 100.0), pred=np.array([40, 100, 100, 100, 100.4]))
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [m], ratio=(0.5, 1.5))
    assert any("on its edge" in w for w in ps.style_warnings(fig))
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [m])
    assert not any("on its edge" in w for w in ps.style_warnings(fig))


def test_far_edge_tick_kept():
    """replays kin1_ggtt_D2000 (fresh reviewer 2026-12-08): ratios 0.984-1.001 showed only the tick 1, the lower edge
    rounded past the frame and dropped. 1 and the far edge are always labelled, each edge rounded toward 1"""
    m = dict(label="m", edges=np.arange(6.0), truth=np.full(5, 100.0), pred=np.array([99.3, 99.5, 98.4, 99.1, 100.1]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    ticks = list(r.get_yticks())
    lo, hi = r.get_ylim()
    assert 1.0 in ticks and any(0.984 <= t < 1 for t in ticks) and all(lo <= t <= hi for t in ticks)


def test_shared_ratio_axis():
    """replays paper_muon_med (cold read 2026-12-14): three ratio panels ticked 0.2/1/4, 0/1/4 and 0/1/3.9. With
    shared_ratios every panel takes the same axis and ticks"""
    e = np.arange(6.0)
    ms = [[dict(label="m", edges=e, truth=np.full(5, 100.0), pred=np.array(p, float))]
          for p in ([20, 100, 100, 100, 400], [0, 100, 100, 100, 400], [0, 100, 110, 100, 390])]
    shared = [r for m in ms for r in ps.ratios_of(m)]
    fig, axs = ps.figure(ncols=3)
    rs = [ps.true_pred_hist(ax, m, shared_ratios=shared) for ax, m in zip(axs, ms)]
    assert all(list(r.get_yticks()) == list(rs[0].get_yticks()) for r in rs)
    assert all(r.get_ylim() == rs[0].get_ylim() for r in rs)


def test_legend_room_on_final_box(tmp_path):
    """replays paper_muon_med (cold read 2026-12-14): in a 2x2 figure the upper-left legend of a histogram was
    measured against the pre-layout box, took half the panel and opened the y top to 1e5 for data at 3e2. Measured on
    the final box it needs far less than make_room's cap (1.8x the span in decades)"""
    e = np.linspace(-4, 6, 41)
    t = np.round(300 * np.exp(-0.5 * ((e[:-1] + e[1:]) / 2 - 1) ** 2 / 1.5 ** 2)) + 1
    fig, axs = ps.figure(ncols=2, nrows=2)
    s = axs[0][0]   # as paper_muon: the scatter panel laid out (ps.layout) before the histograms are drawn
    s.scatter([1e-3, 10], [1e-3, 10]); s.set_xscale("log"); s.set_ylabel("a,\nb"); ps.layout(fig)
    ms = [dict(label=k, edges=e, truth=t, pred=t, style=dict(color=c)) for k, c in (("Muon", ps.C.blue), ("AdamW", ps.C.vermillion))]
    for a in np.ravel(axs)[1:]:
        ps.true_pred_hist(a, ms, xlabel="x")
    ps.legend(axs[0][1], "upper left")
    ps.save(fig, str(tmp_path / "hist"))
    lo, hi = axs[0][1].get_ylim()
    assert np.log10(hi / t.max()) < 2.0, (lo, hi)      # 2.8 decades measured on the pre-layout box, 1.9 on the final


def test_marker_clear_of_spines(tmp_path):
    """replays l2_uug_multiscale_med / eeuu_genmix_fraction_sweep_med (cold read 2026-12-14): markers at the data's
    top and bottom read as sitting on the spines. The clear band is measured from the marker's edge"""
    fig, ax = ps.figure()
    ax.plot([0, 1, 2], [0.044, 0.015, 0.02], "s-"); ax.set_yscale("log")
    ps.save(fig, str(tmp_path / "mk"))
    bb, r = ax.get_window_extent(), ps._marker_radius_px(ax)
    y = ax.transData.transform([[0, 0.044], [1, 0.015]])[:, 1]
    assert bb.y1 - y[0] > 2 * r and y[1] - bb.y0 > 2 * r


def test_tall_ylabel_not_clipped(tmp_path):
    """replays paper_target_med (cold read 2026-12-14): a two-line y label taller than the plot box ended exactly on
    the canvas edge and its top glyphs were cut; it now has the spine pad beyond it"""
    fig, ax = ps.figure(width="half")
    ax.scatter([0.07, 15], [0.07, 15]); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel(r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$,"
                  + "\n" + r"trained on $\log A^*$, dimensionless")
    ps.save(fig, str(tmp_path / "lab"))
    fig.canvas.draw()
    top = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer()).y1
    assert fig.get_size_inches()[1] * fig.dpi - top >= 0.8 * ps.SPINE_PAD_IN * fig.dpi


def test_log_ratio_decade_ticks_same_height():
    """replays the third cold read of 2026-12-14 (storyline4b): s s~ -> ZHH's 1..3.7 log ratio panel ticked 1 and 2
    (read as linear) at a quarter height while d d~ -> t t~ H's 0.024..594 panel had no tick below 0.1. Each panel now
    carries a tick at each power of ten its data passes (out to the next power only on a side holding none), at one height."""
    e = np.arange(5.0)
    t = np.full(4, 100.0)
    hs = []
    for pred, want in (([105, 150, 250, 370], {1.0, 10.0}), ([95, 150, 250, 370], {1.0, 10.0}),
                       ([2.4, 100, 1000, 59400], {0.1, 1.0, 10.0, 100.0}),
                       # cold read 2026-12-15: 0.073..1 widened to 0.01 left the 10^-2 decade empty; it keeps its edge
                       ([7.3, 30, 60, 100], {0.1, 1.0})):
        fig, ax = ps.figure()
        r = ps.true_pred_hist(ax, [dict(label="m", edges=e, truth=t, pred=np.array(pred, float))], log_ratio=True)
        # a tick at each power (past five decades every other one unlabelled minor: fourth cold read, labels overlapped)
        assert set(r.get_yticks()) | (want & set(r.yaxis.get_minorticklocs())) == want, r.get_yticks()
        lo, hi = r.get_ylim()
        assert lo < min(want) and hi > max(want)
        assert lo > min(pred) / 100 / 10 ** 0.5, lo   # no whole decade below the data (cold read 2026-12-15)
        assert min(pred) < 100 * 10 ** -0.5 or lo > 0.5, lo   # 0.95..3.7: no empty decade below 0.95
        assert len(r.yaxis.get_minorticklocs()) > 0   # 2..9 x 10^k: the axis reads as log
        hs.append(r.get_position().height / ax.get_position().height)
        fig, ax = ps.figure()
        r = ps.true_pred_hist(ax, [dict(label="m", edges=e, truth=t, pred=np.array(pred, float))], log_ratio=True,
                              pow_ticks=True)
        assert all(l.get_text().startswith("$10^") for l in r.get_yticklabels()), [l.get_text() for l in r.get_yticklabels()]
    assert np.isclose(hs[0], hs[1]) and hs[0] > 0.4, hs


if __name__ == "__main__":
    test_true_pred_hist(); test_ratio_range(); test_ratio_panel_follows_data(); test_outlier_keeps_bulk_readable(); test_zero_bin_shown_not_clipped(); test_explicit_range_cutting_bins_warned(); test_far_edge_tick_kept(); test_shared_ratio_axis(); import tempfile, pathlib; test_legend_room_on_final_box(pathlib.Path(tempfile.mkdtemp())); test_marker_clear_of_spines(pathlib.Path(tempfile.mkdtemp())); test_tall_ylabel_not_clipped(pathlib.Path(tempfile.mkdtemp())); print("ok")


def test_log_ratio_round_ticks():
    """replays the cold read of 2026-12-14 (qn_embedding ablation figures): ratio ticks '811' and '146357.5' on the
    edges; a log ratio axis now carries round ticks only (powers of ten, else 1-2-5 values, else edges rounded toward 1), 1 among them, with or
    without an empty predicted bin"""
    e = np.arange(6.0)
    for pred in ([0, 5, 100, 100, 81100], [100, 5, 100, 100, 14635750], [60, 100, 100, 100, 170]):
        m = dict(label="m", edges=e, truth=np.full(5, 100.0), pred=np.array(pred, float))
        fig, ax = ps.figure()
        r = ps.true_pred_hist(ax, [m], log_ratio=True)
        t = list(r.get_yticks())
        assert 1.0 in t and len(t) >= 2 and 0.0 not in t, (pred, t)
        assert all(float(f"{v:.2g}") == v for v in t), (pred, t)   # two significant digits at most
        lo, hi = r.get_ylim()
        pos = np.array(pred) / 100
        floor = 10.0 ** np.floor(np.log10(min(pos[pos > 0])))   # out to the enclosing power of ten, no further
        # no empty band; with an empty predicted bin, the marker band under the data (fourth cold read) and no more
        assert lo < min(pos[pos > 0]) and hi > max(pos) and lo > floor / (10 if 0 in pred else 10 ** 0.5), (pred, lo, hi)   # under half a decade past it (final cold read: an 8% margin)


def test_log_ratio_wide_span_readable():
    """replays the third cold read of 2026-12-14 (qn_embedding shat_hard_2, lm2_hard_2): a 1..1e4 log ratio panel at a
    quarter height carried ticks 1 and 1e3 only, so the good arms' factor-of-3 drift read flat, and a lone ratio bin
    read as a clipped line. Over two decades the panel is taller with a tick per decade; a lone bin is a marker."""
    e = np.arange(9.0)
    t = np.full(8, 100.0)
    good = dict(label="good", edges=e, truth=t, pred=np.array([100, 120, 150, 200, 250, 300, 300, 300], float))
    bad = dict(label="bad", edges=e, truth=t, pred=np.full(8, 1e6))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [good, bad], log_ratio=True)
    assert r.get_position().height > 0.4 * ax.get_position().height
    assert {1.0, 10.0, 100.0, 1000.0, 1e4} <= set(r.get_yticks()), r.get_yticks()
    assert r.get_ylim()[1] > 1e4 * 1.5   # the largest ratio clears the frame
    lab = [t.get_text() for t in r.get_yticklabels()]   # one label style per axis (fourth cold read: 1, 10, 100 beside 10^3)
    assert all(t.startswith("$10^{") for t in lab), lab
    lone = dict(label="lone", edges=e, truth=np.array([100, 100, 0, 0, 0, 100, 0, 0], float),
                pred=np.array([100, 100, 0, 0, 0, 300, 0, 0], float))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [lone], log_ratio=True)
    mk = [l for l in r.lines if l.get_marker() == "o"]
    assert len(mk) == 1 and np.allclose(mk[0].get_xdata(), [5.5]) and np.allclose(mk[0].get_ydata(), [3.0])
    assert ps.LONE_LABEL in ax.get_legend_handles_labels()[1]
    # two arms empty in the same bin: their frame markers sit on different rows (fourth cold read: hidden under each other)
    a0 = dict(label="a", edges=e, truth=np.full(8, 100.0), pred=np.array([0, 100, 100, 100, 100, 100, 100, 100], float))
    a1 = dict(a0, label="b")
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [a0, a1], log_ratio=True)
    fig.canvas.draw()
    tri = [l for l in r.lines if l.get_marker() == "v"]
    ys = [l.get_transform().transform((l.get_xdata()[0], l.get_ydata()[0]))[1] for l in tri]
    assert len(tri) == 2 and abs(ys[0] - ys[1]) > 2, ys
    y1 = r.transData.transform((0.5, 1.0))[1]   # every marker row under the lowest ratio drawn (here 1): never read as a value
    assert all(y + 2 < y1 for y in ys), (ys, y1)


def test_log_ratio_final_cold_read():
    """Final cold read 2026-12-14 of qn_embedding: (a) the no-prediction band is cut off from the ratio axis by a line,
    every ratio tick above it; (c) ratios of 1.02 on a 6-decade panel clear the frame by 5% of the panel."""
    e = np.arange(9.0)
    t = np.full(8, 100.0)
    empty = dict(label="a", edges=e, truth=t, pred=np.array([0, 100, 100, 100, 100, 100, 100, 1e5], float))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [empty], log_ratio=True)
    sep = [l.get_ydata()[0] for l in r.lines if l.get_linestyle() == "-" and len(l.get_ydata()) == 2
           and l.get_ydata()[0] == l.get_ydata()[1] and l.get_ydata()[0] != 1]
    assert len(sep) == 1 and sep[0] < 1.0
    tri = [l for l in r.lines if l.get_marker() == "v"]
    assert tri and all(l.get_ydata()[0] < sep[0] for l in tri)
    assert min(r.get_yticks()) > sep[0], r.get_yticks()
    near = dict(label="b", edges=e, truth=t, pred=np.array([102, 150, 300, 1e3, 1e4, 1e5, 1e7, 1e8], float))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [near], log_ratio=True)
    lo, hi = np.log10(r.get_ylim())
    assert (np.log10(1.02) - lo) / (hi - lo) > 0.05
    assert ps.LONE_LABEL == "isolated bin"


def test_ylabel_superscript_not_cut_at_left_edge(tmp_path):
    """replays the D941 cold read: in the full-width paper_target_med the ^2 of |M|^2_pred in the two-line y label
    was cut by the canvas's left edge (extent checks passed); the label side now gets the spine pad and save checks
    the saved PNG's edges for ink (ps.edge_ink)"""
    fig, axs = ps.figure(ncols=2, width="full")
    for ax in axs:
        ax.scatter([0.07, 15], [0.07, 15]); ax.set_xscale("log"); ax.set_yscale("log")
    axs[0].set_ylabel(r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$,"
                      + "\n" + r"trained on $\log A^*$, dimensionless")
    base = str(tmp_path / "lab2")
    ps.save(fig, base)
    assert ps.edge_ink(base + ".png") == []


def test_top_tick_superscript_not_cut_at_top_edge(tmp_path):
    """replays the fifth cold read of storyline4b (2026-12-14): a log y axis ending on a power of ten put its 10^5 label
    at the box's top, its superscript cut by the canvas's top edge; a tick label at the top now gets the spine pad"""
    fig, ax = ps.figure()
    ax.plot([1, 10], [0.3, 6e3]); ax.set_yscale("log"); ax.set_ylim(0.2, 1e5)
    base = str(tmp_path / "toptick")
    ps.save(fig, base)
    assert "top" not in ps.edge_ink(base + ".png")


def _flat_truepred(tmp_path, lo, hi, **kw):
    """a flat spectrum on a log x axis, the storyline4b e+e- -> nu nu~ H H layout (process title on two lines, four
    legend entries, legend placed by legend_locs)"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from tools.plot import draw
    rng = np.random.default_rng(0)
    e = np.geomspace(lo, hi, 41)
    t = rng.integers(2, 30, 40).astype(float)
    arms = {a: {"label": a, "color": c} for a, c in (("all", ps.C.blue), ("none", ps.C.green), ("pid", ps.C.orange))}
    recs = [{"arm": a, "edges": list(e), "truth": list(t), "pred": list(t * f * rng.uniform(0.3, 3, 40))}
            for a, f in (("all", 0.5), ("none", 20), ("pid", 0.8))]
    spec = {"kind": "truepred", "arms": arms, "records": recs, "ylabel": "$N$", "xscale": "log", "xlabel": "$m$ [GeV]",
            "log_ratio": True, "pow_ticks": True, "fit_top": True, "fit_pad": 0.03, "legend": "upper right",
            "legend_locs": ["upper right", "upper left", "lower left", "lower right"], "ratio_h": 0.5,
            "legend_title": "$e^-e^+$\n$\\sqrt{s}=1000$ GeV", "out": str(tmp_path / "flat"), **kw}
    import matplotlib.pyplot as plt
    figs = []
    orig = ps.save
    ps.save = lambda fig, base, *a, **k: (figs.append(fig), orig(fig, base, *a, **k))[1]
    try:
        draw(spec)
    finally:
        ps.save = orig
    return figs[0], recs


def test_subdecade_log_x_ticks(tmp_path):
    """replays the cold read of 2026-12-15 ("800900" under m_HH at 1000 GeV): on a log x axis under a decade
    LogLocator falls back to linear steps 300, 400, ..., 900, whose last two labels run together; now 1-2-3-5-7"""
    fig, _ = _flat_truepred(tmp_path, 250, 900)
    ticks = [t for t in fig.axes[0].xaxis.get_major_locator()() if 250 <= t <= 900]
    assert np.allclose(ticks, [300, 500, 700]), ticks


def test_flat_spectrum_legend_room(tmp_path):
    """replays the same cold read: on the standard box the legend (title on two lines, four entries) took about 60% of
    the upper panel, so a flat spectrum spanning ~2 decades opened the y axis 7-11 decades past the data (above or,
    legend below, beneath); the box h_mult times taller keeps the empty decades under 3"""
    fig, recs = _flat_truepred(tmp_path, 250, 900, h_mult=1.6)
    ax = fig.axes[0]
    v = np.concatenate([np.asarray(r[k], float) for r in recs for k in ("truth", "pred")])
    lo, hi = ax.get_ylim()
    assert np.log10(hi / lo) - np.log10(v.max() / v[v > 0].min()) < 3.0, (lo, hi, v.min(), v.max())


def test_ratio_tick_labels_do_not_touch():
    """replays dan_on_v4_dist_PP4 (cold read 2026-12-16): ratios up to ~60 on the asinh axis labelled 60 just above 20
    in a quarter-height panel; every two labels are now at least a label's height apart on the panel"""
    import matplotlib as mpl
    t = np.full(30, 100.0)
    p = t.copy()
    p[:6] = [6000, 1800, 1700, 1600, 1500, 1200]                     # ratios 60, 18, ..., the rest 1
    m = dict(label="m", edges=np.arange(31.0), truth=t, pred=p)
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    fig.canvas.draw()
    lo, hi = r.get_ylim()
    ys = sorted(r.transData.transform([(0, v) for v in r.get_yticks() if lo <= v <= hi])[:, 1])
    fs_px = mpl.font_manager.FontProperties(size=mpl.rcParams["ytick.labelsize"]).get_size_in_points() * fig.dpi / 72
    assert len(ys) >= 2 and all(b - a >= fs_px for a, b in zip(ys, ys[1:])), (r.get_yticks(), ys, fs_px)


def test_no_drop_to_floor():
    """empty bins and the outer edges draw no line to the log floor (cold read 2026-12-18 of storyline4b: the truth
    and predictions fell to 1e-3 at the x edges, stretching the y range over no data)"""
    e = np.arange(11.0)
    t = np.array([0, 0, 5, 10, 20, 10, 5, 0, 0, 0])
    m = dict(label="m", edges=e, truth=t, pred=np.array([0, 1, 5, 10, 40, 10, 1, 0, 0, 2]))
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [m])
    for p in ax.patches:
        v = p.get_data().values
        assert p.get_data().baseline is None and np.all(np.isnan(v) | (v > 0))


def _bulk_below_one(tmp, ratio_h, h_mult):
    """storyline4b's case (cold read 2026-12-18): bins 0.44-3.8 against 1, the bulk at 0.5-0.7, drawn through
    tools/plot.py truepred; returns the ratio panel's labels and the figure's style warnings"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import plot as P
    e = list(np.geomspace(1, 100, 17))
    t = [100.0] * 16
    q = [44, 50, 52, 55, 57, 58, 60, 61, 62, 63, 65, 68, 70, 150, 250, 380]   # the middle half 0.55-0.66
    out = os.path.join(tmp, "bulk")
    seen, save = [], ps.save
    ps.save = lambda fig, *a, **k: (seen.append(fig), save(fig, *a, **k))[1]
    try:
        P.draw({"kind": "truepred", "arms": {"a": {"label": "a", "color": "C0"}}, "records": [{"arm": "a", "edges": e, "truth": t, "pred": q}],
            "log_ratio": False, "pow_ticks": False, "ratio_h": ratio_h, "h_mult": h_mult, "xscale": "log", "xlabel": "x", "out": out})
    finally:
        ps.save = save
    fig = seen[0]
    r = [c for a in fig.axes for c in [a] + a.child_axes if c.get_yscale() == "function"][0]   # the asinh ratio panel (an inset)
    labs = [float(x.get_text()) for x in r.get_yticklabels() if x.get_text()]
    return labs, ps.style_warnings(fig), r


def test_ratio_labels_reach_the_bulk(tmp_path):
    """the storyline4b panel (ratio_h 0.5, h_mult 1.6): a label inside the bulk below 1, labels a font height apart"""
    labs, _, r = _bulk_below_one(str(tmp_path), 0.5, 1.6)
    assert any(0.44 <= v <= 0.75 for v in labs), labs
    fig = r.figure
    ys = sorted(r.transData.transform([(1, v) for v in labs])[:, 1])
    fs_px = matplotlib.font_manager.FontProperties(size=matplotlib.rcParams["ytick.labelsize"]).get_size_in_points() * fig.dpi / 72
    assert all(b - a >= fs_px for a, b in zip(ys, ys[1:])), (labs, ys, fs_px)


def test_ratio_labels_missing_bulk_warns(tmp_path):
    """a quarter-height panel has no room for a label between 1 and the bulk: the save says so"""
    labs, warns, _ = _bulk_below_one(str(tmp_path), None, 1.0)
    assert not any(0.44 <= v <= 0.75 for v in labs), labs   # the case this replays
    assert any("miss the middle half" in w for w in warns), (labs, warns)


def test_pred_band_in_ratio_panel():
    """pred_lo/pred_hi (the seed range, D254): a filled ratio band from lo/truth to hi/truth, inside the auto range"""
    e = np.arange(5.0)
    t = np.array([10, 20, 20, 10])
    m = dict(label="m", edges=e, truth=t, pred=np.array([10, 20, 20, 10]),
             pred_lo=np.array([5, 18, 20, 9]), pred_hi=np.array([30, 22, 20, 11]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m])
    band = [p for p in r.patches if p.get_fill()]
    assert len(band) == 1
    d = band[0].get_data()
    assert np.allclose(d.values, [3, 1.1, 1, 1.1]) and np.allclose(d.baseline, [0.5, 0.9, 1, 0.9])
    lo, hi = r.get_ylim()
    assert lo < 0.5 and hi > 3
