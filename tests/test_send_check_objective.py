"""A loss figure is refused only on its recorded axes (2026-12-04): y the training objective against any x but a search
axis (learning rate, step, batch size: SEARCH_X), read from the legend file's 'axes:'/'xlabel:' lines or the plot spec, never from the caption."""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402

MED = r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"


def _fig(tmp_path, name, ylabel, xlabel=None):
    (tmp_path / (name + ".legend.txt")).write_text("# producer: x abc\nylabel: %s\n%sentry\n"
                                                   % (ylabel, "xlabel: %s\n" % xlabel if xlabel else ""))
    (tmp_path / (name + ".png")).write_text("")
    return str(tmp_path / (name + ".png"))


def test_objective_against_dtrain_refused_against_search_axes_passes(tmp_path):
    obj = _fig(tmp_path, "obj", r"$\ln\sigma + (y-\mu)^2/2\sigma^2$", r"$D_{\rm train}$")
    val = _fig(tmp_path, "val", "val_loss_no_reg", "training events")
    for p in (obj, val):
        assert "training objective" in send_check.objective_findings({"file_path": p}, str(tmp_path))[0]
    c = _fig(tmp_path, "c", "val_loss_no_reg", "$C$ [FLOP]")                   # a scaling figure: a result axis
    assert "training objective" in send_check.objective_findings({"file_path": c}, str(tmp_path))[0]
    for x in (r"learning rate $\eta$", "training step", "batch size", r"$\eta_{\max}$"):
        assert not send_check.objective_findings({"file_path": _fig(tmp_path, "s", "val_loss", x)}, str(tmp_path))
    med = _fig(tmp_path, "med", MED, r"$D_{\rm train}$")
    assert send_check.objective_findings({"file_path": med}, str(tmp_path)) == []


def test_x_not_recorded_is_a_note_whatever_the_caption(tmp_path):
    p = _fig(tmp_path, "curve", "validation loss")
    notes = []
    for cap in ("val loss against $D_{\\rm train}$, 3 seeds", "x axis: training step"):
        assert send_check.objective_findings({"file_path": p, "caption": cap}, str(tmp_path), notes) == []
    assert notes and "not recorded" in notes[0]


def test_axes_lines_pair_x_with_y(tmp_path):
    """ps.save's 'axes:' lines: a loss panel against the learning rate beside a colour bar of D_train passes"""
    (tmp_path / "f.legend.txt").write_text('# producer: x abc\nylabel: validation loss\nylabel: $D_{\\rm train}$\n'
                                           'axes: {"x": "$\\\\eta$", "y": "validation loss"}\n'
                                           'axes: {"x": "", "y": "$D_{\\\\rm train}$"}\nentry\n')
    (tmp_path / "f.png").write_text("")
    assert send_check.axis_pairs(str(tmp_path / "f.png"))[0] == ("$\\eta$", "validation loss")
    assert not send_check.objective_findings({"file_path": str(tmp_path / "f.png")}, str(tmp_path))
    assert send_check.read_legend(str(tmp_path / "f.png"))[3] == ["entry"]


def test_plot_spec_backfills_the_axes(tmp_path):
    (tmp_path / "analysis" / "x" / "figs").mkdir(parents=True)
    (tmp_path / "analysis" / "x" / "a.plot.json").write_text(json.dumps(
        {"out": "analysis/x/figs/lossd", "xlabel": "$D_{\\rm train}$", "ylabel": "validation loss"}))
    send_check._plot_specs.cache_clear()
    old = send_check.ROOT
    try:
        send_check.ROOT = str(tmp_path)
        p = _fig(tmp_path / "analysis" / "x" / "figs", "lossd", "validation loss")
        assert send_check.objective_findings({"file_path": p}, str(tmp_path))
    finally:
        send_check.ROOT = old
        send_check._plot_specs.cache_clear()


def test_producer_writes_axes_lines(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import plot_style as ps
    f, ax = ps.figure()
    ax.plot([0, 1], [0, 1], label="from scratch")
    ax.set_xlabel(r"$D_{\rm train}$"); ax.set_ylabel(MED)
    ps.legend(ax)
    ps.save(f, str(tmp_path / "g"))
    assert send_check.axis_pairs(str(tmp_path / "g.png")) == [(r"$D_{\rm train}$", MED)]
