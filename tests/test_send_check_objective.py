import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402

MED = r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"


def _fig(tmp_path, name, ylabel):
    (tmp_path / (name + ".legend.txt")).write_text("# producer: x abc\nylabel: %s\nentry\n" % ylabel)
    (tmp_path / (name + ".png")).write_text("")
    return str(tmp_path / (name + ".png"))


def test_objective_axis_refused_unless_median_figure_in_same_send(tmp_path):
    obj = _fig(tmp_path, "obj", r"$\ln\sigma + (y-\mu)^2/2\sigma^2$")
    val = _fig(tmp_path, "val", "val_loss_no_reg")
    med = _fig(tmp_path, "med", MED)
    assert send_check.read_legend(obj)[3] == ["entry"]          # ylabel lines are not legend entries
    for p in (obj, val):
        assert "training objective" in send_check.objective_findings({"file_path": p}, str(tmp_path))[0]
    assert send_check.objective_findings({"file_path": med}, str(tmp_path)) == []
    assert send_check.objective_findings({"files": [obj, med]}, str(tmp_path)) == []


def test_real_figures():
    a = "analysis/loop_transfer_uudd/figs/ltr_searchbest.png"
    b = "analysis/extrap_explain/figs/legs_shape_errors.png"
    root = os.path.join(os.path.dirname(__file__), "..")
    if not all(send_check.ylabels(os.path.join(root, p)) for p in (a, b)):
        return                                                  # figures are gitignored: only where drawn
    assert not send_check.objective_findings({"file_path": a}, root)    # redrawn 2026-12: its y is now the median measure
    assert not send_check.objective_findings({"file_path": b}, root)
