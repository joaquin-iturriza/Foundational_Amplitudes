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


def test_loss_against_lr_or_step_allowed_but_against_dtrain_refused(tmp_path):
    p = _fig(tmp_path, "lr", "val_loss_no_reg")
    ti = lambda cap: {"file_path": p, "caption": cap}
    assert send_check.objective_findings(ti("y = val loss, x = $\\eta$, first 8 trials"), str(tmp_path)) == []
    assert send_check.objective_findings(ti("x axis: training step, y axis: val loss"), str(tmp_path)) == []
    assert send_check.objective_findings(ti("x axis: $D_{\\rm train}$, y axis: val loss"), str(tmp_path))
    with open(tmp_path / "lr.legend.txt", "a") as f:
        f.write("xlabel: $\\eta$\n")
    assert send_check.objective_findings({"file_path": p}, str(tmp_path)) == []


def test_training_curve_exempt_by_caption_against_or_xlabel_line(tmp_path):
    p = _fig(tmp_path, "curve", "$\\langle(y_{\\rm pred}-y_{\\rm true})^2/2\\sigma^2+\\ln\\sigma\\rangle$")
    ti = lambda cap: {"file_path": p, "caption": cap}
    cap = "<(y_pred - y_true)^2 / 2 sigma^2 + ln sigma> against training step, validation, 2 seeds"
    assert send_check.objective_findings(ti(cap), str(tmp_path)) == []
    assert send_check.objective_findings(ti("val loss against the training step; lowest marked"), str(tmp_path)) == []
    assert send_check.objective_findings(ti("val loss against $D_{\\rm train}$, 3 seeds"), str(tmp_path))
    with open(tmp_path / "curve.legend.txt", "a") as f:
        f.write("xlabel: training step\n")
    assert send_check.objective_findings({"file_path": p}, str(tmp_path)) == []
    assert send_check.read_legend(p)[3] == ["entry"]


def test_real_zng_collab_curve():
    root = os.path.join(os.path.dirname(__file__), "..")
    p = "analysis/preproc_settle/figs/zng_collab_nll_lloca_n2.png"
    if not send_check.ylabels(os.path.join(root, p)):
        return
    cap = "<(y_pred - y_true)^2 / 2 sigma^2 + ln sigma> against training step, validation, lowest checkpoint"
    assert send_check.objective_findings({"file_path": p, "caption": cap}, root) == []
