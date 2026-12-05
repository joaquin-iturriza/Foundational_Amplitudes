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
    """the range the bulk of the bins sets: one bin at 10x does not widen it (Joaquin 2026-11-17)"""
    rats = [np.r_[np.full(19, 1.08), 10.0, np.nan]]
    assert ps.ratio_range(rats) == (0.9, 1.1)
    assert ps.ratio_range([np.full(10, 3.0)]) == (0.0, 3.0)


def test_log_ratio_wide():
    """a log ratio axis whose auto range reaches 1 - w <= 0 (an empty predicted bin) takes 1/(1+w) to 1+w"""
    e = np.arange(4.0)
    m = dict(label="m", edges=e, truth=np.array([5, 5, 5]), pred=np.array([0, 15, 15]))
    fig, ax = ps.figure()
    r = ps.true_pred_hist(ax, [m], log_ratio=True)
    lo, hi = r.get_ylim()
    assert 0 < lo < 1 / 3 and hi > 3


if __name__ == "__main__":
    test_true_pred_hist(); test_ratio_range(); test_log_ratio_wide(); print("ok")
