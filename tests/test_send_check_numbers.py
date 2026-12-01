import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import plot_style as ps  # noqa: E402


def _rec(draw):
    fig, ax = plt.subplots()
    draw(ax)
    return ps.layout_record(fig, "t")["number_cells"]


def _heat(ax, annotate):
    z = np.arange(9.).reshape(3, 3)
    ax.imshow(z)
    if annotate:
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{z[i, j]:.1f}", ha="center")


def test_number_grid_is_flagged():
    assert _rec(lambda ax: _heat(ax, True)) == 9
    assert _rec(lambda ax: ax.table(cellText=[["1", "2"]], loc="center")) == 1


def test_plain_plots_pass():
    assert _rec(lambda ax: _heat(ax, False)) == 0
    assert _rec(lambda ax: ax.pcolormesh(np.random.rand(3, 3))) == 0
    assert _rec(lambda ax: ax.plot([0, 1], [0, 1])) == 0
